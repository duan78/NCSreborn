"""Relais USB : expose la cle sur la boucle locale de Windows pour la passerelle libusb.

Seul Windows parle a la cle (par WinUSB, sans privilege) ; le moteur d'inference, lui, vit
dans un conteneur Linux. Le relais ecoute sur 127.0.0.1 et execute pour le conteneur les
operations qu'un pilote USB ferait : lister, ouvrir, lire, ecrire, fermer.

  python -m ncs1.relay [--port 49152]
"""
import argparse
import logging
import socket
import struct
import threading

from . import usbproto as proto
from . import winusb

log = logging.getLogger("ncs1.relay")
MOVIDIUS_VID = 0x03E7
LIST_TIMEOUT_MS = 400  # lecture des descripteurs d'une cle que l'on decouvre
WRITE_LIMIT_MS = 10000  # une ecriture ne reste jamais bloquee au-dela : une cle qui n'accepte plus rien
                        # rend la main, au lieu de retenir un fil et la cle


class Session:
    """Peripheriques ouverts pour un processus passerelle, identifie par son identifiant de session."""

    def __init__(self, ident):
        self.ident = ident
        self.devices = {}
        self.next_handle = 1
        self.owner = None  # connexion de controle : sa fermeture libere tout


class Relay:
    """Serveur du relais : une connexion TCP correspond a un fil d'execution de la passerelle."""

    def __init__(self, vid=MOVIDIUS_VID, host="127.0.0.1", port=0):
        self.vid, self.host, self.port = vid, host, port
        self.stats = {"connections": 0, "requests": 0, "transfers": 0, "bytes": 0}
        self._sessions, self._lock = {}, threading.Lock()
        self._descriptors = {}  # PID -> descripteurs ; ils ne dependent que de l'etat de la cle
        self._server = None

    def start(self):
        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server.bind((self.host, self.port))
        self._server.listen(16)
        self.port = self._server.getsockname()[1]
        threading.Thread(target=self._accept_loop, name="ncs1-relay", daemon=True).start()
        log.info("relais en ecoute sur %s:%d", self.host, self.port)
        return self

    def stop(self):
        if self._server is not None:
            self._server.close()
        with self._lock:
            sessions, self._sessions = list(self._sessions.values()), {}
        for session in sessions:
            self._release(session)

    def _accept_loop(self):
        while True:
            try:
                conn, _ = self._server.accept()
            except OSError:
                return  # socket ferme par stop()
            self.stats["connections"] += 1
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn):
        owned = None
        try:
            while True:
                request = proto.read_request(conn)
                if request is None:
                    break
                op, body = request
                self.stats["requests"] += 1
                session, status, payload = self._handle(conn, op, body)
                proto.write_frame(conn, "<iI", (status,), payload)
                if op == proto.OP_ATTACH:
                    owned = session
        except (OSError, struct.error) as e:
            log.debug("connexion terminee : %s", e)
        except Exception:  # noqa: BLE001 - un fil de service ne doit jamais mourir en silence
            log.exception("erreur du relais sur une connexion")
        finally:
            conn.close()
            if owned is not None:
                self._owner_closed(conn, owned)

    def _handle(self, conn, op, body):
        ident = struct.unpack_from("<Q", body, 0)[0]
        rest = memoryview(body)[8:]
        if op == proto.OP_PING:
            return None, winusb.LIBUSB_SUCCESS, struct.pack("<I", proto.PROTOCOL_VERSION)
        if op == proto.OP_ATTACH:
            with self._lock:
                session = self._sessions.setdefault(ident, Session(ident))
                session.owner = conn
            log.debug("session %016x : connexion de controle", ident)
            return session, winusb.LIBUSB_SUCCESS, b""
        session = self._sessions.get(ident)
        if session is None:
            return None, winusb.LIBUSB_ERROR_NOT_FOUND, b""
        if op == proto.OP_LIST:
            return session, winusb.LIBUSB_SUCCESS, self._list()
        if op == proto.OP_OPEN:
            return (session,) + self._open(session, rest)
        handle = struct.unpack_from("<I", rest, 0)[0]
        device = session.devices.get(handle)
        if device is None:
            log.debug("poignee %d inconnue", handle)
            return session, winusb.LIBUSB_ERROR_NOT_FOUND, b""
        if op == proto.OP_CLOSE:
            session.devices.pop(handle, None)
            device.close()
            return session, winusb.LIBUSB_SUCCESS, b""
        if op == proto.OP_BULK_OUT:
            endpoint, timeout, length = struct.unpack_from("<BII", rest, 4)
            moved, status = device.write(endpoint, bytes(rest[13:13 + length]),
                                         WRITE_LIMIT_MS if timeout == proto.NO_TIMEOUT else min(timeout, WRITE_LIMIT_MS))
        elif op == proto.OP_BULK_IN:
            endpoint, timeout, length = struct.unpack_from("<BII", rest, 4)
            data, status = device.read(endpoint, length, _delay(timeout))
            self.stats["transfers"] += 1
            self.stats["bytes"] += len(data)
            if status != "success":
                log.debug("lecture endpoint 0x%02x : %s", endpoint, status)
            return session, winusb.LIBUSB_CODES[status], struct.pack("<I", len(data)) + data
        elif op == proto.OP_CONTROL:
            request_type, request, value, index, length = struct.unpack_from("<BBHHH", rest, 4)
            data, status = device.control(request_type, request, value, index, length)
            self.stats["transfers"] += 1
            return session, winusb.LIBUSB_CODES[status], struct.pack("<H", len(data)) + data
        elif op == proto.OP_ABORT:
            endpoint = rest[4]
            device.abort(endpoint)
            return session, winusb.LIBUSB_SUCCESS, b""
        else:
            log.warning("operation inconnue %d", op)
            return session, winusb.LIBUSB_ERROR_OTHER, b""
        self.stats["transfers"] += 1
        self.stats["bytes"] += moved
        return session, winusb.LIBUSB_CODES[status], struct.pack("<I", moved)

    def _list(self):
        """Les cles presentes, avec leurs descripteurs.

        Ceux-ci ne dependent que de l'etat de la cle (bootloader ou firmware) : on les lit une
        fois par etat, puis on s'en sert sans rouvrir la cle, ce qui laisse le moteur tranquille
        et evite de rester bloque sur une cle qui ne repondrait plus.
        """
        entries, address = [], 1
        for instance in winusb.present_usb_ids(self.vid):
            ids = winusb.ids_of(instance)
            if not ids:
                continue
            pid = ids[1]
            if pid not in self._descriptors:
                try:
                    device = winusb.UsbDevice(instance)
                except OSError as error:
                    log.debug("%s injoignable : %s", instance, error)  # en cours de re-enumereration
                    continue
                try:
                    self._descriptors[pid] = device.descriptors(LIST_TIMEOUT_MS)
                except OSError as error:
                    log.debug("descripteurs de %s illisibles : %s", instance, error)
                finally:
                    device.close()
            if pid in self._descriptors:
                device_descriptor, config_descriptor = self._descriptors[pid]
                entries.append(proto.device_entry(instance, ids[0], pid, address, device_descriptor, config_descriptor))
                address += 1
        return struct.pack("<I", len(entries)) + b"".join(entries)

    def _open(self, session, rest):
        vid, pid, size = struct.unpack_from("<HHH", rest, 0)
        instance = bytes(rest[6:6 + size]).decode("utf-8")
        try:
            device = winusb.UsbDevice(instance)
        except OSError as e:
            log.warning("ouverture de %s impossible : %s", instance, e)
            return winusb.LIBUSB_ERROR_NO_DEVICE, b""
        with self._lock:
            handle = session.next_handle
            session.next_handle += 1
            session.devices[handle] = device
        log.debug("ouverture de %s par la session %016x -> poignee %d", instance, session.ident, handle)
        return winusb.LIBUSB_SUCCESS, struct.pack("<I", handle)

    def _owner_closed(self, conn, session):
        """Le processus passerelle s'en va (ou s'est reconnecte ailleurs) : on libere ses peripheriques."""
        with self._lock:
            if session.owner is not conn or self._sessions.get(session.ident) is not session:
                return
            del self._sessions[session.ident]
        log.debug("session %016x terminee : fermeture de %d peripherique(s)", session.ident, len(session.devices))
        self._release(session)

    def _release(self, session):
        for device in session.devices.values():
            try:
                device.close()
            except OSError:
                pass
        session.devices.clear()


def _delay(timeout):
    return None if timeout == proto.NO_TIMEOUT else timeout


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=49152, help="port d'ecoute sur 127.0.0.1 (0 = au choix du systeme)")
    parser.add_argument("--vid", type=lambda value: int(value, 0), default=MOVIDIUS_VID, help="identifiant vendeur USB")
    parser.add_argument("-v", "--verbose", action="store_true", help="journal detaille")
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    relay = Relay(vid=args.vid, port=args.port).start()
    print("Relais NCS1 pret sur 127.0.0.1:%d ; cles presentes : %s" % (
        relay.port, winusb.present_usb_ids(relay.vid) or "aucune"), flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        relay.stop()


if __name__ == "__main__":
    main()
