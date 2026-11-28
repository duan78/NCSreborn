"""Echanges directs avec le firmware de la cle, selon le protocole XLink d'OpenVINO 2020.3.

Servent a ce que le moteur ne fait pas tout seul, par exemple ramener la cle a son etat
bootloader sans la debrancher. L'en-tete d'un evenement XLink est ecrite telle quelle sur
le bus (xLinkEventHeader_t, 84 octets, petit boutien) ; elle est suivie de donnees uniquement
pour les ecritures.
"""

import logging
import struct
import time

from . import winusb

log = logging.getLogger("ncs1.xlink")

MOVIDIUS_VID = 0x03E7
PID_BOOTLOADER, PID_FIRMWARE = 0x2150, 0xF63B
ENDPOINT_OUT, ENDPOINT_IN = 0x01, 0x81  # ceux qu'ouvre le moteur (PlatformData.c)
HEADER = struct.Struct("<ii64sIII")  # identifiant, type, nom de flux, flux, taille, indicateurs
PING_REQ, RESET_REQ, PING_RESP, RESET_RESP = 5, 6, 13, 14
REPLY_TIMEOUT_MS = 3000


def _event(kind):
    return HEADER.pack(0, kind, b"\0" * 64, 0, 0, 0)


def _parse(raw):
    if len(raw) < HEADER.size:
        return None
    identifier, kind, name, stream, size, flags = HEADER.unpack(raw[:HEADER.size])
    return {"identifier": identifier, "type": kind, "name": name.rstrip(b"\0").decode("ascii", "replace"),
            "stream": stream, "size": size, "flags": flags}


def sticks(vid=MOVIDIUS_VID):
    """Les cles presentes : (identifiant d'instance, PID, etat)."""
    found = []
    for instance in winusb.present_usb_ids(vid):
        pid = (winusb.ids_of(instance) or (0, 0))[1]
        found.append((instance, pid, {PID_BOOTLOADER: "bootloader", PID_FIRMWARE: "firmware"}.get(pid, "inconnu")))
    return found


def _write(device, request):
    moved, status = device.write(ENDPOINT_OUT, _event(request))
    if status != "success":
        raise OSError("envoi du message %d : %s" % (request, status))


def ping(instance, timeout_ms=REPLY_TIMEOUT_MS):
    """Echange minimal avec le firmware (message de sonde)."""
    device = winusb.UsbDevice(instance)
    try:
        _write(device, PING_REQ)
        raw, status = device.read(ENDPOINT_IN, HEADER.size, timeout_ms)
        if status != "success":
            raise OSError("pas de reponse du firmware au message de sonde : %s" % status)
        return _parse(raw)
    finally:
        device.close()


def reset(instance, timeout_ms=REPLY_TIMEOUT_MS):
    """Demande au firmware de redemarrer la cle.

    Renvoie l'en-tete de son accuse, ou None si la cle est repartie avant de repondre (le
    redemarrage peut emporter la reponse). Apres une sonde, le firmware peut encore emettre
    une demande de flux (graphMonitor) : on lit jusqu'a l'accuse de redemarrage.
    """
    device = winusb.UsbDevice(instance)
    try:
        _write(device, RESET_REQ)
        deadline = time.monotonic() + timeout_ms / 1000.0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            raw, status = device.read(ENDPOINT_IN, HEADER.size, int(remaining * 1000))
            header = _parse(raw) if status == "success" else None
            if header is not None and header["type"] == RESET_RESP:
                return header
            if status != "success":
                return None  # plus de reponse : la cle redemarre
    finally:
        device.close()


def ensure_bootloader(timeout=8.0, vid=MOVIDIUS_VID):
    """Ramene la cle a l'etat bootloader si son firmware tourne, puis attend qu'elle reapparaisse.

    Le moteur ne prend en charge qu'une cle en etat bootloader. Une cle laissee demarree
    par un programme interrompu (ou par une sonde) ne serait pas reconnue.

    """
    for instance, pid, _ in sticks(vid):
        if pid == PID_FIRMWARE:
            try:
                log.info("redemarrage de %s : %s", instance, reset(instance) or "cle repartie")
            except OSError as error:
                log.debug("%s : %s", instance, error)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        pids = {pid for _, pid, _ in sticks(vid)}
        if PID_BOOTLOADER in pids and PID_FIRMWARE not in pids:
            return True
        time.sleep(0.1)
    return False
