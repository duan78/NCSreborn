"""Protocole entre le relais USB (Windows) et la passerelle libusb (conteneur).

Trames binaires, petit boutien, sur TCP. Le meme format est implemente en C dans
docker/libusb_relay.c : tout changement ici doit y etre reporte.

  requete   : [u8 op][u32 taille][corps]      le corps commence toujours par l'identifiant de session (u64)
  reponse   : [i32 statut][u32 taille][corps] le statut est un code libusb (0 = succes, negatif = erreur)
"""

import socket
import struct

OP_ATTACH = 9   # cette connexion est la connexion de controle de la session
OP_LIST = 1
OP_OPEN = 2
OP_CLOSE = 3
OP_BULK_OUT = 4
OP_BULK_IN = 5
OP_CONTROL = 6
OP_ABORT = 7
OP_PING = 8
NAMES = {OP_ATTACH: "attach", OP_LIST: "list", OP_OPEN: "open", OP_CLOSE: "close", OP_BULK_OUT: "bulk_out",
         OP_BULK_IN: "bulk_in", OP_CONTROL: "control", OP_ABORT: "abort", OP_PING: "ping"}

PROTOCOL_VERSION = 1
NO_TIMEOUT = 0xFFFFFFFF  # delai infini (libusb : timeout 0)

# Identifiants de la cle, dans ses deux etats : ce module n'appelle rien de Windows, il est importe partout
MOVIDIUS_VID = 0x03E7
PID_BOOTLOADER, PID_FIRMWARE = 0x2150, 0xF63B

# Entete d'une liste de peripheriques, puis par entree : vid, pid, revision, bus, adresse, nb ports, ports,
# taille de l'identifiant d'instance + identifiant, taille du descripteur de peripherique + descripteur,
# taille du descripteur de configuration + descripteur.
DEVICE_ENTRY = "<HHHBBB"


def recv_exact(conn, count):
    """Lit exactement count octets ; renvoie None si le correspondant a coupe la connexion."""
    parts, remaining = [], count
    while remaining:
        chunk = conn.recv(min(remaining, 1 << 20))
        if not chunk:
            return None
        parts.append(chunk)
        remaining -= len(chunk)
    return b"".join(parts)


def read_request(conn):
    """Lit une requete ; renvoie (op, corps) ou None en fin de connexion."""
    head = recv_exact(conn, 5)
    if head is None:
        return None
    op, size = struct.unpack("<BI", head)
    body = recv_exact(conn, size) if size else b""
    if body is None:
        return None
    return op, body


def read_response(conn):
    """Lit une reponse ; renvoie (statut, corps) ou None en fin de connexion."""
    head = recv_exact(conn, 8)
    if head is None:
        return None
    status, size = struct.unpack("<iI", head)
    body = recv_exact(conn, size) if size else b""
    if body is None:
        return None
    return status, body


def write_frame(conn, head_format, head_fields, body=b""):
    conn.sendall(struct.pack(head_format, *head_fields, len(body)) + body)


def device_entry(instance, vid, pid, address, device_descriptor, config_descriptor):
    name = instance.encode("utf-8")
    return (struct.pack(DEVICE_ENTRY, vid, pid, device_descriptor[12] | (device_descriptor[13] << 8), 1, address, 1)
            + b"\x01" + struct.pack("<H", len(name)) + name
            + struct.pack("<H", len(device_descriptor)) + device_descriptor
            + struct.pack("<H", len(config_descriptor)) + config_descriptor)


def connect(host, port, timeout=10.0):
    conn = socket.create_connection((host, port), timeout=timeout)
    conn.settimeout(None)
    return conn
