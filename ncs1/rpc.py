"""Trames d'echange entre le client Windows et le moteur d'inference du conteneur.

Compatible Python 3.6 (le conteneur) comme 3.10+ (Windows). Chaque message :

    [u32 taille du json][json][u32 taille des tenseurs][tenseurs]

et les tenseurs, en petit boutien :

    [u32 nombre] puis pour chacun [u16 taille du nom][nom][u8 type][u8 rang][rang x u32 dimensions]
    [u32 taille des donnees][donnees brutes, ordre C]

Les messages circulent sur une prise TCP publiee sur la boucle locale de Windows : on ne se
fie pas aux entrees/sorties standard de `docker run`, qui perdent parfois des donnees.

Ce fichier est copie tel quel dans l'image Docker : ne pas y mettre de dependance autre que numpy.
"""

import json
import socket
import struct

import numpy as np

DTYPES = {0: np.float32, 1: np.float16, 2: np.uint8, 3: np.int32, 4: np.int64, 5: np.uint16,
          6: np.int8, 7: np.bool_, 8: np.float64, 9: np.int16}
CODES = {np.dtype(dtype): code for code, dtype in DTYPES.items()}


def encode_tensors(tensors):
    parts = [struct.pack("<I", len(tensors))]
    for name, array in tensors.items():
        raw_name = name.encode("utf-8")
        array = np.ascontiguousarray(array)
        parts.append(struct.pack("<H", len(raw_name)) + raw_name)
        parts.append(struct.pack("<BB", CODES[array.dtype], array.ndim) + struct.pack("<%dI" % array.ndim, *array.shape))
        data = array.tobytes()
        parts.append(struct.pack("<I", len(data)) + data)
    return b"".join(parts)


def decode_tensors(data):
    tensors, offset = {}, 4
    for _ in range(struct.unpack_from("<I", data, 0)[0]):
        name_length = struct.unpack_from("<H", data, offset)[0]
        offset += 2
        name = data[offset:offset + name_length].decode("utf-8")
        offset += name_length
        code, rank = struct.unpack_from("<BB", data, offset)
        offset += 2
        shape = struct.unpack_from("<%dI" % rank, data, offset)
        offset += 4 * rank
        size = struct.unpack_from("<I", data, offset)[0]
        offset += 4
        tensors[name] = np.frombuffer(data[offset:offset + size], dtype=DTYPES[code]).reshape(shape).copy()
        offset += size
    return tensors


def encode_message(payload, tensors=None):
    body = json.dumps(payload).encode("utf-8")
    blob = encode_tensors(tensors or {})
    return struct.pack("<II", len(body), len(blob)) + body + blob


class Disconnected(Exception):
    """Le correspondant a coupe la connexion."""


class Channel:
    """Echange de messages sur une prise TCP."""

    def __init__(self, sock):
        self.sock = sock

    def _read_exact(self, count):
        parts, remaining = [], count
        while remaining:
            chunk = self.sock.recv(min(remaining, 1 << 20))
            if not chunk:
                raise Disconnected()
            parts.append(chunk)
            remaining -= len(chunk)
        return b"".join(parts)

    def send(self, payload, tensors=None):
        self.sock.sendall(encode_message(payload, tensors))

    def receive(self, timeout=None):
        """(json, tenseurs) ; attends `timeout` secondes au plus (None : sans limite)."""
        self.sock.settimeout(timeout)
        head = self._read_exact(8)
        json_length, tensors_length = struct.unpack("<II", head)
        body = self._read_exact(json_length + tensors_length)
        payload = json.loads(body[:json_length].decode("utf-8"))
        return payload, decode_tensors(body[json_length:]) if tensors_length else {}

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


def listen(port):
    """Prise en ecoute sur tous les interfaces du conteneur (publiee par Docker sur 127.0.0.1)."""
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", port))
    server.listen(2)
    return server


def connect(host, port, timeout=10.0):
    sock = socket.create_connection((host, port), timeout=timeout)
    sock.settimeout(None)
    return Channel(sock)
