"""La cle vue de Windows : etat, caracteristiques, demarrage du firmware.

Tout passe par WinUSB, sans pilote ni privilege : la cle s'annonce elle-meme comme peripherique
WinUSB dans ses deux etats (bootloader 03e7:2150, firmware 03e7:f63b).

Les modules de la cle (winusb, xlink) ne sont charges qu'au moment de s'en servir : ce module
s'importe partout, et `ensure_firmware` y marche (c'est ce que fait `ncs1 build`, sous Linux aussi).
"""

import hashlib
import logging
import os
import subprocess
import sys
import time

from .usbproto import MOVIDIUS_VID, PID_BOOTLOADER, PID_FIRMWARE

log = logging.getLogger("ncs1.device")

FIRMWARE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "firmware", "usb-ma2450.mvcmd")
FIRMWARE_IN_IMAGE = "/opt/intel/openvino_2020.3.355/deployment_tools/inference_engine/lib/intel64/usb-ma2450.mvcmd"
FIRMWARE_SHA256 = "0b068c61eaf25959b2e5b66f4ba8c4de4bf4215cdf02fce30ffdb6b9a7fe13d5"  # de l'image 2020.3.2
ENDPOINT_OUT = 0x01
TYPES = {0: "controle", 1: "isochrone", 2: "masse", 3: "interruption"}
SPEED_NAMES = {"basse vitesse (1,5 Mbit/s)": "basse vitesse", "pleine vitesse (12 Mbit/s)": "pleine vitesse",
               "haute vitesse (480 Mbit/s)": "haute vitesse", "SuperSpeed (5 Gbit/s ou plus)": "SuperSpeed"}


def _windows(quoi):
    """Les fonctions de la cle n'existent que sous Windows (WinUSB) : le dire nettement ailleurs."""
    if sys.platform != "win32":
        raise OSError("%s : la cle ne se pilote que sous Windows, par WinUSB ; ailleurs, Engine(device=\"MOCK\") la "
                      "simule" % quoi)


def list():
    """Les cles branchees, avec leur etat : liste de dict (instance, pid, etat)."""
    _windows("l'etat de la cle")
    from . import xlink
    return [dict(instance=instance, pid=pid, state=state) for instance, pid, state in xlink.sticks(MOVIDIUS_VID)]


def describe(instance):
    """Caracteristiques d'une cle : identite, USB, endpoints, alimentation."""
    _windows("les caracteristiques de la cle")
    from . import winusb
    device = winusb.UsbDevice(instance)
    try:
        raw_device, raw_config = device.descriptors()
        speed = SPEED_NAMES.get(device.speed, device.speed)
        return {
            "instance": instance, "pid": device.pid,
            "state": "bootloader" if device.pid == PID_BOOTLOADER else "firmware" if device.pid == PID_FIRMWARE else "inconnu",
            "vendor": device.string(raw_device[14]), "product": device.string(raw_device[15]),
            "serial": device.string(raw_device[16]),
            # Le descripteur de la cle annonce une version nulle : on ne corrige pas ce qu'elle dit.
            "usb": "%d.%02x" % (raw_device[5], raw_device[4]) if raw_device[4] | raw_device[5] else "version non indiquee",
            "speed": speed,
            "endpoints": ["0x%02X %s %s, paquet max %d" % (
                address, "entree" if address & 0x80 else "sortie",
                TYPES.get(info.PipeType, "?"), info.MaximumPacketSize)
                for address, info in sorted(device._endpoints.items())],
            "bus_powered": not raw_config[7] & 0x40,
            "power_mA": raw_config[8] * (8 if speed == "SuperSpeed" else 2),  # unite de bMaxPower selon la vitesse
        }
    finally:
        device.close()


def ensure_firmware(image=None):
    """Chemin du firmware de la cle, extrait de l'image Docker du moteur s'il manque au paquet.

    Le firmware est livre avec le paquet, pris dans l'image officielle 2020.3.2 (voir le
    dossier firmware/). Seul le demarrage direct (boot) en a besoin ; le moteur, lui, utilise
    celui de son image. Renvoie le chemin du firmware, apres en avoir verifie l'empreinte.
    """
    from .client import ENGINE_IMAGE
    if not os.path.isfile(FIRMWARE):
        os.makedirs(os.path.dirname(FIRMWARE), exist_ok=True)
        container = "ncs1-firmware-%d" % os.getpid()
        quiet = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(["docker", "create", "--name", container, image or ENGINE_IMAGE], check=True, stdout=subprocess.DEVNULL)
        try:
            subprocess.run(["docker", "cp", container + ":" + FIRMWARE_IN_IMAGE, FIRMWARE], check=True)
        finally:
            subprocess.run(["docker", "rm", container], check=False, **quiet)
    with open(FIRMWARE, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    if digest != FIRMWARE_SHA256:
        log.warning("le firmware %s differe de celui de l'image 2020.3.2 (empreinte %s)", FIRMWARE, digest)
    return FIRMWARE


def boot(instance=None, firmware=FIRMWARE, timeout=20.0):
    """Charge le firmware dans une cle en bootloader, directement depuis Windows.

    Renvoie l'identifiant de la cle en etat firmware ; None si elle ne reapparait pas. C'est un
    diagnostic (le moteur fait de lui-meme cette mise en route) : apres, la cle est en etat
    « firmware », qu'il faut ramener au bootloader (reset) avant de s'en servir. Le firmware
    est livre dans le dossier firmware/ du paquet ; s'il manque, python -m ncs1 build
    l'extrait de l'image du moteur.
    """
    _windows("le demarrage direct de la cle")
    from . import winusb
    instance = instance or next((item["instance"] for item in list() if item["pid"] == PID_BOOTLOADER), None)
    if instance is None:
        raise OSError("aucune cle en etat bootloader")
    if not os.path.isfile(firmware):
        raise OSError("firmware absent (%s) : python -m ncs1 build l'extrait de l'image du moteur" % firmware)
    with open(firmware, "rb") as handle:
        image = handle.read()
    device = winusb.UsbDevice(instance)
    try:
        started, sent = time.perf_counter(), 0
        while sent < len(image):
            moved, status = device.write(ENDPOINT_OUT, image[sent:sent + (1 << 20)])
            if status != "success":
                raise OSError("envoi du firmware : %s apres %d octets" % (status, sent))
            sent += moved
        elapsed = time.perf_counter() - started
    finally:
        device.close()
    log.info("firmware envoye : %d octets en %.3f s", sent, elapsed)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        running = [item["instance"] for item in list() if item["pid"] == PID_FIRMWARE]
        if running:
            log.info("firmware demarre %.2f s apres l'envoi", time.perf_counter() - started)
            return running[0]
        time.sleep(0.1)
    return None


def ping(instance=None):
    """Echange minimal avec le firmware d'une cle en etat firmware (sonde XLink)."""
    _windows("la sonde du firmware")
    from . import xlink
    instance = instance or next((item["instance"] for item in list() if item["pid"] == PID_FIRMWARE), None)
    if instance is None:
        raise OSError("aucune cle en etat firmware")
    return xlink.ping(instance)


def reset_to_bootloader():
    """Ramene la cle au bootloader si son firmware tourne (redemarrage XLink). Renvoie un booléen.

    Toute session Engine le fait d'elle-meme a son demarrage ; la commande ncs1 reset ne sert
    qu'a rendre la cle a la main.

    """
    _windows("le redemarrage de la cle")
    from . import xlink
    return xlink.ensure_bootloader()
