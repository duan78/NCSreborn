"""Acces USB en espace utilisateur sous Windows, via WinUSB, sans aucune dependance.

La cle NCS1 s'annonce elle-meme comme peripherique WinUSB (descripteurs WCID), dans ses
deux etats : bootloader (03e7:2150) et firmware (03e7:f63b). Windows charge donc son
pilote WinUSB generique tout seul et un programme ordinaire peut lui parler, sans
installation de pilote ni privilege administrateur.
"""
import contextlib
import ctypes as C
import logging
import threading
import time
import uuid
from ctypes import wintypes as wt

log = logging.getLogger("ncs1.winusb")

GENERIC_READ, GENERIC_WRITE = 0x80000000, 0x40000000
FILE_SHARE_READ, FILE_SHARE_WRITE = 1, 2
OPEN_EXISTING, FILE_FLAG_OVERLAPPED = 3, 0x40000000
INFINITE, WAIT_OBJECT_0 = 0xFFFFFFFF, 0
ERROR_NO_MORE_ITEMS, ERROR_IO_PENDING = 259, 997
DIGCF_PRESENT, DIGCF_DEVICEINTERFACE = 0x02, 0x10
DESCRIPTOR_TIMEOUT_MS = 2000
CLOSE_GRACE_S = 3.0  # delai laisse aux transferts annules pour se terminer
PIPE_AUTO_CLEAR_STALL = 0x02
DEVICE_SPEED = 1
SPEEDS = {0: "basse vitesse (1,5 Mbit/s)", 1: "pleine vitesse (12 Mbit/s)", 2: "haute vitesse (480 Mbit/s)",
          3: "SuperSpeed (5 Gbit/s ou plus)"}

# Le relais parle le vocabulaire de libusb, que la passerelle transmet telle quelle.
LIBUSB_SUCCESS, LIBUSB_ERROR_IO = 0, -1
LIBUSB_ERROR_NOT_FOUND, LIBUSB_ERROR_NO_DEVICE, LIBUSB_ERROR_BUSY = -5, -4, -6
LIBUSB_ERROR_TIMEOUT, LIBUSB_ERROR_PIPE, LIBUSB_ERROR_INTERRUPTED = -7, -9, -10
LIBUSB_ERROR_NO_MEM, LIBUSB_ERROR_OTHER = -11, -99
LIBUSB_CODES = {"success": LIBUSB_SUCCESS, "io": LIBUSB_ERROR_IO, "not_found": LIBUSB_ERROR_NOT_FOUND,
                "no_device": LIBUSB_ERROR_NO_DEVICE, "busy": LIBUSB_ERROR_BUSY, "timeout": LIBUSB_ERROR_TIMEOUT,
                "stall": LIBUSB_ERROR_PIPE, "aborted": LIBUSB_ERROR_INTERRUPTED,
                "no_mem": LIBUSB_ERROR_NO_MEM, "other": LIBUSB_ERROR_OTHER}
# Erreurs Windows -> statuts ci-dessus. Tout le reste est une erreur d'entree/sortie.
WINUSB_ERRORS = {995: "aborted", 121: "stall", 170: "busy", 2: "no_device", 6: "no_device", 31: "no_device",
                 1167: "no_device", 8: "no_mem"}


class GUID(C.Structure):
    _fields_ = [("Data1", wt.DWORD), ("Data2", wt.WORD), ("Data3", wt.WORD), ("Data4", C.c_ubyte * 8)]


class SP_DEVICE_INTERFACE_DATA(C.Structure):
    _fields_ = [("cbSize", wt.DWORD), ("InterfaceClassGuid", GUID), ("Flags", wt.DWORD), ("Reserved", C.c_size_t)]


class SP_DEVINFO_DATA(C.Structure):
    _fields_ = [("cbSize", wt.DWORD), ("ClassGuid", GUID), ("DevInst", wt.DWORD), ("Reserved", C.c_size_t)]


class WINUSB_PIPE_INFORMATION(C.Structure):
    # PipeType est une enum C (4 octets), pas un UCHAR.
    _fields_ = [("PipeType", C.c_int), ("PipeId", C.c_ubyte),
                ("MaximumPacketSize", C.c_ushort), ("Interval", C.c_ubyte)]


class OVERLAPPED(C.Structure):
    _fields_ = [("Internal", C.c_size_t), ("InternalHigh", C.c_size_t), ("Offset", wt.DWORD),
                ("OffsetHigh", wt.DWORD), ("hEvent", wt.HANDLE)]


def _guid(name):
    return GUID.from_buffer_copy(uuid.UUID(name).bytes_le)


# Les deux classes d'interface sous lesquelles Windows publie un peripherique WinUSB :
# selon son etat, la cle n'est exploitable que par l'une des deux.
INTERFACE_CLASSES = (_guid("dee824ef-729b-4a0e-9c14-b7117d33a817"), _guid("a5dcbf10-6530-11d2-901f-00c04fb951ed"))

INVALID_HANDLE_VALUE = C.c_void_p(-1).value


def _bind(dll, name, restype, *argtypes):
    fn = getattr(dll, name)
    fn.restype, fn.argtypes = restype, list(argtypes)
    return fn


_k32 = C.WinDLL("kernel32", use_last_error=True)
_setupapi = C.WinDLL("setupapi", use_last_error=True)
_winusb = C.WinDLL("winusb", use_last_error=True)
_cfgmgr32 = C.WinDLL("cfgmgr32")

_CreateFileW = _bind(_k32, "CreateFileW", wt.HANDLE, wt.LPCWSTR, wt.DWORD, wt.DWORD,
                     C.c_void_p, wt.DWORD, wt.DWORD, wt.HANDLE)
_CloseHandle = _bind(_k32, "CloseHandle", wt.BOOL, wt.HANDLE)
_CreateEventW = _bind(_k32, "CreateEventW", wt.HANDLE, C.c_void_p, wt.BOOL, wt.BOOL, wt.LPCWSTR)
_WaitForSingleObject = _bind(_k32, "WaitForSingleObject", wt.DWORD, wt.HANDLE, wt.DWORD)
_GetOverlappedResult = _bind(_k32, "GetOverlappedResult", wt.BOOL, wt.HANDLE,
                             C.POINTER(OVERLAPPED), C.POINTER(wt.DWORD), wt.BOOL)
_SetupDiGetClassDevsW = _bind(_setupapi, "SetupDiGetClassDevsW", wt.HANDLE,
                              C.POINTER(GUID), wt.LPCWSTR, wt.HWND, wt.DWORD)
_SetupDiEnumDeviceInterfaces = _bind(_setupapi, "SetupDiEnumDeviceInterfaces", wt.BOOL, wt.HANDLE,
                                     C.c_void_p, C.POINTER(GUID), wt.DWORD,
                                     C.POINTER(SP_DEVICE_INTERFACE_DATA))
_SetupDiGetDeviceInterfaceDetailW = _bind(_setupapi, "SetupDiGetDeviceInterfaceDetailW", wt.BOOL, wt.HANDLE,
                                          C.POINTER(SP_DEVICE_INTERFACE_DATA), C.c_void_p, wt.DWORD,
                                          C.POINTER(wt.DWORD), C.POINTER(SP_DEVINFO_DATA))
_SetupDiGetDeviceInstanceIdW = _bind(_setupapi, "SetupDiGetDeviceInstanceIdW", wt.BOOL, wt.HANDLE,
                                     C.POINTER(SP_DEVINFO_DATA), wt.LPWSTR, wt.DWORD, C.POINTER(wt.DWORD))
_SetupDiDestroyDeviceInfoList = _bind(_setupapi, "SetupDiDestroyDeviceInfoList", wt.BOOL, wt.HANDLE)
_WinUsb_Initialize = _bind(_winusb, "WinUsb_Initialize", wt.BOOL, wt.HANDLE, C.POINTER(wt.HANDLE))
_WinUsb_Free = _bind(_winusb, "WinUsb_Free", wt.BOOL, wt.HANDLE)
_WinUsb_QueryDeviceInformation = _bind(_winusb, "WinUsb_QueryDeviceInformation", wt.BOOL,
                                       wt.HANDLE, wt.ULONG, C.POINTER(wt.ULONG), C.c_void_p)
_WinUsb_GetDescriptor = _bind(_winusb, "WinUsb_GetDescriptor", wt.BOOL, wt.HANDLE, C.c_ubyte, C.c_ubyte,
                              C.c_ushort, C.POINTER(C.c_ubyte), wt.ULONG, C.POINTER(wt.ULONG),
                              C.POINTER(OVERLAPPED))
_WinUsb_QueryPipe = _bind(_winusb, "WinUsb_QueryPipe", wt.BOOL, wt.HANDLE, C.c_ubyte, C.c_ubyte,
                          C.POINTER(WINUSB_PIPE_INFORMATION))
_WinUsb_SetPipePolicy = _bind(_winusb, "WinUsb_SetPipePolicy", wt.BOOL, wt.HANDLE, C.c_ubyte, wt.ULONG,
                              wt.ULONG, C.c_void_p)
_WinUsb_WritePipe = _bind(_winusb, "WinUsb_WritePipe", wt.BOOL, wt.HANDLE, C.c_ubyte, C.c_void_p,
                          wt.ULONG, C.POINTER(wt.ULONG), C.POINTER(OVERLAPPED))
_WinUsb_ReadPipe = _bind(_winusb, "WinUsb_ReadPipe", wt.BOOL, wt.HANDLE, C.c_ubyte, C.c_void_p,
                         wt.ULONG, C.POINTER(wt.ULONG), C.POINTER(OVERLAPPED))
_WinUsb_AbortPipe = _bind(_winusb, "WinUsb_AbortPipe", wt.BOOL, wt.HANDLE, C.c_ubyte)
_CM_Get_Device_ID_List_SizeW = _bind(_cfgmgr32, "CM_Get_Device_ID_List_SizeW", wt.DWORD,
                                     C.POINTER(wt.ULONG), wt.LPCWSTR, wt.ULONG)
_CM_Get_Device_ID_ListW = _bind(_cfgmgr32, "CM_Get_Device_ID_ListW", wt.DWORD, wt.LPCWSTR, wt.LPWSTR,
                                wt.ULONG, wt.ULONG)


def present_usb_ids(vid):
    """Identifiants d'instance (USB\\VID_xxxx&PID_yyyy\\...) des peripheriques presents de ce vendeur."""
    size = wt.ULONG(0)
    if _CM_Get_Device_ID_List_SizeW(C.byref(size), None, 0x100) != 0:
        return []
    buf = C.create_unicode_buffer(size.value)
    if _CM_Get_Device_ID_ListW(None, buf, size.value, 0x100) != 0:
        return []
    prefix = "USB\\VID_%04X&PID_" % vid
    # Liste multi-sz (UTF-16 termine par deux NUL) : il faut lire tout le tampon.
    return sorted(s for s in C.string_at(C.addressof(buf), C.sizeof(buf)).decode("utf-16-le").split("\x00")
                  if s.upper().startswith(prefix))


def ids_of(instance_id):
    """(VID, PID) d'un identifiant d'instance, ou None."""
    parts = instance_id.upper().split("\\")
    if len(parts) < 2 or parts[0] != "USB" or "&" not in parts[1]:
        return None
    try:
        return tuple(int(field[4:], 16) for field in parts[1].split("&")[:2])
    except ValueError:
        return None


def interface_paths(class_guid):
    """(identifiant d'instance, chemin d'interface) des peripheriques presents de cette classe."""
    found = []
    hdev = _SetupDiGetClassDevsW(C.byref(class_guid), None, None, DIGCF_PRESENT | DIGCF_DEVICEINTERFACE)
    if hdev in (None, INVALID_HANDLE_VALUE):
        raise C.WinError(C.get_last_error())
    try:
        index = 0
        while True:
            iface = SP_DEVICE_INTERFACE_DATA()
            iface.cbSize = C.sizeof(iface)
            if not _SetupDiEnumDeviceInterfaces(hdev, None, C.byref(class_guid), index, C.byref(iface)):
                if C.get_last_error() == ERROR_NO_MORE_ITEMS:
                    break
                raise C.WinError(C.get_last_error())
            needed = wt.ULONG(0)
            _SetupDiGetDeviceInterfaceDetailW(hdev, C.byref(iface), None, 0, C.byref(needed), None)
            buf = C.create_string_buffer(needed.value)
            C.cast(buf, C.POINTER(wt.DWORD))[0] = 8  # sizeof(SP_DEVICE_INTERFACE_DETAIL_DATA_W)
            devinfo = SP_DEVINFO_DATA()
            devinfo.cbSize = C.sizeof(devinfo)
            if not _SetupDiGetDeviceInterfaceDetailW(hdev, C.byref(iface), buf, needed.value, None,
                                                     C.byref(devinfo)):
                raise C.WinError(C.get_last_error())
            instance = C.create_unicode_buffer(1024)
            _SetupDiGetDeviceInstanceIdW(hdev, C.byref(devinfo), instance, 1024, None)
            found.append((instance.value, C.wstring_at(C.addressof(buf) + 4)))
            index += 1
    finally:
        _SetupDiDestroyDeviceInfoList(hdev)
    return found


def _open_winusb(path):
    # WinUsb_Initialize refuse sur cette version de Windows les descripteurs synchrones.
    handle = _CreateFileW(path, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, None,
                          OPEN_EXISTING, FILE_FLAG_OVERLAPPED, None)
    if handle in (None, INVALID_HANDLE_VALUE):
        raise C.WinError(C.get_last_error())
    try:
        winusb = wt.HANDLE()
        if not _WinUsb_Initialize(handle, C.byref(winusb)):
            raise C.WinError(C.get_last_error())
    except Exception:
        _CloseHandle(handle)
        raise
    return handle, winusb


class UsbDevice:
    """Une interface WinUSB ouverte. Les transferts peuvent venir de plusieurs threads."""

    def __init__(self, instance_id):
        self.instance_id = instance_id
        self.vid, self.pid = ids_of(instance_id) or (None, None)
        wanted = instance_id.upper()
        error = None
        for class_guid in INTERFACE_CLASSES:
            for owner, path in interface_paths(class_guid):
                if owner.upper() != wanted:
                    continue
                try:
                    self._file, self._winusb = _open_winusb(path)
                    break
                except OSError as e:  # selon son etat, la cle n'est exploitable que par une des classes
                    error = e
            if getattr(self, "_winusb", None) is not None:
                break
        else:
            raise error or OSError("aucune interface pour %s" % instance_id)
        self._guard = threading.Condition()
        self._active, self._closed = 0, False
        self._endpoints = self._find_pipes()
        auto_clear = wt.ULONG(1)
        for endpoint in self._endpoints:
            _WinUsb_SetPipePolicy(self._winusb, endpoint, PIPE_AUTO_CLEAR_STALL, C.sizeof(wt.ULONG), C.byref(auto_clear))
        log.debug("ouverture de %s (%02x:%02x), endpoints %s", instance_id, self.vid, self.pid, self.endpoints)

    def _find_pipes(self):
        """Endpoints utilisables : adresse (bit 7 = entree) -> informations.

        L'identifiant de pipe attendu par WinUsb_ReadPipe et WinUsb_WritePipe est l'adresse
        de l'endpoint, pas son rang.
        """
        endpoints, index = {}, 0
        while True:
            info = WINUSB_PIPE_INFORMATION()
            if not _WinUsb_QueryPipe(self._winusb, 0, index, C.byref(info)):
                break
            endpoints[info.PipeId] = info
            index += 1
        if not endpoints:
            _WinUsb_Free(self._winusb)
            _CloseHandle(self._file)
            raise OSError("aucun endpoint sur %s" % self.instance_id)
        return endpoints

    @property
    def endpoints(self):
        return sorted(self._endpoints)

    def max_packet_size(self, endpoint):
        return self._endpoints[endpoint].MaximumPacketSize

    @contextlib.contextmanager
    def _operation(self):
        """Compte les transferts en cours pour que close() ne libere pas sous leurs pieds."""
        with self._guard:
            if self._closed:
                raise OSError("peripherique ferme")
            self._active += 1
        try:
            yield
        finally:
            with self._guard:
                self._active -= 1
                if not self._active:
                    self._guard.notify_all()

    def close(self):
        """Annule les transferts en cours puis ferme. Un transfert qui refuse de s'arreter ne
        bloque pas l'appelant : on garde alors la poignee ouverte, car son tampon doit rester valide."""
        with self._guard:
            if self._closed:
                return
            self._closed = True
            for endpoint in self._endpoints:
                _WinUsb_AbortPipe(self._winusb, endpoint)
            deadline = time.monotonic() + CLOSE_GRACE_S
            while self._active and self._guard.wait(max(0.0, deadline - time.monotonic())):
                pass
            stuck = self._active
        if stuck:
            log.warning("%s : %d transfert(s) toujours en cours, poignee conservee", self.instance_id, stuck)
            return
        _WinUsb_Free(self._winusb)
        _CloseHandle(self._file)
        log.debug("fermeture de %s", self.instance_id)

    def _transfer(self, pipe, starter, timeout_ms):
        """Lance un transfert asynchrone et attend sa fin ; renvoie (octets transferees, statut).

        Le tampon, l'evenement et la structure OVERLAPPED doivent rester valides jusqu'a la fin
        reelle de la requete : en cas de delai depasse on l'annule, puis on attend sa fin.
        """
        ov = OVERLAPPED()
        ov.hEvent = _CreateEventW(None, True, False, None)
        moved, inflight = wt.ULONG(0), False

        def failed(err):
            status = WINUSB_ERRORS.get(err, "io")
            log.debug("transfert pipe %d en echec : erreur Windows %d -> %s", pipe, err, status)
            return 0, status

        try:
            C.set_last_error(0)
            if not starter(C.byref(moved), C.byref(ov)):
                err = C.get_last_error()
                if err != ERROR_IO_PENDING:
                    return failed(err)
                inflight = True
                wait = INFINITE if timeout_ms is None else max(int(timeout_ms), 0)
                if _WaitForSingleObject(ov.hEvent, wait) != WAIT_OBJECT_0:
                    log.debug("transfert pipe %d : delai de %s ms depasse", pipe, timeout_ms)
                    return 0, "timeout"  # le finally annule la requete et attend sa fin reelle
                # Terminee de facon asynchrone : WinUSB a renseigne la structure, pas l'argument.
                if not _GetOverlappedResult(self._file, C.byref(ov), C.byref(moved), False):
                    return failed(C.get_last_error())
            # Terminee aussitot : WinUSB a renseigne l'argument directement.
            return moved.value, "success"
        finally:
            if inflight:
                _WinUsb_AbortPipe(self._winusb, pipe)
                _GetOverlappedResult(self._file, C.byref(ov), C.byref(moved), True)
            _CloseHandle(ov.hEvent)

    @property
    def speed(self):
        size, speed = wt.ULONG(1), C.c_ubyte(0)
        if _WinUsb_QueryDeviceInformation(self._winusb, DEVICE_SPEED, C.byref(size), C.byref(speed)):
            return SPEEDS.get(speed.value, "inconnue (%d)" % speed.value)
        return "inconnue"

    def descriptor(self, kind, index, langid=0x0409, size=512, timeout_ms=DESCRIPTOR_TIMEOUT_MS):
        """Un descripteur brut (peripherique : kind 1, configuration : 2, chaine : 3)."""
        buf = (C.c_ubyte * max(size, 1))()
        with self._operation():
            got, status = self._transfer(
                0, lambda moved, ov: _WinUsb_GetDescriptor(self._winusb, kind, index, langid, buf, size, moved, ov),
                timeout_ms)
        if status != "success":
            raise OSError("descripteur %02x/%d : %s" % (kind, index, status))
        return bytes(bytearray(buf[:got]))

    def descriptors(self, timeout_ms=DESCRIPTOR_TIMEOUT_MS):
        """Descripteurs bruts : peripherique (18 octets) et configuration complete."""
        device = self.descriptor(0x01, 0, size=18, timeout_ms=timeout_ms)
        head = self.descriptor(0x02, 0, size=9, timeout_ms=timeout_ms)
        return device, self.descriptor(0x02, 0, size=head[2] | (head[3] << 8), timeout_ms=timeout_ms)

    def control(self, request_type, request, value, index, length, timeout_ms=DESCRIPTOR_TIMEOUT_MS):
        """GET_DESCRIPTOR (requete standard 6, vers l'hote) ; renvoie (donnees lues, statut).

        Les autres requetes de controle ne sont pas necessaires au pilote Myriad et la cle
        refuse celles qu'on a essayees par WinUsb_ControlTransfer : non implementees.
        """
        if request_type & 0x60 != 0 or request != 6 or not request_type & 0x80:
            return b"", "other"
        try:
            return self.descriptor(value >> 8, value & 0xFF, index, length), "success"
        except OSError as e:
            log.debug("%s", e)
            return b"", "io"

    def string(self, index):
        if not index:
            return None
        try:
            raw = self.descriptor(0x03, index)
        except OSError:
            return None
        return raw[2:raw[0]].decode("utf-16-le", "replace") if len(raw) >= 2 else None

    def write(self, endpoint, data, timeout_ms=None):
        """Transfert en masse sortant ; renvoie (octets transferes, statut)."""
        size = len(data)
        buf = (C.c_ubyte * max(size, 1)).from_buffer_copy(bytes(data) if size else b"\0")
        with self._operation():
            return self._transfer(
                endpoint, lambda done, ov: _WinUsb_WritePipe(self._winusb, endpoint, buf, size, done, ov),
                timeout_ms)

    def read(self, endpoint, length, timeout_ms=None):
        """Transfert en masse entrant ; renvoie (donnees, statut). Un paquet court termine la lecture."""
        buf = (C.c_ubyte * max(length, 1))()
        with self._operation():
            moved, status = self._transfer(
                endpoint, lambda done, ov: _WinUsb_ReadPipe(self._winusb, endpoint, buf, length, done, ov),
                timeout_ms)
        return bytes(bytearray(buf[:moved])) if status == "success" else b"", status

    def abort(self, endpoint):
        """Annule les transferts en attente sur un endpoint."""
        with self._operation():
            _WinUsb_AbortPipe(self._winusb, endpoint)
