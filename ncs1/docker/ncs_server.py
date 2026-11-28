#!/usr/bin/env python3
"""Moteur d'inference de la cle NCS1, dans le conteneur (Python 3.6, OpenVINO 2020.3.2).

Le moteur attend les requetes du client Windows sur une prise TCP (ncs_rpc.py) ; son journal
part sur la sortie d'erreur. L'USB passe par la passerelle libusb chargee par LD_PRELOAD,
qui parle au relais qui tourne sur Windows.

Operations : hello, devices, load, infer, wait, bench, unload, shutdown.
"""

import os
import shutil
import sys
import tempfile
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
from ncs_rpc import Channel, Disconnected, listen  # noqa: E402
from openvino.inference_engine import IECore  # noqa: E402

MYRIAD = "MYRIAD"
PORT = 4999
MODELS_DIR = "/tmp/ncs1/models"  # les fichiers envoyes par le client y sont ecrits
TRACE = os.environ.get("NCSD_TRACE") == "1"  # contenu des entrees et sorties dans le journal
PRECISIONS = {"FP16": np.float16, "FP32": np.float32, "FP64": np.float64, "I8": np.int8, "I16": np.int16,
              "I32": np.int32, "I64": np.int64, "U8": np.uint8, "U16": np.uint16, "BOOL": np.bool_}
TRACE = os.environ.get("NCSD_TRACE") == "1"  # contenu des entrees et sorties dans le journal
DEVICE_METRICS = ("FULL_DEVICE_NAME", "SUPPORTED_METRICS", "SUPPORTED_CONFIG_KEYS",
                  "OPTIMIZATION_CAPABILITIES", "RANGE_FOR_ASYNC_INFER_REQUESTS")


def log(text, *args):
    sys.stderr.write("[moteur %s] %s\n" % (time.strftime("%H:%M:%S"), text % args if args else text))
    sys.stderr.flush()


def plain(value):
    """Rend une valeur du moteur serialisable en JSON."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, dict):
        return dict((str(key), plain(item)) for key, item in value.items())
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)


def describe(data):
    return {"name": data.name, "precision": data.precision, "layout": data.layout, "shape": list(data.shape)}


def as_blob(array, dtype, stored):
    """Tableau `array` au format `dtype` de la precision du bloc, presente sous le type `stored`
    de l'API Python du moteur.

    Cette API represente un bloc FP16 par un tableau int16 (les bits des demi-flottants, car
    son ancien Cython ne sait pas exposer le demi-flottant) : on convertit selon la vraie
    precision, puis on montre les bits sous le type attendu.
    """
    array = np.ascontiguousarray(array, dtype)
    stored = np.dtype(stored)
    if array.dtype.itemsize != stored.itemsize:
        raise ValueError("bloc de type %s, incompatible avec la precision %s" % (stored, array.dtype))
    return array if array.dtype == stored else array.view(stored)


class Model:
    """Un reseau compile et charge sur un peripherique."""

    def __init__(self, key, device, network, executable, requests, load_ms, folder):
        self.key, self.device, self.network = key, device, network
        self.executable, self.requests, self.load_ms, self.folder = executable, requests, load_ms, folder
        self.input_names = list(network.inputs.keys())
        self.output_names = list(network.outputs.keys())
        self.dtypes = dict((name, PRECISIONS[network.inputs[name].precision]) for name in self.input_names)
        self.output_dtypes = dict((name, PRECISIONS[network.outputs[name].precision]) for name in self.output_names)
        self.started = {}  # indice de requete -> instant de depart, pour les inferences asynchrones

    def summary(self):
        return {"key": self.key, "inputs": [describe(self.network.inputs[n]) for n in self.input_names],
                "outputs": [describe(self.network.outputs[n]) for n in self.output_names],
                "requests": len(self.requests), "load_ms": self.load_ms}


def release(model):
    """Libere la cle et efface les fichiers envoyes pour ce modele."""
    del model.executable, model.requests, model.network
    if model.folder:
        shutil.rmtree(model.folder, ignore_errors=True)


def op_hello(core, models, params, tensors):
    return {"build": core.get_versions("CPU")["CPU"].build_number if "CPU" in core.available_devices else "",
            "python": sys.version.split()[0], "devices": list(core.available_devices)}, {}


def op_devices(core, models, params, tensors):
    found = list(core.available_devices)
    info = {}
    for device in found:
        entry = {}
        for metric in DEVICE_METRICS:
            try:
                entry[metric.lower()] = plain(core.get_metric(device, metric))
            except Exception:  # noqa: BLE001 - metrique absente de ce peripherique
                pass
        try:
            entry["build"] = core.get_versions(device)[device].build_number
        except Exception:  # noqa: BLE001
            pass
        try:  # les reglages acceptes par le greffon, et leur valeur en cours
            entry["config"] = dict((str(key), plain(core.get_config(device, key)))
                                   for key in core.get_metric(device, "SUPPORTED_CONFIG_KEYS"))
        except Exception:  # noqa: BLE001
            pass
        info[device] = entry
    return {"devices": found, "info": info}, {}


def op_load(core, models, params, tensors):
    """Charge un reseau : fichiers envoyes par le client, ou deja presents dans le conteneur."""
    key = params.get("key") or "model%d" % (len(models) + 1)
    previous = models.pop(key, None)
    if previous is not None:  # un meme chargement remplace le precedent
        release(previous)
    folder = xml = weights = None
    if "xml" in tensors:
        os.makedirs(MODELS_DIR, exist_ok=True)
        folder = tempfile.mkdtemp(prefix=key + "-", dir=MODELS_DIR)
        for name in ("xml", "bin"):
            with open(os.path.join(folder, "net." + name), "wb") as handle:
                handle.write(tensors[name].tobytes())
        xml, weights = os.path.join(folder, "net.xml"), os.path.join(folder, "net.bin")
    else:
        xml, weights = params["xml"], params["bin"]
    try:
        network = core.read_network(xml, weights)
        device = params.get("device", MYRIAD)
        # La cle calcule en FP16 : ses entrees et sorties sont par defaut en FP16. Les autres
        # peripheriques (CPU notamment) ne l'acceptent pas : FP32, que le moteur convertit.
        precision = params.get("precision") or ("FP16" if device.upper().startswith(MYRIAD) else "FP32")
        for data in list(network.inputs.values()) + list(network.outputs.values()):
            data.precision = precision
            if len(data.shape) == 4:
                data.layout = "NCHW"
            elif len(data.shape) == 2:
                data.layout = "NC"
        start = time.perf_counter()
        executable = core.load_network(network, device, dict(params.get("config") or {}))
        load_ms = (time.perf_counter() - start) * 1000
        # Cette API ne sait pas creer de requete : on prend celles que le greffon a faites au chargement.
        requests = list(executable.requests)[:max(1, int(params.get("requests", 1)))]
    except Exception:
        if folder:
            shutil.rmtree(folder, ignore_errors=True)
        raise
    model = Model(key, device, network, executable, requests, load_ms, folder)
    models[key] = model
    log("reseau charge en %.0f ms (%s)" % (load_ms, ", ".join(
        "%s %s" % (item["name"], item["shape"]) for item in model.summary()["outputs"])))
    return model.summary(), {}


def op_unload(core, models, params, tensors):
    model = models.pop(params["key"], None)
    if model is not None:
        release(model)
    return {}, {}


def feed_of(model, tensors):
    missing = [name for name in model.input_names if name not in tensors]
    if missing:
        raise ValueError("entrees manquantes : %s" % ", ".join(missing))
    feed = {}
    for name in model.input_names:
        value = np.ascontiguousarray(tensors[name])
        expected = tuple(model.network.inputs[name].shape)
        if tuple(value.shape) != expected:
            raise ValueError("entree %s : forme %s, attendue %s" % (name, tuple(value.shape), expected))
        # La cle attend ses entrees en FP16 : c'est ici qu'on les convertit.
        feed[name] = as_blob(tensors[name], model.dtypes[name], model.requests[0].inputs[name].dtype)
    return feed


def outputs_of(model, request):
    """Sorties achevees d'une requete, converties dans leur vraie precision."""
    result = {}
    for name in model.output_names:
        array = request.outputs[name].copy()
        result[name] = array if array.dtype == model.output_dtypes[name] else array.view(model.output_dtypes[name])
    return result


def trace(tag, arrays):
    """Journalise le contenu des entrees ou des sorties d'une inference (NCSD_TRACE=1)."""
    for name, array in arrays.items():
        values = np.asarray(array, np.float32)
        log("%s %s %s %s : min %.4f, max %.4f, %.0f %% de zero(s)", tag, name, array.dtype, list(array.shape),
            values.min(), values.max(), 100.0 * (values == 0).mean())


def collect(model, index):
    """Attend la fin d'une requete ; renvoie (sorties, duree en ms)."""
    request = model.requests[index]
    request.wait()
    elapsed = (time.perf_counter() - model.started.pop(index, time.perf_counter())) * 1000
    outputs = outputs_of(model, request)
    if TRACE:
        trace("sortie", outputs)
    return outputs, elapsed


def op_infer(core, models, params, tensors):
    model = models[params["key"]]
    index = int(params.get("request", 0))
    feed = feed_of(model, tensors)
    if TRACE:
        trace("entree", feed)
        log("format du bloc d'entree : %s", ", ".join("%s %s" % (name, model.requests[0].inputs[name].dtype)
                                                     for name in model.input_names))
    model.started[index] = time.perf_counter()
    model.requests[index].async_infer(feed)
    if not params.get("wait", True):
        return {"request": index}, {}
    outputs, elapsed = collect(model, index)
    return {"request": index, "ms": elapsed}, outputs


def op_wait(core, models, params, tensors):
    outputs, elapsed = collect(models[params["key"]], int(params.get("request", 0)))
    return {"ms": elapsed}, outputs


def random_feed(model):
    feed = {}
    for name in model.input_names:
        dtype = model.dtypes[name]
        shape = tuple(model.network.inputs[name].shape)
        if np.issubdtype(dtype, np.integer) or dtype == np.bool_:
            feed[name] = np.random.randint(0, 2, shape).astype(dtype)
        else:
            feed[name] = np.random.uniform(-1, 1, shape).astype(dtype)
        feed[name] = as_blob(feed[name], dtype, model.requests[0].inputs[name].dtype)
    return feed


def op_bench(core, models, params, tensors):
    """Mesure cote moteur, avec des entrees aleatoires (ou fournies) : pas de transfert vers Windows."""
    model = models[params["key"]]
    warmup, runs = int(params.get("warmup", 5)), int(params.get("runs", 50))
    depth = max(1, min(int(params.get("pipeline", 1)), len(model.requests)))
    feed = feed_of(model, tensors) if all(name in tensors for name in model.input_names) else random_feed(model)
    for _ in range(warmup):
        model.requests[0].infer(feed)
    samples, pending = [], {}
    start = time.perf_counter()
    for i in range(runs):
        index = i % depth
        if index in pending:
            model.requests[index].wait()
            samples.append((time.perf_counter() - pending.pop(index)) * 1000)
        model.requests[index].async_infer(feed)
        pending[index] = time.perf_counter()
    for index, began in sorted(pending.items()):
        model.requests[index].wait()
        samples.append((time.perf_counter() - began) * 1000)
    total = time.perf_counter() - start
    ordered = sorted(samples)
    count = len(ordered)
    return {"runs": count, "pipeline": depth,
            "latency_ms": {"mean": sum(ordered) / count, "min": ordered[0], "p50": ordered[count // 2],
                           "max": ordered[-1]},
            "fps": count / total, "total_s": total}, {}


def op_shutdown(core, models, params, tensors):
    return {}, {}


HANDLERS = {"hello": op_hello, "devices": op_devices, "load": op_load, "unload": op_unload, "infer": op_infer,
            "wait": op_wait, "bench": op_bench, "shutdown": op_shutdown}


def serve(core, channel):
    """Traite les requetes d'un client jusqu'a sa deconnexion ; renvoie Vrai sur demande d'arret."""
    models = {}
    try:
        while True:
            params, tensors = channel.receive()
            op = params.get("op")
            start = time.perf_counter()
            try:
                result, outputs = HANDLERS[op](core, models, params, tensors)
                result["ok"] = True
            except Exception as error:  # noqa: BLE001 - l'erreur part au client, la trace au journal
                traceback.print_exc()
                result, outputs = {"ok": False, "op": op, "error": "%s: %s" % (type(error).__name__, error)}, {}
            result["id"] = params.get("id")
            channel.send(result, outputs)
            log("%s %s en %.0f ms", op, "ok" if result.get("ok") else "ERREUR " + result.get("error", ""),
                (time.perf_counter() - start) * 1000)
            if op == "shutdown":
                return True
    except (Disconnected, OSError, ValueError):
        return False
    finally:
        for model in models.values():  # le client parti, la cle est rendue
            release(model)


def main():
    server = listen(PORT)  # avant d'initialiser le moteur : un client qui arrive deja attend ici
    core = IECore()
    log("pre : %s", ", ".join(core.available_devices) or "aucun peripherique")
    while True:
        connection, _ = server.accept()
        connection.settimeout(None)
        log("client connecte")
        stop = serve(core, Channel(connection))
        connection.close()
        log("client deconnecte")
        if stop:
            break
    server.close()
    log("arret")


if __name__ == "__main__":
    main()
