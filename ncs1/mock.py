"""La cle simulee : le reseau qu'elle calculerait est execute par onnxruntime, ses entrees partent et ses
sorties reviennent en demi-precision.

Sans la cle ni Docker, tout le reste fonctionne pareil : conversion (le convertisseur ecrit aussi, a cote du
reseau IR, le graphe ONNX de ce que la cle calcule), post-traitement sur l'ordinateur, modele de langage,
serveur, page web. La simulation est optimiste (onnxruntime calcule en flottant, a la vitesse du processeur) :
elle dit si un modele passe et s'il est cable juste, pas s'il est exact sur la cle, ni a quelle vitesse.

    set NCS1_MOCK=1                          puis n'importe quelle commande
    python -m ncs1 selftest --device MOCK    la conversion entiere, sans la cle
    python -m ncs1 llm "Once upon a time"    avec NCS1_MOCK=1

Engine() donne cette cle la des que la simulation est demandee : par l'environnement (NCS1_MOCK=1) ou par
son peripherique (device="MOCK", --device MOCK). Les programmes n'ont rien a changer.
"""

import json
import os
import time

import numpy as np

from .client import Engine, EngineError, Model

ENV = "NCS1_MOCK"
NAME = "MOCK"


def enabled(device=None):
    """La simulation est demandee : par l'environnement (NCS1_MOCK=1) ou par le peripherique « MOCK »."""
    return os.environ.get(ENV, "").strip().lower() not in ("", "0", "false", "off", "non") or \
        str(device or "").upper() == NAME


class MockModel(Model):
    """Un reseau charge sur la cle simulee : onnxruntime execute le graphe de la cle, rien ne quitte l'ordinateur."""

    def __init__(self, engine, directory, key):
        import onnxruntime
        directory = str(directory)
        with open(os.path.join(directory, "model.json"), encoding="utf-8") as handle:
            description = json.load(handle)
        source = description.get("onnx")
        if not source or not os.path.isfile(os.path.join(directory, source)):
            raise FileNotFoundError("rien a simuler dans %s : le graphe de la cle (%s) n'y est pas. Le dossier a ete "
                                    "traduit sans lui : le traduire de nouveau." % (directory, source or "device.onnx"))
        started = time.perf_counter()
        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3  # les avis d'onnxruntime ne nous regardent pas
        self.session = onnxruntime.InferenceSession(os.path.join(directory, source), sess_options=options,
                                                    providers=["CPUExecutionProvider"])
        # Le moteur nomme les sorties d'apres leur couche : la simulation fait comme lui, pour que le client les
        # renomme de la meme facon (Model.attach, Model._finish).
        engine_of = dict((name, engine_name) for engine_name, name in description["engine"].items())
        self.output_engine = [engine_of.get(item.name, item.name) for item in self.session.get_outputs()]
        summary = dict(key=key, load_ms=(time.perf_counter() - started) * 1000,
                       inputs=[dict(name=item.name, shape=[d for d in item.shape]) for item in self.session.get_inputs()],
                       outputs=[dict(name=engine, shape=list(item.shape))
                                for engine, item in zip(self.output_engine, self.session.get_outputs())])
        super().__init__(engine, summary)
        self.attach(directory)
        self._pending, self.buffers = {}, {}  # entrees gardees d'une inference a la suivante (rows)

    def _run(self, inputs, rows=None, keep=()):
        """Les sorties du reseau de la cle, nommees comme le moteur les nomme ; les entrees partent en FP16, et
        celles donnees par une ligne (rows) s'ecrivent dans ce qui a ete donne avant."""
        feed = {}
        for item in self.session.get_inputs():
            name, expected = item.name, tuple(item.shape)
            buffer = self.buffers.get(name)
            if buffer is None or buffer.shape != expected:
                buffer = self.buffers[name] = np.zeros(expected, np.float32)
            if name in inputs:
                value = np.asarray(inputs[name], np.float16).astype(np.float32)
                if rows and name in rows:
                    buffer[:, int(rows[name]):int(rows[name]) + 1] = value
                else:
                    buffer[...] = value
            elif name not in keep and not (rows and name in rows):
                raise ValueError("entree(s) manquante(s) : %s" % name)
            feed[name] = buffer
        started = time.perf_counter()
        values = self.session.run(None, feed)
        return dict((engine, np.asarray(value, np.float16)) for engine, value in zip(self.output_engine, values)), \
            (time.perf_counter() - started) * 1000

    def infer(self, inputs, rows=None, keep=()):
        self._feed(inputs, rows, keep)  # les memes reproches que le moteur : une entree qui manque
        outputs, ms = self._run(inputs, rows, keep)
        return self._finish(outputs, inputs), ms

    def start(self, inputs, request=0, rows=None, keep=()):
        self._started[request] = inputs
        self._pending[request] = self.infer(inputs, rows, keep)  # calcule tout de suite : la cle simulee ne sait pas attendre
        return request

    def wait(self, request=0):
        self._started.pop(request, None)
        return self._pending.pop(request)

    def bench(self, runs=50, warmup=5, pipeline=1):
        """Les entrees sont nulles : seule la duree du graphe de la cle est mesuree."""
        feed = dict((name, np.zeros(shape, np.float32)) for name, shape in self.inputs.items())
        for _ in range(warmup):
            self._run(feed)
        samples = [self._run(feed)[1] for _ in range(runs)]
        ordered = sorted(samples)
        total = sum(samples)
        return {"runs": runs, "pipeline": 1,
                "latency_ms": {"mean": total / runs, "min": ordered[0], "p50": ordered[runs // 2], "max": ordered[-1]},
                "fps": runs / total * 1000 if total else 0.0, "total_s": total / 1000}


class MockEngine(Engine):
    """La cle simulee : la meme interface que le moteur dans son conteneur, sans conteneur ni cle."""

    def __init__(self, image=None, device=NAME, relay_port=0, verbose=False, recover=True):
        super().__init__(device=NAME)

    def start(self):
        import onnxruntime
        self.build = "cle simulee : onnxruntime %s execute le graphe de la cle" % onnxruntime.__version__
        self.devices_seen = ["CPU", NAME]
        return self

    def close(self):
        self.loaded.clear()

    def devices(self):
        return {"devices": list(self.devices_seen),
                "info": {NAME: {"full_device_name": "cle simulee (onnxruntime, demi-precision aux entrees et aux sorties)"}}}

    def load(self, directory, precision=None, config=None, requests=1, key=None, device=None):
        key = key or os.path.basename(os.path.normpath(os.path.abspath(directory)))
        model = MockModel(self, directory, key)
        self.loaded.add(key)
        return model

    def call(self, op, tensors=None, **params):
        if op == "hello":
            return {"build": self.build, "devices": list(self.devices_seen)}, {}
        if op == "devices":
            return self.devices(), {}
        if op == "ping":
            return {"bytes": sum(np.asarray(value).nbytes for value in (tensors or {}).values())}, {}
        if op == "unload":
            self.loaded.discard(params.get("key"))
            return {}, {}
        raise EngineError("l'operation %s n'existe pas sur la cle simulee" % op)
