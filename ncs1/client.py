"""Le moteur d'inference dans son conteneur Docker, branche sur la cle par le relais.

Tout tient dans un objet : le relais USB (fil d'execution local, boucle locale uniquement),
le conteneur, et l'echange de messages avec le moteur qu'il contient, par une prise TCP
publiee sur 127.0.0.1. Les fichiers d'un modele sont envoyes par ce meme canal : rien a
monter ni a copier.

    with Engine() as engine:
        model = engine.load("mon_modele")          # dossier contenant net.xml et net.bin
        outputs, ms = model.infer({"input": image})
"""

import logging
import os
import socket
import subprocess
import threading
import time

import numpy as np

from . import rpc

log = logging.getLogger("ncs1.client")

ENGINE_IMAGE = "ncs1-runtime:2020.3.2"
ENGINE_PORT = 4999  # porte du moteur dans le conteneur
IR_FILES = ("net.xml", "net.bin")
START_TIMEOUT_S = 180.0  # lancement de Docker puis chargement des plugins du moteur
CALL_TIMEOUT_S = 3600.0


class EngineError(RuntimeError):
    """Le moteur a refuse une requete."""


class EngineClosed(EngineError):
    """Le moteur n'est pas joignable, ou n'a pas repondu a temps."""


def read_ir(directory):
    """Contenu des fichiers d'un reseau IR, prets a partir vers le moteur."""
    tensors = {}
    for name in IR_FILES:
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        with open(path, "rb") as handle:
            tensors[name.split(".")[1]] = np.frombuffer(handle.read(), dtype=np.uint8)
    return tensors


class Model:
    """Un reseau compile et charge sur un peripherique par le moteur."""

    def __init__(self, engine, summary):
        self._engine = engine
        self.summary = summary
        self.key = summary["key"]
        self.inputs = {item["name"]: item["shape"] for item in summary["inputs"]}
        self.outputs = {item["name"]: item["shape"] for item in summary["outputs"]}
        self.load_ms = summary.get("load_ms")
        self.host, self.rename = None, {}  # post-traitement de l'ordinateur, noms de sorties du modele
        self._started = {}

    def attach(self, directory):
        """Lit la description du modele converti (model.json, ecrit par la conversion).

        Le moteur nomme les sorties d'apres leur couche : on les renomme en tenseurs du modele.
        Quand celui-ci ne tient pas entier sur la cle, branche aussi son post-traitement
        (host.onnx) : la cle s'arrete la ou elle refuse, l'ordinateur finit avec onnxruntime,
        et infer() rend les sorties du modele entier.
        """
        import json
        path = os.path.join(directory, "model.json")
        if not os.path.isfile(path):
            return
        with open(path, encoding="utf-8") as handle:
            description = json.load(handle)
        self.rename = dict(description.get("engine") or {})
        self.outputs = dict((name, shape) for name, shape in description["outputs"])
        if description.get("host"):
            import onnxruntime
            options = onnxruntime.SessionOptions()
            options.log_severity_level = 3  # les avis d'onnxruntime ne nous regardent pas
            session = onnxruntime.InferenceSession(os.path.join(directory, "host.onnx"), sess_options=options,
                                                   providers=["CPUExecutionProvider"])
            self.host = (session, description["host"])

    def _finish(self, outputs, inputs):
        """Sorties du modele : celles de la cle, renommees, puis passees dans le post-traitement."""
        outputs = dict((self.rename.get(name, name), value) for name, value in outputs.items())
        if self.host is None:
            return outputs
        session, names = self.host
        feed = dict((name, np.asarray(outputs[name], np.float32) if name in outputs else np.asarray(inputs[name]))
                    for name in names)
        outputs.update(zip([item.name for item in session.get_outputs()], session.run(None, feed)))
        return dict((name, outputs[name]) for name in self.outputs if name in outputs)

    def _feed(self, inputs, rows=None, keep=()):
        """Les entrees presentes, en tableaux numpy ; manque celle qui n'est donnee ni en entier, ni par une ligne
        (rows), ni laissee telle que le moteur l'a (keep)."""
        missing = [name for name in self.inputs if name not in inputs and not (rows and name in rows) and name not in keep]
        if missing:
            raise ValueError("entree(s) manquante(s) : %s" % ", ".join(missing))
        return {name: np.asarray(inputs[name]) for name in self.inputs if name in inputs}

    def start(self, inputs, request=0, rows=None, keep=()):
        """Lance une inference sans attendre son resultat ; renvoie le numero de requete."""
        self._started[request] = inputs
        self._engine.call("infer", tensors=self._feed(inputs, rows, keep), key=self.key, request=request, wait=False,
                          rows=rows, keep=list(keep))
        return request

    def wait(self, request=0):
        """Attend la fin d'une requete lancee par start ; renvoie (sorties, duree en ms)."""
        payload, outputs = self._engine.call("wait", key=self.key, request=request)
        return self._finish(outputs, self._started.pop(request, {})), payload["ms"]

    def infer(self, inputs, rows=None, keep=()):
        """Inference bloquante ; renvoie (sorties, duree en ms sur le peripherique).

        rows : {entree : position} pour une entree donnee par une seule de ses lignes (le long de l'axe 1) ;
        keep : les entrees laissees telles que le moteur les a eues a l'inference precedente. Le moteur garde
        chaque entree d'un reseau d'une inference a la suivante : c'est la memoire d'un modele de langage
        (ncs1.llm), dont 442 Ko par pas deviennent 7 Ko de Windows au moteur.
        """
        payload, outputs = self._engine.call("infer", tensors=self._feed(inputs, rows, keep), key=self.key, rows=rows,
                                             keep=list(keep))
        return self._finish(outputs, inputs), payload["ms"]

    __call__ = infer

    def bench(self, runs=50, warmup=5, pipeline=1):
        """Mesure cote moteur, avec des entrees aleatoires : pas de transfert vers Windows."""
        return self._engine.call("bench", key=self.key, runs=runs, warmup=warmup, pipeline=pipeline)[0]

    def unload(self):
        if self.key in self._engine.loaded:
            self._engine.call("unload", key=self.key)
            self._engine.loaded.discard(self.key)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.unload()


class Engine:
    """Le moteur : relais USB + conteneur + echange de messages. A utiliser avec `with`.

    Sans cle branchee, le moteur fonctionne quand meme sur son peripherique CPU : pratique
    pour verifier un modele. Avec NCS1_MOCK=1 (ou device="MOCK"), c'est la cle simulee qui se
    substitue a lui, sans Docker ni cle (ncs1.mock).

    recover : ramene la cle au bootloader si son firmware tourne encore (defaut).
    env : variables d'environnement supplementaires du conteneur, par exemple
    {"NCSD_EARLY": "0"} pour que la passerelle attende la fin de chaque ecriture (moins vite).
    """

    def __new__(cls, image=ENGINE_IMAGE, device="MYRIAD", **kwargs):
        from . import mock
        return super().__new__(mock.MockEngine if mock.enabled(device) else cls)

    def __init__(self, image=ENGINE_IMAGE, device="MYRIAD", relay_port=0, verbose=False, recover=True, env=None):
        self.image, self.device = image, device
        self._relay_port, self._verbose, self._recover = relay_port, verbose, recover
        self._env = dict(env or {})
        self._name = "ncs1-engine-%d" % os.getpid()
        self.relay = self._process = self._channel = None
        self._lock = threading.Lock()
        self.loaded = set()
        self.build = self.devices_seen = None
        self._counter = 0

    def start(self):
        command = ["docker", "run", "--rm", "--name", self._name, "-p", "127.0.0.1::%d" % ENGINE_PORT]
        if self.device.upper().startswith("MYRIAD"):
            # La cle n'existe que sous Windows, ou WinUSB la pilote : le relais et son redemarrage ne se chargent
            # qu'ici, et seulement pour elle. Sans la cle (le processeur du moteur, sous Linux aussi), rien de tout
            # cela n'est importe.
            from . import xlink
            from .relay import Relay
            if self._recover:
                # Le moteur ne prend qu'une cle en etat bootloader ; une cle laissee en etat firmware
                # par une seance precedente doit donc etre ramenee.
                xlink.ensure_bootloader()
            self.relay = Relay(port=self._relay_port).start()
            command += ["-e", "NCSD_PORT=%d" % self.relay.port]
        # Un moteur oublie du meme nom (un processus mort sans avoir rendu la cle) : on le retire d'abord.
        subprocess.run(["docker", "rm", "-f", self._name], capture_output=True)
        if self._verbose:
            command += ["-e", "NCSD_DEBUG=1", "-e", "NCSD_TRACE=1"]
        command += [part for item in sorted(self._env.items()) for part in ("-e", "%s=%s" % item)]
        command += [self.image]
        log.debug("lancement : %s", " ".join(command))
        try:
            self._process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                             stderr=subprocess.PIPE)
        except OSError as error:
            self.close()
            raise EngineClosed("lancement de Docker impossible : %s" % error)
        threading.Thread(target=self._drain, args=(self._process,), daemon=True).start()
        self._channel, hello = self._join()
        self.build, self.devices_seen = hello["build"], hello["devices"]
        return self

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()

    def _join(self):
        """Attend que Docker publie le port du moteur et que celui-ci reponde a la poignee de main."""
        deadline = time.monotonic() + START_TIMEOUT_S
        while self._process.poll() is None:
            channel = None
            try:
                published = subprocess.run(["docker", "port", self._name, "%d/tcp" % ENGINE_PORT],
                                           capture_output=True, text=True, timeout=20).stdout.strip()
                host, port = published.splitlines()[0].rsplit(":", 1)
                channel = rpc.connect(host, int(port), timeout=max(1.0, deadline - time.monotonic()))
                channel.send({"op": "hello", "id": 0})
                payload, _ = channel.receive(max(1.0, deadline - time.monotonic()))
                if not payload.get("ok"):
                    raise EngineError(payload.get("error") or "erreur inconnue du moteur")
                return channel, payload
            except (rpc.Disconnected, OSError, ValueError, IndexError, socket.timeout,
                    subprocess.SubprocessError):
                if channel is not None:
                    channel.close()  # le moteur n'est pas encore pret : on ressaye
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.25)
        raise EngineClosed("le moteur n'a pas repondu : Docker Desktop est-il lance, l'image %s "
                           "construite ?" % self.image)

    def close(self):
        if self._channel is not None:
            try:
                self._channel.send({"op": "shutdown", "id": 0})
            except OSError:
                pass  # deja parti
            self._channel.close()
            self._channel = None
        process, self._process = self._process, None
        if process is not None:
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
            finally:
                if process.stderr is not None:
                    process.stderr.close()
        if self.relay is not None:
            self.relay.stop()
            self.relay = None
        self.loaded.clear()

    def _drain(self, process):
        for line in process.stderr:
            text = line.decode("utf-8", "replace").rstrip()
            if self._verbose or any(word in text for word in ("rror", "ailed", "[moteur")):
                log.info("[conteneur] %s", text)

    def call(self, op, tensors=None, **params):
        """Envoie une requete au moteur ; renvoie (json de reponse, tenseurs de sortie)."""
        self._counter += 1
        params["op"], params["id"] = op, self._counter
        with self._lock:
            if self._channel is None:
                raise EngineClosed("moteur arrete")
            try:
                self._channel.send(params, tensors)
                payload, outputs = self._channel.receive(CALL_TIMEOUT_S)
            except (rpc.Disconnected, OSError, socket.timeout, ValueError) as error:
                raise EngineClosed("lien avec le moteur coupe : %s" % error)
        if not payload.get("ok"):
            raise EngineError(payload.get("error") or "erreur inconnue du moteur")
        return payload, outputs

    def devices(self):
        """Peripheriques que le moteur voit, avec leurs caracteristiques."""
        return self.call("devices")[0]

    def load(self, directory, precision=None, config=None, requests=1, key=None, device=None):
        """Compile et charge un reseau IR sur le peripherique (dossier contenant net.xml et net.bin).

        precision : format des entrees et sorties echangees avec le moteur ; par defaut FP16
        sur la cle (elle calcule en FP16) et FP32 ailleurs.
        """
        key = key or os.path.basename(os.path.normpath(os.path.abspath(directory)))
        try:
            payload, _ = self.call("load", tensors=read_ir(directory), device=device or self.device,
                                   precision=precision, config=config or {}, requests=requests, key=key)
        except EngineError as error:
            if "yriad" in str(error):  # le moteur n'a pas pu demarrer la cle
                raise EngineError("%s\nDebrancher et rebrancher la cle, puis relancer." % error)
            raise
        self.loaded.add(key)
        model = Model(self, payload)
        model.attach(directory)
        return model
