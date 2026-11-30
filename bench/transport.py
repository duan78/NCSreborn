# -*- coding: utf-8 -*-
"""D'ou vient le temps d'une inference : le prix fixe d'un reseau presque vide, le trajet de Windows au moteur, et
la revue d'un pas de decodage. Ce qui decide ou une optimisation paye.

    python bench/transport.py [--device MYRIAD|CPU]

Sur la cle, le moteur (dans son conteneur) parle a la cle par une passerelle libusb et un relais sur Windows : une
inférence est une vingtaine d'allers-retours entre les deux, a environ une milliseconde chacun (le trajet Docker).
Le reste : les octets (150 Mo/s par l'USB), le calcul de la cle, et le trajet des entrees de Windows au moteur.
"""
import argparse
import itertools
import os
import pathlib
import shutil
import statistics
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from ncs1 import Engine, llm  # noqa: E402
from ncs1.onnx_to_ir import convert  # noqa: E402


def empty():
    """Un reseau d'une seule couche : ce qu'une inference coute avant tout calcul (une addition a une constante
    non nulle : avec zero, le greffon l'elimine et refuse le reseau vide)."""
    nodes = [helper.make_node("Add", ["x", "c"], ["z"], name="z")]
    graph = helper.make_graph(nodes, "vide", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 288])],
                              [helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, 288])],
                              initializer=[numpy_helper.from_array(np.full((1, 288), 0.001, np.float32), "c")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="p")
    model.ir_version = 8
    return model


def voyage(engine, ko, count=30):
    """Aller-retour jusqu'au moteur avec `ko` kio a transporter, sans aucune inference : mediane en ms."""
    times = []
    for _ in range(count):
        started = time.perf_counter()
        engine.call("ping", tensors=dict(charge=np.zeros(ko * 1024, np.uint8)) if ko else None)
        times.append((time.perf_counter() - started) * 1000)
    return statistics.median(times)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="MYRIAD", choices=("MYRIAD", "CPU", "MOCK"))
    args = parser.parse_args(argv)
    folder = tempfile.mkdtemp(prefix="ncs1-transport-")
    try:
        with Engine(device=args.device) as engine:
            vide = engine.load(convert(empty(), folder).directory)
            vide.infer({"x": np.ones((1, 288), np.float32)})
            base = voyage(engine, 0)
            print("Moteur %s (%s)" % (engine.build, args.device))
            print("Aller-retour Windows -> moteur, sans calcul : %.2f ms a vide ; %s" % (
                base, "  ".join("%d ko : +%.1f ms" % (ko, voyage(engine, ko) - base) for ko in (7, 221, 442, 1769, 7078))))
            result = vide.bench(runs=100, warmup=10)
            lat = result["latency_ms"]
            print("Reseau d'une seule couche, cote moteur : min %.1f, mediane %.1f, moyenne %.1f, max %.1f ms. Ce qu'il coute est le "
                  "prix fixe d'une inference : le protocole XLink (une vingtaine d'allers-retours par le relais) et ses octets."
                  % (lat["min"], lat["p50"], lat["mean"], lat["max"]))
            dossier, vocabulaire = llm.prepare("tinystories15m", 64)
            modele = llm.LLM(engine, dossier, tokenizer=vocabulaire)
            modele.generate("Once upon a time", 8)
            moteurs, trajets, choix = [], [], []
            for position in range(2, modele.context - 2):  # chaque position du contexte, hors extrêmes
                started = time.perf_counter()
                logits, ms = modele.step([5], position)
                mid = time.perf_counter()
                int(np.argmax(logits[0]))
                end = time.perf_counter()
                moteurs.append(ms)
                trajets.append((mid - started) * 1000 - ms)
                choix.append((end - mid) * 1000)
            med = statistics.median
            total = med(moteurs) + med(trajets) + med(choix)
            print("Un pas de decodage de TinyStories-15M (contexte 64), en mediane sur 60 pas : %.1f ms, dont" % total)
            print("  moteur (protocole, octets vers la cle, calcul de la cle, resultats) : %.1f ms" % med(moteurs))
            print("  trajet de Windows au moteur et retour, preparation comprise       : %.1f ms" % med(trajets))
            print("  choix du jeton sur l'ordinateur                                   : %.2f ms" % med(choix))
            print("  (min du moteur %.1f ms, max %.1f ms)" % (min(moteurs), max(moteurs)))
    finally:
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    main()
