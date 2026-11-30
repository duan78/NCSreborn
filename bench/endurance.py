# -*- coding: utf-8 -*-
"""En continu : des inferences a la suite pendant plusieurs minutes, un compte rendu par tranche, les sorties
comparees a celles du debut.

    python bench/endurance.py [--minutes 30] [--tranche 2] [--device MYRIAD]

Deux reseaux tournent en alternance dans la meme session du moteur : YuNet (visages, 320x320) sur une entree
fixe, et le pas de decodage de TinyStories-15M sur une suite de jetons fixe. Les sorties doivent rester
identiques du premier au dernier appel (meme entree, meme sortie : la cle ne derive pas) ; le debit de chaque
tranche dit si elle ralentit. A la fin, la session se ferme : la cle doit revenir a son bootloader.
"""
import argparse
import os
import pathlib
import shutil
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from ncs1 import Engine, apps, llm  # noqa: E402
from ncs1.onnx_to_ir import convert  # noqa: E402

CYCLE = 64  # un cycle : un contexte de pas de decodage, et 20 passages de YuNet


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--minutes", type=float, default=30)
    parser.add_argument("--tranche", type=float, default=2, help="minutes d'un compte rendu")
    parser.add_argument("--device", default="MYRIAD", choices=("MYRIAD", "CPU"))
    args = parser.parse_args(argv)
    folder = tempfile.mkdtemp(prefix="ncs1-endurance-")
    print("Endurance : %.0f min sur %s, un compte rendu toutes les %.0f min ; moteur %s" % (
        args.minutes, args.device, args.tranche, time.strftime("%Y-%m-%d %H:%M:%S")), flush=True)
    try:
        with Engine(device=args.device) as engine:
            print("Moteur %s" % engine.build, flush=True)
            visages = engine.load(convert(apps.faces_model(), os.path.join(folder, "yunet"), input_shapes=(1, 3, 320, 320)).directory)
            entree = dict((nom, np.random.default_rng(0).uniform(0, 255, forme).astype(np.float32)) for nom, forme in visages.inputs.items())
            dossier, vocabulaire = llm.prepare("tinystories15m", 64)
            modele = llm.LLM(engine, dossier, tokenizer=vocabulaire)
            modele.load(1)
            premiere_vue, premiers_pas = visages.infer(entree)[0], []
            for position in range(modele.context):
                premiers_pas.append(modele.step([5], position)[0])

            def cycle():
                """Un cycle : (ecart maximal aux sorties du debut, temps passe dans YuNet, temps passe dans le pas)."""
                ecart, vue, pas = 0.0, 0.0, 0.0
                for _ in range(20):
                    started = time.perf_counter()
                    sorties, _ = visages.infer(entree)
                    vue += time.perf_counter() - started
                    for nom, valeur in sorties.items():
                        ecart = max(ecart, float(np.abs(np.asarray(valeur, np.float64) - np.asarray(premiere_vue[nom], np.float64)).max()))
                for position in range(modele.context):
                    started = time.perf_counter()
                    logits, _ = modele.step([5], position)
                    pas += time.perf_counter() - started
                    ecart = max(ecart, float(np.abs(logits - premiers_pas[position]).max()))
                return ecart, vue, pas

            debut, total_cycles, debut_tranche, cycles, pire, pire_total = time.perf_counter(), 0, time.perf_counter(), 0, 0.0, 0.0
            tranches, temps_vue, temps_pas = [], 0.0, 0.0
            while time.perf_counter() - debut < args.minutes * 60:
                ecart, vue, pas = cycle()
                pire, pire_total = max(pire, ecart), max(pire_total, ecart)
                temps_vue, temps_pas = temps_vue + vue, temps_pas + pas
                cycles, total_cycles = cycles + 1, total_cycles + 1
                if time.perf_counter() - debut_tranche >= args.tranche * 60:
                    ms_vue, ms_pas = 1000 * temps_vue / (20 * cycles), 1000 * temps_pas / (modele.context * cycles)
                    tranches.append((ms_vue, ms_pas))
                    print("%5.1f min : %d cycle(s), %d inferences YuNet a %.0f ms (%.1f img/s), %d pas de decodage a %.0f ms "
                          "(%.1f /s) ; ecart aux sorties du debut : %s" % (
                              (time.perf_counter() - debut) / 60, cycles, 20 * cycles, ms_vue, 1000 / ms_vue,
                              modele.context * cycles, ms_pas, 1000 / ms_pas, "aucun" if pire == 0 else "%.2e" % pire), flush=True)
                    debut_tranche, cycles, pire, temps_vue, temps_pas = time.perf_counter(), 0, 0.0, 0.0, 0.0
            vues, pas_tranches = [t[0] for t in tranches], [t[1] for t in tranches]
            print("Fin : %d cycles en %.1f min. Ecart aux sorties du debut : %s. YuNet de %.0f a %.0f ms par inference selon la "
                  "tranche, le pas de decodage de %.0f a %.0f ms." % (
                      total_cycles, (time.perf_counter() - debut) / 60, "aucun" if pire_total == 0 else "%.2e" % pire_total,
                      min(vues), max(vues), min(pas_tranches), max(pas_tranches)), flush=True)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    main()
