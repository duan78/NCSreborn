# -*- coding: utf-8 -*-
"""Le modele de langage sur la cle, verifie contre le modele en flottant et mesure.

    python bench/llm_check.py [--device MYRIAD|CPU|MOCK] [--models tinystories15m,tinystories260k,tinystories42m]
                              [--contexte 64] [--jetons 60] [--rapide]

La reference en flottant execute le meme reseau du pas (pas.onnx) avec onnxruntime, memoire comprise, sans la
demi-precision de la cle. Trois verifications par modele : le texte glouton (jetons identiques aux reels,
premiere divergence), la perplexite de quatre textes (en nats par jeton : l'ecart a la reference dit ce que
la demi-precision coute), et l'exactitude des logits sur une trajectoire reelle. Puis les debits : par taille
de contexte (TinyStories-15M), et par nombre de textes ecrits d'un meme pas.
"""
import argparse
import json
import math
import pathlib
import sys
import threading
import time

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from ncs1 import Engine, llm  # noqa: E402

AMORCES = ["Once upon a time", "Once upon a time, there was a dragon", "One day, a little boy named Tom",
           "Lily was very happy.", "There was a dog named Max.", "Tom and Lily went to the park."]
TEXTES = [  # quatre histoires courts, pour la perplexite
    "Once upon a time, there was a little girl named Lily. She loved to play outside in the park. One day, she saw a "
    "big, red ball in the sky. It was the sun! Lily was very happy.",
    "Once upon a time, there was a dragon. The dragon was big and green. He lived in a cave on a mountain. One day, "
    "the dragon was very hungry. He wanted to eat something yummy.",
    "There was a dog named Max. Max liked to run in the garden. One day, Max saw a cat. The cat was black and white. "
    "Max wanted to play with the cat, but the cat ran away.",
    "Tom had a red ball. He liked to throw it high in the sky. One day the ball got stuck in a tree. Tom was sad.",
]


class Flottant(llm.LLM):
    """La reference : le reseau du pas en flottant (onnxruntime), la memoire en flottant, sur l'ordinateur."""

    def __init__(self, folder, tokenizer):
        self._read(folder, tokenizer)
        self._engine = None  # pas de moteur : step() ci-dessous calcule ici meme
        import onnxruntime
        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3
        self.session = onnxruntime.InferenceSession(str(pathlib.Path(folder) / "pas.onnx"), sess_options=options,
                                                    providers=["CPUExecutionProvider"])
        self.lock, self.last = threading.Lock(), {}
        self.cache = dict((name, np.zeros((self.heads, self.context, self.hd), np.float32)) for name in self.memoire)
        angles = np.arange(self.context)[:, None] * (1.0 / 10000.0 ** (np.arange(0, self.hd, 2) / self.hd))
        self.cos = np.cos(angles).repeat(2, 1)[None].astype(np.float32)
        self.sin = np.sin(angles).repeat(2, 1)[None].astype(np.float32)
        self.mask = np.full((1, 1, self.context + 1), -1e4, np.float32)

    def step(self, tokens, position):
        self.mask[0, 0, :position] = 0.0
        self.mask[0, 0, position:self.context] = -1e4
        self.mask[0, 0, self.context] = 0.0
        entrees = dict(x=self.embedding[tokens][None], cos=self.cos[:, position:position + 1],
                       sin=self.sin[:, position:position + 1], masque=self.mask)
        entrees.update(self.cache)
        h, *lignes = self.session.run(None, entrees)
        for name, ligne in zip(self.memoire, lignes):
            self.cache[name][:, position] = ligne[:, 0]
        h = h[0]
        return (h / np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + 1e-5) * self.norm) @ self.classifier.T, 0.0


def log_soft_proba(logits):
    valeurs = logits.astype(np.float64)
    return valeurs - valeurs.max() - math.log(np.exp(valeurs - valeurs.max()).sum())


def perplexite(modele, textes):
    """Nats par jeton des textes sous le modele (le texte donne, jeton par jeton : ce que le modele prevoyait pour chacun)."""
    total, nombre = 0.0, 0
    for texte in textes:
        ids = modele.tok.encode(texte)[:modele.context + 1]
        for position in range(len(ids) - 1):
            logits, _ = modele.step([ids[position]], position)
            total -= log_soft_proba(logits[0])[ids[position + 1]]
            nombre += 1
    return total / nombre


def ecart_logits(modele, reference, texte):
    """Sur une trajectoire reelle (le texte donne), l'ecart relatif maximal des logits de la cle a la reference."""
    ids, pire = modele.tok.encode(texte)[:modele.context + 1], 0.0
    for position in range(len(ids) - 1):
        a, _ = modele.step([ids[position]], position)
        b, _ = reference.step([ids[position]], position)
        pire = max(pire, float(np.abs(a - b).max() / (float(np.abs(b).max()) + 1e-9)))
    return pire


def glouton(modele, debut, jetons):
    modele.generate(debut, jetons)
    return modele.last["ids"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="MYRIAD", choices=("MYRIAD", "CPU", "MOCK"))
    parser.add_argument("--models", default="tinystories15m,tinystories260k,tinystories42m")
    parser.add_argument("--contexte", type=int, default=64)
    parser.add_argument("--jetons", type=int, default=60)
    parser.add_argument("--rapide", action="store_true", help="sans le 42M ni la perplexite")
    args = parser.parse_args(argv)
    noms = [nom for nom in args.models.split(",") if nom and not (args.rapide and nom.endswith("42m"))]
    print("Modele de langage sur %s ; reference : le meme reseau du pas en flottant (onnxruntime)" % args.device)
    with Engine(device=args.device) as engine:
        for nom in noms:
            dossier, vocabulaire = llm.prepare(nom, args.contexte)
            modele, reference = llm.LLM(engine, dossier, tokenizer=vocabulaire), Flottant(dossier, vocabulaire)
            charge = modele.load(1).load_ms
            print("\n== %s : %d couches, %d dimensions, contexte de %d jetons%s" % (
                modele.name, modele.cfg["n_layers"], modele.cfg["dim"], modele.context,
                ", %d tetes de memoire pour %d de question" % (modele.cfg["n_kv_heads"], modele.cfg["n_heads"])
                if modele.cfg["n_kv_heads"] != modele.cfg["n_heads"] else ""))
            pareils, premiers = 0, []
            for debut in AMORCES:
                a, b = glouton(modele, debut, args.jetons), glouton(reference, debut, args.jetons)
                divergence = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
                pareils += len(a) if divergence is None else divergence
                premiers.append("identiques" if divergence is None else "divergence au jeton %d" % (divergence + 1))
            total = sum(len(glouton(reference, debut, args.jetons)) for debut in AMORCES)
            print("Glouton, %d amorces de %d jetons : %d jetons sur %d identiques a la reference (%d %%) ; %s" % (
                len(AMORCES), args.jetons, pareils, total, 100 * pareils // total, "; ".join(premiers)))
            if not args.rapide:
                cle, flottant = perplexite(modele, TEXTES), perplexite(reference, TEXTES)
                print("Perplexite de %d textes : %.3f nats par jeton sur la cle, %.3f en flottant : ecart de %+0.3f" % (
                    len(TEXTES), cle, flottant, cle - flottant))
            print("Logits sur une trajectoire reelle : ecart relatif maximal de %.2f %% a la reference" % (
                100 * ecart_logits(modele, reference, TEXTES[0])))
            modele.generate(AMORCES[0], args.jetons)
            print("Debit, un texte : %.1f jetons/s (%.0f ms par pas cote moteur, charge en %.1f s)" % (
                modele.last["tok_s"], modele.last["ms"], charge / 1000))
            if nom == "tinystories15m" and not args.rapide:
                print("Par taille de contexte (un texte de %d jetons au plus) :" % args.jetons)
                for taille in (32, 64, 128, 256):
                    dossier_t, _ = llm.prepare(nom, taille)  # un objet par taille : deux objets sur un meme dossier se disputent son reseau
                    autre = llm.LLM(engine, dossier_t, tokenizer=vocabulaire)
                    autre.load(1)
                    autre.generate(AMORCES[0], min(args.jetons, taille - 6))
                    print("  contexte %3d : %.0f ms par pas cote moteur, %.1f jetons/s bout a bout" % (
                        taille, autre.last["ms"], autre.last["tok_s"]))
                    autre.close()
                modele = llm.LLM(engine, dossier, tokenizer=vocabulaire)  # un objet neuf : le reseau du precedent est parti
                print("Par nombre de textes d'un meme pas (contexte %d, %d jetons chacun) :" % (args.contexte, args.jetons))
                for n in (1, 2, 4, 8, 16):
                    modele.generate_batch([AMORCES[0]] * n, args.jetons, 0.8, 3, 40)
                    dernier = modele.last
                    print("  %2d texte(s) : %3.0f ms par pas, %5.1f jetons/s cumules" % (n, dernier["ms"], dernier["tok_s"]))
            modele.close()


if __name__ == "__main__":
    main()
