# Un guide de decodage pour ncs1.llm (docs/langage.md, « le guide de decodage ») : ce que chaque jeton candidat a
# contre lui, etant donne le texte ecrit jusqu'ici. Celui-ci interdit ce qu'un petit modele fait quand il derive :
# un mot apres lui-meme (« le le »), et une phrase qui repete celle d'avant.
#   python -m ncs1 llm --temperature 0.8 --guide examples/guide_basic.py "Once upon a time"
#   python -m ncs1 web --guide examples/guide_basic.py
# Un guide a vous peut tenir un vocabulaire (un mot qui se forme doit commencer comme un mot qui existe), des
# tournures interdites, des faits a ne pas contredire : tout ce qu'une fonction du texte peut voir.
# Le meme fichier sert sur la cle Coral (CoralTPU-Reborn) et sur celle-ci.
import re

import numpy as np

LETTRES = re.compile(r"[A-Za-z]+")
FIN = re.compile(r"(?<=[.!?])\s+")


def guide(lm):
    """La fonction que LLM.generate et LLM.generate_batch acceptent comme `guide` : (identifiants des jetons
    candidats, texte ecrit) -> une penalite par candidat (-inf : jamais)."""
    morceaux = [v.decode("utf-8", errors="replace").replace("▁", " ") for v in lm.tok.vocab]  # le vocabulaire en texte
    propre = lambda s: s.strip().lower().strip(".!?")                                     # une phrase, sans sa fin

    def penalites(candidats, texte):
        p = np.zeros(len(candidats))
        mots = LETTRES.findall(texte[-200:])
        precedent = mots[-1].lower() if mots else ""                                      # le dernier mot ecrit
        phrases = [propre(s) for s in FIN.split(texte[-2000:]) if s.strip()]
        for i, t in enumerate(candidats):
            morceau = morceaux[t]
            if precedent and morceau[:1] in (" ", "\n") and morceau.strip().lower() == precedent:
                p[i] = -np.inf                                                           # le meme mot encore
            if phrases and morceau.strip() in (".", "!", "?") and len(phrases[-1].split()) >= 3 and phrases[-1] in phrases[:-1]:
                p[i] = -np.inf                                                           # une phrase deja ecrite
        return p
    return penalites


if __name__ == "__main__":
    # un coup d'oeil sans la cle : les penalites apres un texte donne
    import types
    vocabulaire = [b"\xe2\x96\x81the", b"\xe2\x96\x81cat", b".", b"\xe2\x96\x81a"]
    g = guide(types.SimpleNamespace(tok=types.SimpleNamespace(vocab=vocabulaire)))
    for texte in ("The cat saw the", "The cat sat. The cat sat", "The cat sat on a"):
        print("apres %r :" % texte, {vocabulaire[t].decode().replace("▁", " "): float(x) for t, x in zip(range(4), g(range(4), texte))})
