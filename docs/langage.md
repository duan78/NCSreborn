# Un modèle de langage sur la clé

La clé fait écrire de très petits modèles de langage : un point de contrôle au format llama2.c, TinyStories-15M de
karpathy ou un modèle de 15 M de paramètres entraîné sur un corpus à soi. En Python, sans rien d'autre que `numpy`,
Docker Desktop et le paquet `onnx` pour la traduction.

```
py -3.12 -m ncs1 llm "Once upon a time, there was a dragon"        TinyStories-15M, rapporté une fois (61 Mo)
py -3.12 -m ncs1 llm mon-modele.bin "Le début du texte" --tokenizer tokenizer.bin
py -3.12 -m ncs1 llm                                                une session : un début par ligne
```

```python
from ncs1 import Engine
from ncs1.llm import LLM, export

export("mon-modele.bin", "mon-modele-pas", context=64)      # une fois : le réseau du pas, traduit pour la clé
with Engine() as engine:                                    # la clé branchée, Docker lancé
    lm = LLM(engine, "mon-modele-pas", tokenizer="tokenizer.bin")
    print(lm.generate("Le début du texte", 80, temperature=0.8, seed=3))
    print(lm.last)                                          # jetons, secondes, jetons/s, ms par pas côté moteur
```

## Ce que la clé fait, en chiffres

Mesuré le 28 novembre 2026 sur cette clé et ce PC (Windows 11, Ryzen AI), TinyStories-15M (6 couches, 288 dimensions).

| Contexte du réseau | Pas de décodage, côté moteur | Bout en bout |
|---|---|---|
| 32 jetons | 48 ms | 16,0 jetons/s |
| 64 jetons (défaut) | 52 ms | 15,0 jetons/s |
| 128 jetons | 63 ms | 12,6 jetons/s |
| 256 jetons | 83 ms | 8,6 jetons/s |

Le réseau se charge en 2 à 2,5 s. `--device CPU` fait tourner le même réseau sur le processeur du moteur, sans la clé :
9,5 ms par pas, mais 40 ms bout en bout, le temps de transport des entrées.

- **Qualité** : le réseau du pas est conforme à onnxruntime à 0,16 % au plus sur ses 13 sorties (la clé calcule en
  FP16) ; sur le prompt d'essai, 50 jetons gloutons sur 50 sont identiques à ceux du modèle en flottant. Sur un
  autre prompt, le texte glouton peut s'écarter au premier jeton que la demi-précision fait hésiter.
- **Trois cas d'auto-test** couvrent ce que l'attention demande : produit de deux tenseurs calculés par lots,
  produit après transposition d'un tenseur calculé, softmax sur le dernier axe d'un rang 3 (`ncs1 selftest`).

## Comment : un pas, sa mémoire sur l'ordinateur

Un transformeur génère un jeton à la fois. La façon naïve, sur une clé qui ne garde rien entre deux appels, est de
repasser tout le préfixe à chaque jeton :

| Préfixe recalculé | Une passe | Chargement |
|---|---|---|
| 16 jetons | 248 ms | 2,5 s |
| 64 jetons | 927 ms | 4,9 s |
| 256 jetons | 3,6 s | 20,8 s |

Environ 14 ms par jeton de contexte : un peu plus d'un jeton par seconde, et de moins en moins vite à mesure que le
texte s'allonge.

Le réseau du pas fait autre chose. Il reçoit **un** jeton, et la mémoire de la conversation : pour chacune des six
couches, les clés et les valeurs de toutes les positions passées, `[têtes, contexte, dimension]`. Il rend l'état
caché du jeton courant, et ses clés et valeurs à chaque couche, que l'ordinateur ajoute à la mémoire. Le coût ne
dépend plus de la longueur du texte.

```
entrees  x [1,1,288]  cos, sin [1,1,48]  masque [1,1,T+1]  K0..K5, V0..V5 [6,T,48]
            |
        +---+--------------------------------------------------------------+
        | couche : norme, questions cles valeurs, rotation, concaténation |
        |         avec la mémoire, attention, norme, reseau d'avance      |
        +---+--------------------------------------------------------------+
sorties  h [1,1,288]  k0..k5, v0..v5 [6,1,48]
```

Ce qui reste sur l'ordinateur : l'encodage des jetons, le classifieur (les deux tables de 32 000 lignes : 0,5 ms par
jeton), et la mémoire. À chaque jeton, la mémoire traverse donc l'USB : 0,44 Mo en demi-précision pour 64 jetons de
contexte. Les entrées partent en FP16, le format de la clé : deux fois moins d'octets qu'en simple précision, une
vingtaine de millisecondes de moins par pas (12,9 contre 15,0 jetons/s), et exactement le même résultat.

Le réseau est écrit directement en ONNX, avec les opérations les plus simples : produit matriciel, multiplication,
addition, division, racine, moyenne, sigmoid, softmax, concaténation, transposition, remise en forme. Ni coupe, ni
gather : la rotation des positions se fait par un produit avec une matrice de permutation constante, et deux
multiplications par les tables de cosinus et sinus.

## Ce que le greffon Myriad sait, mesuré

Avant d'écrire une ligne de convertisseur, six réseaux d'une couche, écrits à la main dans le format IR, chargés par
le client habituel sur la clé :

| Essai | Résultat |
|---|---|
| produit de deux tenseurs calculés, par lots `[2,4,8]` par `[2,8,4]` | exact, écart 0,06 % |
| questions par clés : transposition d'un tenseur calculé, puis produit | exact, 0,11 % |
| poids par valeurs `[6,16,16]` par `[6,16,48]` | exact, 0,07 % |
| softmax sur le dernier axe d'un rang 3 | exact, 0,05 % |
| produit par lots **avec diffusion** d'une dimension de lot `[6,16,1,48]` par `[16,48,48]` | refusé : « Input Y has unexpected layout CHW » |
| témoin : poids constants | exact, 0,04 % |

Donc le greffon sait faire l'attention ; il refuse qu'un des deux membres d'un produit diffuse sa dimension de lot.
Le convertisseur exige donc deux rangs 3 de même lot. Deux autres règles apprises en route :

- **La première dimension d'une entrée est un lot, et le greffon la force à 1.** Une entrée `[16, 288]` était
  chargée comme `[1, 288]`, et la remise en forme qui suivait devenait impossible. Le jeton entre donc en `[1, 1, 288]`.
- **L'importateur ONNX du moteur plante** (erreur de segmentation) sur un fichier écrit par un `onnx` actuel : d'où
  le convertisseur du paquet, qui reste la seule porte d'entrée.

## S'en servir avec son propre modèle

Un point de contrôle au format legacy de llama2.c (celui de `export_meta_llama_bin.py`), avec le vocabulaire de
Llama-2 (`tokenizer.bin`). Pour entraîner un tel modèle sur un corpus à soi, sans GPU, l'outillage de
[CoralTPU-Reborn](https://github.com/duan78/CoralTPU-Reborn) (dossier `train`) produit exactement ce format : un
même modèle écrit alors sur les deux clés.

- `context` (64 par défaut) fixe la taille de la mémoire, donc du texte le plus long possible : prompt et suite
  compris. Plus grand ralentit un peu chaque jeton (voir le tableau).
- Les têtes de mémoire groupées (`n_kv_heads` différent de `n_heads`, comme TinyStories-260K) ne sont pas prises en
  charge par le réseau du pas : `export` le dit.
- Le point de contrôle reste sur l'ordinateur ; seules les couches partent sur la clé. Un modèle entraîné sur un
  corpus privé ne quitte pas la machine.
