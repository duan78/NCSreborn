# NCSreborn — la clé Intel Neural Compute Stick 1 sous Windows, en 2026

[English](README.md) | **Français**

[![CI](https://github.com/duan78/NCSreborn/actions/workflows/ci.yml/badge.svg)](https://github.com/duan78/NCSreborn/actions/workflows/ci.yml)
[![Windows 11](https://img.shields.io/badge/Windows-11%20test%C3%A9e-0078D6?logo=windows&logoColor=white)](#d%C3%A9marrage-rapide)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-377AB6?logo=python&logoColor=white)](#d%C3%A9marrage-rapide)
[![moteur OpenVINO 2020.3.2 officiel](https://img.shields.io/badge/moteur-OpenVINO%202020.3.2%20(officiel)-00C7FD?logo=intel&logoColor=white)](#pourquoi)
[![Licence : MIT](https://img.shields.io/badge/Licence-MIT-yellow.svg)](LICENSE)

**Donner une seconde vie à une clé Intel Movidius Neural Compute Stick (2017, puce Myriad 2).** Y lancer des modèles ONNX actuels — classification, visages, détection d'objets —, un modèle de langage de 15 millions de paramètres à 19–22 jetons/s, le servir par une API au format OpenAI et par une page web, tout essayer sans la clé (un simulateur), et vérifier chaque chiffre par des scripts — depuis Python 3.12 sous Windows, **sans pilote à installer et sans droits administrateur**, avec Docker Desktop pour faire tourner le moteur.

![La page web : trois histoires du dragon écrites d'un même pas sur la clé, 21 jetons/s cumulés](docs/images/demo.png)

*Sortie réelle, rien retouché (30 novembre 2026) : `ncs1 web` sur la clé, trois variantes d'un même début, écrites ensemble ; la page dit ce que fait la clé.*

## Pourquoi

La clé « Intel Movidius Neural Compute Stick » (2017, puce **Myriad 2**) n'est plus supportée par Intel : son dernier moteur, OpenVINO 2020.3, n'est plus distribué et n'existait en pratique que pour Linux ; le NCSDK a disparu, et tout `openvino` de PyPI a oublié le Myriad 2. Ce qui subsiste officiellement : l'image Docker `openvino/ubuntu18_runtime:2020.3.2` (le moteur, son greffon Myriad, le firmware) — et la clé elle-même, qui s'annonce comme périphérique WinUSB, donc que Windows pilote sans rien installer.

Ce dépôt rattache les trois : la clé à Windows, Windows au moteur, et le moteur aux modèles d'aujourd'hui.

- **la vision** : tout modèle ONNX (opset 10 ou plus) à formes fixes, convolutions, produits, attention — avec ce que la clé refuse (suppression de doublons, recherche de maxima…) exécuté sur l'ordinateur, sans rien écrire ;
- **le langage** : tout point de contrôle llama2.c — TinyStories de 260 K à 42 M de paramètres, ou un modèle entraîné sur un corpus à soi — écrit sur la clé, seul ou par lots, sous un guide de décodage ;
- **le service** : une API au format OpenAI et une page web, qui suivent la clé (débranchée, elles le disent ; rebranchée, elles repartent toutes seules) ;
- **sans la clé** : `NCS1_MOCK=1` remplace la clé par un simulateur (onnxruntime) : de quoi essayer, et vérifier à chaque poussée ;
- **des mesures** : chaque nombre de ce document vient d'un script de `bench/`, et les journaux bruts sont dans `results/`.

## Démarrage rapide

**Il faut** la clé sur un port USB, Windows 10 ou 11 (11 est celui qui a été testé), Python 3.10 ou plus (`py -3.12` a servi), `git`, et Docker Desktop lancé : le moteur tourne dans un conteneur Linux, il ne peut pas tourner sur Windows. Rien d'autre : ni pilote, ni kit de développement, ni compte Intel.

```
git clone https://github.com/duan78/NCSreborn.git
cd NCSreborn
setup.cmd                          crée .venv, installe le paquet, construit l'image (0,5 Go à télécharger), lance l'autotest
env.cmd                            ouvre une console dans cet environnement
python -m ncs1 status              la clé doit apparaître « en état bootloader »
python -m ncs1 llm "Once upon a time, there was a dragon"     TinyStories-15M écrit une histoire, sur la clé
python -m ncs1 faces photo.jpg     des visages, sur la clé
python -m ncs1 serve               l'API au format OpenAI, sur http://127.0.0.1:8472/v1
python -m ncs1 web                 la page, sur http://127.0.0.1:8473
```

`setup.cmd` saute chaque étape dont le résultat existe déjà : il peut être relancé. Sans installer (depuis la racine du dépôt) : `py -3.12 -m pip install -e ".[convert,demo]"`, puis `py -3.12 -m ncs1 build` une fois, et les commandes précédentes avec `py -3.12 -m ncs1 …`.

**Sans la clé ni Docker**, tout marche pareil sur le simulateur : `set NCS1_MOCK=1` (ou `--device MOCK` à une commande). C'est aussi le seul mode qui tourne sous un autre système que Windows : le paquet s'importe partout, les modules de la clé ne se chargent que lorsqu'on la pilote.

## Ce qui a été vérifié sur la clé

Tout ce qui suit a été exécuté sur la clé, par ce dépôt. Sauf mention, le **30 novembre 2026** ; les journaux bruts sont dans [`results/2026-11-30/`](results/2026-11-30/).

| Vérification | Résultat |
|---|---|
| `ncs1 selftest` : 67 petits modèles, onnxruntime contre la clé, et le réseau d'un pas de décodage contre une référence numpy | 66 exacts (écart au plus 0,12 % du maximum), 4 refus attendus : **70 cas, 0 échec**, sur la clé, sur le processeur du moteur et sur la clé simulée — la clé simulée avec numpy 1.26 comme avec numpy 2.5 |
| `setup.cmd` depuis rien, dans une copie du dépôt (Python 3.12.10, numpy 2.5.5, onnxruntime 1.32, aucun paquet installé) | environnement créé, paquet installé, image construite, autotest : **70 cas, 0 échec** sur la clé ([`results/2026-11-30/setup_depuis_rien.txt`](results/2026-11-30/setup_depuis_rien.txt)) |
| 12 réseaux ImageNet de torchvision, sur un bruit et sur trois photos (`bench/catalog.py`) | même classe n°1 que onnxruntime sur les douze et les trois photos ; cosinus des logits ≥ 0,9999 |
| YuNet (visages) et YOLOv8n (objets), trois photos (`bench/catalog.py`) | mêmes cadres que onnxruntime, à 0,3 pixel près |
| segmentation LR-ASPP MobileNet v3 (320×320) *(28 novembre)* | même étiquette qu'onnxruntime sur 98,8 % des pixels |
| 40 chargements et déchargements dans une même session *(28 novembre)* | aucun effet secondaire |
| deux modèles chargés ensemble *(28 novembre)* | tous deux exacts, y compris après déchargement de l'un |
| `bench/llm_check.py` : trois modèles contre le même réseau en flottant | TinyStories-15M : 330 jetons gloutons sur 340 identiques, perplexité 0,811 nats/jeton contre 0,810 en flottant, 19 à 22 jetons/s ; 260K (têtes groupées) : 328 sur 328, 34 jetons/s ; 42M : 299 sur 340, 13 jetons/s |
| `bench/server_check.py` : l'API au format OpenAI, **avec le client officiel `openai`** | 23 vérifications : routes, flux au fil de l'eau, graines, quatre demandes à la fois, moteur tué en cours de route (503, puis reparti seul en 12 s) |
| `bench/web_check.py` : la page web | 9 vérifications : page, santé, préréglages, une suite au fil de l'eau, trois variantes d'un même pas |
| `bench/endurance.py` : 30 minutes en continu, YuNet et pas de décodage, sorties comparées à celles du début | 6 740 inferences et 21 568 pas, sorties identiques du premier au dernier appel ; le débit baisse d'un tiers à la cinquième minute, au moment où un second entraînement de trente threads démarre sur le même processeur (15 h 37) — pas à cause de la clé |
| démarrage de la clé par le moteur, à chaque session ; la clé revient au bootloader après | oui, à chaque session ; premier réseau chargé en 1,5 à 2,4 s |

Débits mesurés sur la clé (inférence seule, côté moteur ; l'aller-retour depuis Windows ajoute environ 4 ms) :

| Réseau | Latence | Images par seconde |
|---|---|---|
| YuNet, visages (320×320) *(28 novembre)* | 47 ms | 21 |
| MobileNet v3 small (224×224) *(28 novembre)* | 34 ms | 29 |
| ShuffleNet v2 ×0,5 (224×224) *(28 novembre)* | 34 ms | 29 |
| SqueezeNet 1,1 (224×224) *(28 novembre)* | 40 ms | 25 |
| MobileNet v2 (224×224) *(28 novembre)* | 54 ms | 18,5 |
| EfficientNet-B0 (224×224) *(28 novembre)* | 86 ms | 11,6 |
| YOLOv8n, 80 classes (224×224) *(28 novembre)* | 89 ms | 11,2 |
| ResNet-18 (224×224) *(28 novembre)* | 106 ms | 9,4 |
| ResNet-50 (224×224) *(28 novembre)* | 225 ms | 4,4 |
| TinyStories-15M, un pas de décodage (contexte 64) *(30 novembre, machine au repos)* | 38 ms | 26 pas/s |

Les chiffres vision sont ceux du 28 novembre, machine au repos. Le 30 novembre, deux entraînements de trente threads ont tourné sur le même processeur (14 h 35–15 h 27 et 15 h 37–16 h 30) : les mêmes mesures y sont 3 à 45 % plus lentes (`results/2026-11-30/catalogue_vision.txt`). Les chiffres du langage, de l'anatomie et du trajet du temps ont été pris dans l'unique fenêtre calme, 15 h 27–15 h 37.

Non vérifié : les réseaux plus lourds que ResNet-50 en vision, d'autres ports ou concentrateurs USB, une autre machine que celle-ci, le rebranchement réel de la clé pendant qu'un serveur la sert, et le mode `--show` (fenêtre) des commandes `detect` et `faces`.

## Comment ça marche

```
             Windows                           conteneur Docker (Linux)
  ┌────────────────────────────────────┐      ┌─────────────────────────────────────┐
  │  votre programme Python            │      │  moteur OpenVINO 2020.3.2           │
  │    from ncs1 import Engine         │      │    (image officielle Intel)         │
  │      model = engine.load("resnet") │      │    plugin Myriad                    │
  │             │                      │      │           │ libusb                  │
  │             │  tableaux numpy      │      │           ▼                          │
  │             ▼                      │      │  passerelle libusb_relay.so         │
  │  client (Engine, Model) ◄── TCP ───┼──────┼──►           │ TCP (127.0.0.1)      │
  │             │                      │      │             │                       │
  │  relais (WinUSB) ◄─────────────────┼──────┼──────────────┘                       │
  │             │                      │      └─────────────────────────────────────┘
  └─────────────┼──────────────────────┘      l'USB ne quitte jamais Windows : aucun
                ▼                              périphérique n'est passé au conteneur
        la clé  (USB 03e7:2150 → 03e7:f63b)
```

- **Windows seul parle à la clé.** Elle s'annonce elle-même comme périphérique WinUSB, donc son pilote générique se charge tout seul et un programme ordinaire peut la piloter (`ncs1/winusb.py`).
- **Le relais** (`ncs1/relay.py`) exécute pour le moteur, sur la boucle locale, les opérations qu'un pilote USB ferait : lister, ouvrir, lire, écrire, fermer.
- **La passerelle** (`ncs1/docker/libusb_relay.c`) se substitue à `libusb` dans le moteur et transmet ses appels au relais. Une inférence est une vingtaine d'allers-retours entre les deux : les petites écritures y sont déclarées faites dès qu'elles sont parties, ce qui gagne 4 ms par inférence.
- **Le moteur** (`ncs1/docker/ncs_server.py`) compile et exécute les réseaux ; **le client** (`ncs1/client.py`) le pilote depuis Python et échange des tableaux numpy. Le moteur garde les entrées d'un réseau d'une inférence à la suivante : la mémoire d'un modèle de langage ne traverse plus Windows.
- **Le convertisseur** (`ncs1/onnx_to_ir.py`) traduit un modèle ONNX actuel au format compris par cette génération de moteur, et écrit aussi le graphe ONNX de ce que la clé calcule — ce que joue le simulateur (`ncs1/mock.py`).
- **Le modèle de langage** (`ncs1/llm.py`) fait écrire un point de contrôle llama2.c : la clé calcule un pas de décodage à coût constant, l'ordinateur garde l'encodage et le classifieur.
- **Le service** (`ncs1/server.py`, `ncs1/web.py`) : une API au format OpenAI, une page ; les deux suivent la clé.

Les protocoles détaillés (USB, XLink, relais, échange avec le moteur, et où va le temps d'une inférence) sont décrits dans [`docs/protocoles.md`](docs/protocoles.md) ; les comportements du moteur de 2020.3 et leurs parades, et le prix de chaque sorte de couche, dans [`docs/moteur-2020.3.md`](docs/moteur-2020.3.md) ; les modèles utiles (visages, objets), ce qu'ils coûtent sur la clé et comment s'en servir, dans [`docs/modeles.md`](docs/modeles.md) ; le modèle de langage, dans [`docs/langage.md`](docs/langage.md).

## En ligne de commande

| Commande | Effet |
|---|---|
| `ncs1 status` | les clés branchées et leur état |
| `ncs1 devices` | ce que le moteur voit |
| `ncs1 inspect M.onnx` | les opérations du modèle, et celles que la clé refuse |
| `ncs1 convert M.onnx [dossier]` | traduit un modèle ONNX pour la clé |
| `ncs1 check M.onnx` | traduit, puis compare le moteur à onnxruntime sur une entrée aléatoire |
| `ncs1 bench CIBLE` | latence et débit (`--runs`, `--warmup`, `--pipeline`) |
| `ncs1 run CIBLE --input x.npy` | une inférence, sorties en `.npy` |
| `ncs1 classify photo.jpg --model M.onnx` | démo : classe une photo (modèle ImageNet) |
| `ncs1 faces [IMAGE...]` | démo : visages et points (YuNet), sur des images, la caméra ou un flux |
| `ncs1 detect [IMAGE...]` | démo : objets (YOLOv8n, 80 classes), sur des images, la caméra ou un flux |
| `ncs1 llm [MODÈLE] [DÉBUT]` | démo : un modèle de langage (llama2.c) écrit la suite d'un texte |
| `ncs1 serve [--port 8472]` | l'API au format OpenAI, qui suit la clé |
| `ncs1 web [--port 8473]` | la page dans le navigateur, qui suit la clé |
| `ncs1 selftest` | batterie d'opérations, onnxruntime contre le moteur |
| `ncs1 reset` | ramène la clé au bootloader |
| `ncs1 build` | construit l'image Docker du moteur |

`--device CPU` fait tourner n'importe quelle commande sur le processeur du moteur, sans la clé : pratique pour vérifier un modèle. `--device MOCK` (ou `NCS1_MOCK=1`) la fait tourner sur la clé simulée, sans la clé ni Docker. `CIBLE` est un modèle `.onnx` ou un dossier déjà traduit (`net.xml` et `net.bin`). `-v` ajoute le journal du moteur et la trace des entrées et sorties.

La clé n'accepte qu'une requête d'inférence à la fois : `--pipeline` (et `requests` en Python) plus grand que 1 est accepté, sans gain.

Un modèle à axes dynamiques se convertit en fixant la forme de son entrée : `ncs1 convert M.onnx --input-shape 1x3x320x256` (`nom=1x3x320x256`, à répéter, s'il y en a plusieurs).

Sans `--model`, `classify` exporte une fois MobileNet v3 small de torchvision vers `~/.ncs1/models` (demande `torch` et `torchvision`) ; tout modèle ONNX de classification ImageNet à 224×224 convient aussi. Sans `--model`, `faces` télécharge une fois YuNet (232 Ko, licence MIT), et `detect` exporte une fois YOLOv8n (demande le paquet `ultralytics` ; ses poids sont sous licence AGPL-3.0). `detect` et `faces` travaillent sans fenêtre : sur les images données, ou sur un flux (`--source` : numéro de caméra ou fichier vidéo), avec `--save` pour écrire la vidéo annotée et `--show` pour l'afficher. Voir [`docs/modeles.md`](docs/modeles.md).

Exemple complet :

```
ncs1 check resnet18.onnx
ncs1 bench resnet18.onnx --runs 100
ncs1 classify chien.jpg --model mobilenet_v3_small.onnx
ncs1 faces portrait.jpg
ncs1 detect rue.jpg --size 320
```

## En Python

```python
from ncs1 import Engine, convert

convert("resnet18.onnx", "resnet18")             # une fois par modèle
with Engine() as engine:                         # la clé branchée, Docker lancé
    model = engine.load("resnet18")
    outputs, ms = model.infer({"input": image})  # numpy en entrée et en sortie

    request = model.start({"input": image})       # sans attendre le résultat
    outputs, ms = model.wait(request)

    print(model.bench(runs=100))                 # mesure côté moteur
```

Le modèle n'est chargé qu'une fois : chaque inférence ne paie que le calcul et le transfert. Plusieurs modèles peuvent tenir chargés ensemble dans la limite de la mémoire de la clé. `convert(m, input_shapes={"images": (1, 3, 320, 320)})` fixe la forme d'une entrée à axes dynamiques. Quand un modèle ne tient pas entier sur la clé, `infer()` exécute ce qui manque sur l'ordinateur, avec onnxruntime, et rend les sorties du modèle entier : `ms` ne mesure alors que la clé. `Engine(device="MOCK")` donne la clé simulée.

Le modèle de langage, l'API et la page : voir [`docs/langage.md`](docs/langage.md).

```python
from ncs1 import Engine
from ncs1.llm import LLM, export, load_guide

export("stories15M.bin", "stories15m")              # une fois : le réseau du pas, traduit pour la clé
with Engine() as engine:
    lm = LLM(engine, "stories15m", tokenizer="tokenizer.bin")
    print(lm.generate("Once upon a time, there was a dragon"))                  # glouton : toujours la même suite
    print(lm.generate("Once upon a time", 80, temperature=0.8, top_k=40, seed=3))
    print(lm.generate_batch(["Once upon a time"] * 8, 80, 0.8))                 # huit histoires d'un même pas
    print(lm.last)                                 # jetons, secondes, jetons/s, ms par pas côté moteur
```

## Un modèle de langage sur la clé

```
ncs1 llm "Once upon a time, there was a dragon"            TinyStories-15M, rapporté une fois (61 Mo)
ncs1 llm "Once upon a time" --variants 4 --temperature 0.8  quatre suites du même début, écrites d'un même pas
ncs1 llm tinystories260k "Once upon a time"                260 K de paramètres, têtes de mémoire groupées
ncs1 llm mon-modele.bin "Le début du texte" --tokenizer tokenizer.bin --guide mon_guide.py
ncs1 llm                                                 une session : + continue, /t température, /s jetons, /q quitte
ncs1 serve --guide mon_guide.py                          http://127.0.0.1:8472/v1/completions, /v1/chat/completions
ncs1 web --guide mon_guide.py --presets sujets.json       http://127.0.0.1:8473
```

```
> Once upon a time, there was a dragon. The dragon was big and green. He lived in a cave on a mountain. One day, the dragon was very hungry.
He wanted to eat something yummy. So, he went to the forest to find some food.
  [54 jetons en 2.9 s : 18.8 jetons/s, 39 ms par pas cote moteur]
```

**Comment.** La clé calcule un pas de décodage à coût constant. L'encodage des jetons et le classifieur, les deux tables de 32 000 lignes, restent sur l'ordinateur. La mémoire de la conversation reste dans le conteneur du moteur : à chaque jeton, le réseau de la clé reçoit les clés et les valeurs du jeton précédent (7 Ko) et rend celles du jeton courant ; les 442 Ko de la mémoire ne reviennent plus par Windows. Un guide de décodage (un fichier Python à vous : ce que chaque jeton candidat a contre lui) dit son mot avant le tirage ; le même fichier sert sur la clé Coral. Les mesures, la méthode et les limites : [`docs/langage.md`](docs/langage.md).

## Modèles pris en charge

Tout modèle **ONNX** (opset 10 ou plus) à formes fixes — ou dont on fixe la forme — construit avec les opérations suivantes, de loin les plus courantes dans les réseaux de classification, de détection et de pose :

- **Convolution** (y compris par groupes et par profondeur, dilatée), **MaxPool**, **AveragePool**, regroupements globaux ;
- **ReLU**, **LeakyReLU**, **PReLU**, **Clip** (ReLU6), **HardSigmoid**, **HardSwish**, **Sigmoid**, **Tanh**, **ELU**, **Sqrt**, **Exp**, **Log** ;
- **Add**, **Sub**, **Mul**, **Div**, **Sum**, **Mean**, **Gemm**, **MatMul**, **Concat**, **Split**, **Softmax**, **Flatten**, **Reshape**, **Transpose**, **Squeeze**, **Unsqueeze** ;
- **MatMul** de deux tenseurs calculés, par lots : `[B, N, K]` par `[B, K, M]`, les deux de même lot — l'attention d'un transformeur ;
- **BatchNormalization** (fondue dans les poids de la convolution qui la précède) ;
- **Pad** (zéros) et **Slice**/**Gather** à paramètres constants, **ReduceMean/Max/Min/Sum**, **Tile**, **Upsample**, **Resize** : plus proche voisin avec toute règle d'arrondi, linéaire sur toutes les grilles d'ONNX (demi-pixel, PyTorch, `align_corners`, asymétrique).

Tout ce qui ne dépend que de constantes ou de formes — calculs de `Shape`, `Gather`, `Concat`, `Cast`, `Range`… — est évalué une fois à la conversion : les modèles exportés de PyTorch ou TensorFlow ont des dizaines de ces nœuds, qui disparaissent. Une conversion typique prend moins d'une seconde.

**Le post-traitement passe sur l'ordinateur.** Les opérations que la clé refuse — `NonMaxSuppression`, `TopK`, `ArgMax`, `Where`… — et tout ce qui en dépend sont écrites à part (`host.onnx`) et exécutées sur l'ordinateur par onnxruntime, la clé renvoyant les tenseurs intermédiaires. C'est ce qui rend un YOLO utilisable tel quel. La coupure n'est acceptée que si cette part est légère (au plus 2 % des multiplications) : une opération refusée au cœur d'un réseau le fait refuser en entier.

Trois détails du moteur de 2020.3 et de son greffon Myriad sont corrigés à la conversion, sans rien demander : son redimensionnement place ses échantillons sur sa propre grille (et arrondit le plus proche voisin à sa façon), donc la traduction substitue deux produits matriciels exacts partout où la couche du moteur ne convient pas (elle convient pour un agrandissement entier au plus proche voisin) ; son greffon se trompe sur les moyennes dont le bourrage compte dans la division, donc la traduction exclut le bourrage puis corrige le résultat ; et une convolution 1×1 à très peu de canaux de sortie n'écrit qu'une partie de son résultat sur la clé, donc la traduction la remplace par un produit matriciel — cinq fois plus rapide, au passage.

`ncs1 inspect` dit immédiatement ce qu'un modèle contient et ce que la clé refusera.

### Limites, honnêtement

- **La clé calcule en FP16.** Les poids sont convertis en demi-précision : comptez jusqu'à 1 % d'écart sur les sorties d'un réseau profond, sans changement de classe en pratique.
- **Chaque inférence paie un prix fixe, 9 à 10 ms** machine au repos (12 à 25 quand trente threads occupent le processeur) : une vingtaine d'allers-retours entre le moteur et la clé, à 0,75 ms l'aller-retour — le trajet de Docker Desktop. Ce n'est ni du calcul, ni de l'USB ; un réseau petit ou rapide en est surtout fait, et ce chiffre change avec la machine et le mode de réseau de WSL 2.
- **Ce qui coûte ensuite, ce sont les produits** (0,08 ms pour 288×288), surtout *par lots* (six fois plus à petit lot) ; les opérations élémentaires sont données. Les couches « depthwise » coûtent plus qu'une convolution dense deux fois plus grosse : peu de couches, denses, une résolution modérée (voir [`docs/modeles.md`](docs/modeles.md)).
- **Non prises en charge** : ce qui est refusé au cœur d'un réseau — les déconvolutions, les formes qui restent dynamiques ; la normalisation de réponse locale (`LRN`, rare aujourd'hui : AlexNet, GoogLeNet d'origine), que la clé calcule faux ; le `Resize` linéaire anticrénelé en rétrécissement (PyTorch et onnxruntime n'en donnent pas la même valeur, la conversion refuse plutôt que de choisir).
- **Une requête d'inférence à la fois**, et un seul processeur sur la clé : le débit est l'inverse de la latence.
- **Pas de durée par couche** : ce moteur ne la fournit ni sur la clé ni sur son processeur. `ncs1 bench` donne les durées globales, `bench/anatomy.py` le prix de chaque sorte de couche.
- **La mémoire de la clé limite la taille des réseaux.** ResNet-50 (25 millions de paramètres) y tient, et les 27 millions de poids de couches de TinyStories-42M ; rien de plus gros n'a été essayé.
- **Le modèle de langage reste petit et lent.** 19 à 22 jetons par seconde pour 15 millions de paramètres, 13 pour 42 M, sur un modèle qui prolonge un texte sans conversationner ; plusieurs textes à la fois gagnent au mieux deux fois et demie (54 jetons/s cumulés sur seize), parce que le calcul de la clé grandit d'environ 15 ms par texte.
- **Un processeur de PC récent la bat largement.** Sur la machine qui a servi à ces essais, onnxruntime exécute YuNet en 6 à 8 ms, contre 47 ms sur la clé. L'intérêt de la clé est ailleurs : un coprocesseur USB (10 W au plus, d'après son descripteur) qui calcule à part, sans solliciter le processeur, pour de la présence ou de la détection en continu — et le plaisir de faire revivre du matériel.

## Dépannage

- **« Débrancher et rebrancher la clé, puis relancer »** : le moteur n'a pas réussi à mettre la clé en route (état laissé par un programme qui s'est mal terminé). `ncs1 reset` la ramène au bootloader ; si elle ne répond plus du tout (`ncs1 status` le dit), la débrancher et la rebrancher. Un redémarrage du port depuis un terminal administrateur fait l'affaire aussi : `pnputil /restart-device "USB\VID_03E7&PID_2150\03E72150"`.
- **« Failed to allocate graph: NC_ERROR »** : la clé n'a plus de mémoire pour ce réseau, ou un réseau chargé juste avant l'a laissée dans un mauvais état. La session rend la main quand elle se termine et la suivante repart d'une clé neuve ; essayer un modèle plus léger.
- **`status` dit « firmware en cours »** : un programme vient de laisser la clé dans cet état. Rien à faire : une session `Engine` la remet elle-même au bootloader avant de démarrer, et `ncs1 reset` le fait à la main.
- **Le moteur ne démarre pas** : Docker Desktop est-il lancé, l'image construite (`ncs1 build`) ? Sans la clé, `devices` liste seulement `CPU`. Après une mise à jour du dépôt, reconstruire l'image : le client et le serveur du moteur vont de pair.
- **« Accès refusé »** en parlant à la clé : un autre programme (ou une session `Engine`) la tient déjà. Fermer l'autre programme — un seul processus à la fois sur la clé, les scripts de `bench/` compris.
- **Un serveur (`ncs1 serve`, `ncs1 web`) ne répond plus** : la clé a-t-elle été débranchée ? `/health` le dit ; rebranchée, le serveur repart sur elle tout seul.

## Ce que ce dépôt ne contient pas

- **Le moteur d'inférence** : il vient de l'image Docker officielle `openvino/ubuntu18_runtime:2020.3.2`, téléchargée par `ncs1 build`.
- **Des modèles** : les réseaux d'essai (torchvision) ne sont pas distribués avec ce dépôt ; `ncs1 classify` exporte le sien à la demande, `ncs1 faces` télécharge YuNet (licence MIT), `ncs1 detect` exporte YOLOv8n (poids sous licence AGPL-3.0), `ncs1 llm` rapporte TinyStories (MIT) et le vocabulaire de llama2.c.

## Organisation du dépôt

| Fichier | Rôle |
|---|---|
| `README.md`, `README.fr.md`, `setup.cmd`, `env.cmd`, `env.sh` | ce document en deux langues, l'installation, l'environnement de travail |
| `ncs1/winusb.py`, `ncs1/usbproto.py`, `ncs1/relay.py` | accès WinUSB sans dépendance ; protocole du relais ; le relais sur la boucle locale |
| `ncs1/xlink.py`, `ncs1/device.py` | dialogue direct avec le firmware (sonde, redémarrage) ; état de la clé, démarrage du firmware |
| `ncs1/rpc.py`, `ncs1/client.py` | échange de messages et de tenseurs ; `Engine` et `Model` |
| `ncs1/ir.py`, `ncs1/onnx_fold.py`, `ncs1/onnx_to_ir.py` | écriture du format IR v10 ; évaluation des calculs constants ; la traduction ONNX → IR et la coupure vers l'ordinateur |
| `ncs1/mock.py` | la clé simulée : onnxruntime joue le graphe de la clé, entrées et sorties en demi-précision |
| `ncs1/vision.py`, `ncs1/apps.py` | décodages et dessin sur l'ordinateur (suppression de doublons, YuNet, YOLO) ; les démonstrations `detect` et `faces` |
| `ncs1/llm.py` | modèle de langage : point de contrôle llama2.c, réseau d'un pas de décodage écrit en ONNX, lots, guide de décodage |
| `ncs1/server.py`, `ncs1/web.py`, `ncs1/data/web.html` | l'API au format OpenAI et la page, qui suivent la clé |
| `ncs1/selftest.py`, `ncs1/cli.py` | l'autotest (70 cas) ; la ligne de commande |
| `ncs1/docker/` | image du moteur : `Dockerfile`, passerelle `libusb_relay.c`, serveur `ncs_server.py` |
| `ncs1/firmware/usb-ma2450.mvcmd` | le firmware Myriad 2 de la clé (1,8 Mo), binaire d'Intel pris dans l'image officielle |
| `ncs1/data/` | noms des classes ImageNet et COCO ; la page web |
| `examples/` | un guide de décodage (`guide_basic.py` : pas le même mot deux fois, pas la même phrase deux fois) et des préréglages pour la page |
| `bench/` | `anatomy.py` (le prix de chaque sorte de couche), `transport.py` (où va le temps), `llm_check.py`, `catalog.py`, `endurance.py`, `server_check.py`, `web_check.py` |
| `results/` | les journaux bruts des mesures |
| `docs/` | protocoles, moteur 2020.3, modèles, langage ; la capture |
| `.github/` | ce qui n'a pas besoin de la clé, vérifié à chaque poussée ; les formulaires de ticket |

Sources officielles dont tout est tiré : image Docker `openvino/ubuntu18_runtime:2020.3.2` (moteur, plugin, firmware) ; protocoles USB et XLink dans les sources d'OpenVINO 2020.3.2.

## Suite

1. **Les lectures anticipées** dans la passerelle : les 10 lectures d'une inférence ne peuvent pas être supprimées, mais leur requête peut partir avant que le moteur ne les demande (environ 5 ms par inférence).
2. **Le trajet Windows ↔ conteneur** : 1 ms l'aller-retour avec Docker Desktop ; un autre chemin, ou le réseau en miroir de WSL 2, pourrait le réduire — à mesurer, sans rien imposer à la machine.
3. **Pose et main** (MediaPipe), segmentation : les candidats de [`docs/modeles.md`](docs/modeles.md), à essayer et à décoder.
4. **Plus gros en langage** : le 42 M tourne ; les suivants de karpathy (110 M) restent à essayer.
5. **Une autre machine** : tout ce qui est chiffré ici l'a été sur une seule ; un ticket avec vos mesures aide plus qu'une étoile.

## Contribuer

- **Vous l'avez fait tourner ailleurs** — un autre PC, une autre clé, un autre modèle ? Un ticket avec ce que vous avez mesuré aide plus qu'une étoile.
- **Ce qui n'a pas besoin de la clé est vérifié à chaque poussée** : `.github/workflows/ci.yml` lance, sous Linux et sous Windows, l'autotest sur la clé simulée, le modèle de langage contre sa référence, le serveur (avec le client officiel d'OpenAI), la page et YuNet ; sous Linux, où Docker est disponible, l'image se construit et le moteur réel passe l'autotest sur son processeur. Ce workflow a tourné sur GitHub le 30 novembre 2026, sous les deux systèmes : tout y est passé.
- **Ce qui a besoin de la clé** se mesure par les scripts de `bench/`, un processus à la fois ; leurs journaux sont dans `results/`.
- **Le trajet USB** (`ncs1/winusb.py`, la passerelle) est délicat : une modification se teste entre deux chargements, jamais pendant la mise en route de la clé.
- Questions, résultats, idées : les [Discussions](https://github.com/duan78/NCSreborn/discussions) du dépôt.

## Licence

Le code de ce dépôt est sous licence MIT (voir [LICENSE](LICENSE)). Le firmware de la clé, `ncs1/firmware/usb-ma2450.mvcmd`, ne l'est pas : c'est un binaire d'Intel, distribué ici tel qu'il se trouve dans l'image Docker officielle `openvino/ubuntu18_runtime:2020.3.2`, et il garde ses droits propres. Les modèles que les commandes rapportent ou exportent gardent aussi leurs licences (TinyStories et llama2.c : MIT ; YuNet : MIT ; les poids de YOLOv8 : AGPL-3.0).
