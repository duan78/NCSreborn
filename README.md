# NCSreborn — Intel Neural Compute Stick 1 sous Windows, en 2026

**English (summary).** NCSreborn brings the 2017 *Intel Movidius Neural Compute Stick*
(Myriad 2) back to life from Windows, with no driver to install and no administrator
rights. It runs the last engine that supports the stick (OpenVINO 2020.3.2, from Intel's
official Linux Docker image), reaches the USB key through a small relay, converts current
ONNX models for that engine, and checks the result against onnxruntime. Verified on real
hardware on 28 November 2026: a 56-case self-test, 12 torchvision ImageNet models and one
segmentation model give the same results as onnxruntime (29 images/s for MobileNet v3
small, 4.4 for ResNet-50). Requirements: Windows 10 or 11, Docker Desktop, Python 3.10 or
later with numpy. The full documentation below is in French.

```
git clone https://github.com/duan78/NCSreborn.git
cd NCSreborn
py -3.12 -m pip install -e ".[convert]"
py -3.12 -m ncs1 build       # once: builds the engine image (about 1.5 GB to download)
py -3.12 -m ncs1 status      # the key must show "en etat bootloader"
py -3.12 -m ncs1 selftest
```

---

La clé « Intel Movidius Neural Compute Stick » (2017, puce **Myriad 2**) n'est plus
supportée par Intel : son dernier moteur, OpenVINO 2020.3, n'est plus distribué et
existait en pratique que pour Linux. Le paquet `ncs1` de ce dépôt la rend de nouveau
utilisable depuis Windows, **sans pilote à installer et sans droits administrateur**, avec
tout ce qui subsiste officiellement.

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
  │             ▼                      │      └─────────────┼───────────────────────┘
  │  relais (WinUSB) ◄─────────────────┼────────────────────┘
  │             │                      │      l'USB ne quitte jamais Windows : aucun
  └─────────────┼──────────────────────┘      périphérique n'est passé au conteneur
                ▼
        la clé  (USB 03e7:2150 → 03e7:f63b)
```

- **Windows seul parle à la clé.** Elle s'annonce elle-même comme périphérique WinUSB, donc
  son pilote générique se charge tout seul et un programme ordinaire peut la piloter
  (`ncs1/winusb.py`).
- **Le relais** (`ncs1/relay.py`) exécute pour le moteur, sur la boucle locale, les opérations
  qu'un pilote USB ferait : lister, ouvrir, lire, écrire, fermer.
- **La passerelle** (`ncs1/docker/libusb_relay.c`) se substitue à `libusb` dans le moteur et
  transmet ses appels au relais.
- **Le moteur** (`ncs1/docker/ncs_server.py`) compile et exécute les réseaux ; **le client**
  (`ncs1/client.py`) le pilote depuis Python et échange des tableaux numpy.
- **Le convertisseur** (`ncs1/onnx_to_ir.py`) traduit un modèle ONNX actuel au format compris
  par cette génération de moteur.

Les protocoles détaillés (USB, XLink, relais, échange avec le moteur) sont décrits dans
[`docs/protocoles.md`](docs/protocoles.md) ; les comportements du moteur de 2020.3 et leurs
parades, dans [`docs/moteur-2020.3.md`](docs/moteur-2020.3.md).

## Ce qui a été vérifié sur la clé

Tout ce qui suit a été exécuté sur la clé, par ce paquet, le 28 novembre 2026.

| Vérification | Résultat |
|---|---|
| démarrage de la clé par le moteur (firmware envoyé à travers relais et passerelle) | oui, à chaque session ; premier réseau chargé en 1,5 à 2 s |
| `ncs1 selftest` : 56 petits modèles, onnxruntime contre la clé | 54 exacts (écart au plus 0,12 % du maximum), 2 refus attendus, 0 échec |
| 12 réseaux ImageNet de torchvision, sur une photo et sur un bruit | même classe n°1 que onnxruntime à chaque fois, cosinus des logits ≥ 0,9998 |
| segmentation LR-ASPP MobileNet v3 (320×320) | même étiquette qu'onnxruntime sur 98,8 % des pixels |
| 40 chargements et déchargements dans une même session | aucun effet secondaire |
| deux modèles chargés ensemble | tous deux exacts, y compris après déchargement de l'un |
| commandes `status`, `check`, `bench`, `run`, `classify`, en sessions successives | toutes conformes ; la clé revient au bootloader après chaque session |

Débits mesurés sur la clé (inférence seule, côté moteur ; l'aller-retour depuis Windows
ajoute environ 1 ms) :

| Réseau (224×224, sauf mention) | Latence | Images par seconde |
|---|---|---|
| MobileNet v3 small | 34 ms | 29 |
| ShuffleNet v2 ×0,5 | 34 ms | 29 |
| MNASNet 0,5 | 35 ms | 28 |
| SqueezeNet 1,1 | 40 ms | 25 |
| MobileNet v2 | 54 ms | 18,5 |
| ShuffleNet v2 ×1,0 | 66 ms | 15 |
| EfficientNet-B0 | 86 ms | 11,6 |
| ResNet-18 | 106 ms | 9,4 |
| GoogLeNet | 128 ms | 7,8 |
| DenseNet-121 | 210 ms | 4,8 |
| ResNet-50 | 225 ms | 4,4 |
| Inception v3 (299×299) | 324 ms | 3,1 |
| LR-ASPP MobileNet v3, segmentation (320×320) | 1454 ms | 0,7 |

Non vérifié : les réseaux plus lourds que ResNet-50, les exécutions de plusieurs heures,
d'autres ports ou concentrateurs USB, et une autre machine que celle-ci.

## Prérequis

- Windows 10 ou 11, la clé sur un port USB.
- Docker Desktop lancé (le moteur tourne en conteneur Linux ; il ne peut pas tourner sur
  Windows).
- Python 3.10 ou plus, avec `numpy`. Pour traduire des modèles : `onnx` ; pour les comparer
  à onnxruntime : `onnxruntime`. Tout a été vérifié avec **Python 3.12**.

Rien d'autre : ni pilote, ni kit de développement, ni compte Intel.

## Installation

```
git clone https://github.com/duan78/NCSreborn.git
cd NCSreborn
py -3.12 -m pip install -e ".[convert]"   # numpy, onnx, onnxruntime, et la commande ncs1
py -3.12 -m ncs1 build                    # une fois : image Docker du moteur
py -3.12 -m ncs1 status                   # la clé doit apparaître « en etat bootloader »
```

Sans installation, les mêmes commandes s'écrivent `py -3.12 -m ncs1 ...`, depuis la racine
du dépôt. Sans l'extra `convert`, tout fonctionne sauf `inspect`, `convert`, `check` et
`selftest`.

`ncs1 build` construit l'image `ncs1-runtime:2020.3.2` à partir de l'image officielle
`openvino/ubuntu18_runtime:2020.3.2` (0,5 Go de téléchargement, 1,55 Go sur disque), puis en
extrait le firmware de la clé vers `ncs1/firmware/` (voir *Ce que ce dépôt ne contient
pas*).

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
| `ncs1 selftest` | batterie d'opérations, onnxruntime contre le moteur |
| `ncs1 reset` | ramène la clé au bootloader |
| `ncs1 build` | construit l'image Docker du moteur |

`--device CPU` fait tourner n'importe quelle commande sur le processeur du moteur, sans la clé :
pratique pour vérifier un modèle. `CIBLE` est un modèle `.onnx` ou un dossier déjà traduit
(`net.xml` et `net.bin`). `-v` ajoute le journal du moteur et la trace des entrées et sorties.

La clé n'accepte qu'une requête d'inférence à la fois : `--pipeline` (et `requests` en Python)
plus grand que 1 est accepté, sans gain.

Sans `--model`, `classify` exporte une fois MobileNet v3 small de torchvision vers
`~/.ncs1/models` (demande `torch` et `torchvision`) ; tout modèle ONNX de classification
ImageNet à 224×224 convient aussi.

Exemple complet :

```
ncs1 check resnet18.onnx
ncs1 bench resnet18.onnx --runs 100
ncs1 classify chien.jpg --model mobilenet_v3_small.onnx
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

Le modèle n'est chargé qu'une fois : chaque inférence ne paie que le calcul et le transfert.
Plusieurs modèles peuvent tenir chargés ensemble dans la limite de la mémoire de la clé.

## Modèles pris en charge

Tout modèle **ONNX à formes fixes** (opset 10 ou plus) construit avec les opérations
suivantes — de loin les plus courantes dans les réseaux de classification et de détection :

- **Convolution** (y compris par groupes et par profondeur, dilatée), **MaxPool**,
  **AveragePool**, regroupements globaux ;
- **ReLU**, **LeakyReLU**, **PReLU**, **Clip** (ReLU6), **HardSigmoid**, **HardSwish**,
  **Sigmoid**, **Tanh**, **ELU**, **Sqrt**, **Exp**, **Log** ;
- **Add**, **Sub**, **Mul**, **Div**, **Sum**, **Mean**, **Gemm**, **MatMul**, **Concat**,
  **Split**, **Softmax**, **Flatten**, **Reshape**, **Transpose**, **Squeeze**, **Unsqueeze** ;
- **BatchNormalization** (fondue dans les poids de la convolution qui la précède) ;
- **Pad** (zéros) et **Slice**/**Gather** à paramètres constants, **ReduceMean/Max/Min/Sum**,
  **Tile**, **Upsample**, **Resize** : plus proche voisin avec toute règle d'arrondi, linéaire
  sur toutes les grilles d'ONNX (demi-pixel, PyTorch, `align_corners`, asymétrique).

Tout ce qui ne dépend que de constantes ou de formes — calculs de `Shape`, `Gather`,
`Concat`, `Cast`, `Range`… — est évalué une fois à la conversion : les modèles exportés de
PyTorch ou TensorFlow ont des dizaines de ces nœuds, qui disparaissent. Une conversion
typique prend moins d'une seconde.

Deux détails du moteur de 2020.3 sont corrigés à la conversion, sans rien demander :
son redimensionnement place ses échantillons sur sa propre grille (et arrondit le plus proche
voisin à sa façon), donc la traduction substitue deux produits matriciels exacts dès que les
deux repères diffèrent ; et son greffon Myriad se trompe sur les moyennes dont le bourrage
compte dans la division, donc la traduction exclut le bourrage puis corrige le résultat.

`ncs1 inspect` dit immédiatement ce qu'un modèle contient et ce qui sera refusé.

### Limites, honnêtement

- **La clé calcule en FP16.** Les poids sont convertis en demi-précision : comptez jusqu'à
  1 % d'écart sur les sorties d'un réseau profond, sans changement de classe en pratique.
- **Non prises en charge** : la normalisation de réponse locale (`LRN`, rare aujourd'hui :
  AlexNet, GoogLeNet d'origine) ; le `Resize` linéaire anticrénelé en rétrécissement (PyTorch
  et onnxruntime n'en donnent pas la même valeur, la conversion refuse plutôt que de choisir) ;
  tout ce qui est propre aux transformeurs et aux grands modèles (attention, `Where`, `TopK`,
  `NonMaxSuppression`, formes dynamiques) ; les déconvolutions. La clé, avec ses ~100 GFLOPS
  et sa mémoire, n'en aurait de toute façon pas l'usage.
- **Une requête d'inférence à la fois**, et un seul processeur sur la clé : le débit est
  l'inverse de la latence.
- **Pas de durée par couche** : ce moteur ne la fournit ni sur la clé ni sur son processeur.
  `ncs1 bench` donne les durées globales.
- **La mémoire de la clé limite la taille des réseaux.** ResNet-50 (25 millions de
  paramètres) y tient ; rien de plus gros n'a été essayé.

## Dépannage

- **« Debrancher et rebrancher la cle, puis relancer »** : le moteur n'a pas réussi à mettre
  la clé en route (état laissé par un programme qui s'est mal terminé). `ncs1 reset` la
  ramène au bootloader ; si elle ne répond plus du tout, la débrancher et la rebrancher.
  Rien de cela ne s'est produit pendant la vérification (des dizaines de sessions).
- **« Failed to allocate graph: NC_ERROR »** : la clé n'a plus de mémoire pour ce réseau, ou
  un réseau chargé juste avant l'a laissée dans un mauvais état. La session rend la main
  quand elle se termine et la suivante repart d'une clé neuve ; essayer un modèle plus léger.
- **`status` dit « firmware en cours »** : un programme vient de laisser la clé dans cet
  état. Rien à faire : une session `Engine` la remet elle-même au bootloader avant de
  démarrer, et `ncs1 reset` le fait à la main.
- **Le moteur ne démarre pas** : Docker Desktop est-il lancé, l'image construite
  (`ncs1 build`) ? Sans la clé, `devices` liste seulement `CPU`.
- **« Accès refusé »** en parlant à la clé : un autre programme (ou une session `Engine`)
  la tient déjà. Fermer l'autre programme.

## Ce que ce dépôt ne contient pas

- **Le firmware de la clé** (`usb-ma2450.mvcmd`, 1,8 Mo). C'est un binaire d'Intel, il n'est
  pas redistribué ici : `ncs1 build` l'extrait de l'image officielle vers
  `ncs1/firmware/`. Le moteur n'en a pas besoin (il utilise celui de son image) ; seul le
  démarrage direct depuis Windows (`ncs1.device.boot`, un diagnostic) le lit.
- **Le moteur d'inférence** : il vient de l'image Docker officielle
  `openvino/ubuntu18_runtime:2020.3.2`, téléchargée par `ncs1 build`.
- **Des modèles** : les réseaux d'essai (torchvision) ne sont pas distribués avec ce dépôt ;
  `ncs1 classify` exporte le sien à la demande.

## Organisation du dépôt

| Fichier | Rôle |
|---|---|
| `ncs1/winusb.py` | accès WinUSB sans dépendance (énumération, descripteurs, transferts) |
| `ncs1/usbproto.py` | protocole entre le relais et la passerelle |
| `ncs1/relay.py` | le relais USB sur la boucle locale |
| `ncs1/xlink.py` | dialogue direct avec le firmware (sonde, redémarrage) |
| `ncs1/device.py` | état de la clé, démarrage du firmware, extraction du firmware |
| `ncs1/rpc.py` | échange de messages et de tenseurs (utilisé des deux côtés) |
| `ncs1/client.py` | `Engine` et `Model` : relais, conteneur, inférences, mesures |
| `ncs1/ir.py` | écriture du format IR v10 du moteur |
| `ncs1/onnx_fold.py` | évaluation des calculs constants d'un modèle ONNX |
| `ncs1/onnx_to_ir.py` | la traduction proprement dite |
| `ncs1/selftest.py` | batterie d'opérations, onnxruntime contre le moteur |
| `ncs1/cli.py`, `ncs1/__main__.py` | la ligne de commande |
| `ncs1/docker/` | image du moteur : `Dockerfile`, passerelle `libusb_relay.c`, serveur `ncs_server.py` |
| `ncs1/data/imagenet_classes.txt` | noms des classes ImageNet, pour la démonstration |
| `docs/protocoles.md` | USB, XLink, relais, échange avec le moteur |
| `docs/moteur-2020.3.md` | comportements du moteur, parades, méthode de vérification |

Sources officielles dont tout est tiré : image Docker `openvino/ubuntu18_runtime:2020.3.2`
(moteur, plugin, firmware) ; protocoles USB et XLink dans les sources d'OpenVINO 2020.3.2.
