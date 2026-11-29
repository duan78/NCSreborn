# NCSreborn — Intel Neural Compute Stick 1 sous Windows, en 2026

**English (summary).** NCSreborn brings the 2017 *Intel Movidius Neural Compute Stick*
(Myriad 2) back to life from Windows, with no driver to install and no administrator
rights. It runs the last engine that supports the stick (OpenVINO 2020.3.2, from Intel's
official Linux Docker image), reaches the USB key through a small relay, converts current
ONNX models for that engine, and checks the result against onnxruntime. What the key cannot
run (non-maximum suppression, top-k…) is executed on the PC by onnxruntime, so detection
models work as they are. Verified on real hardware on 28 November 2026: a 59-case
self-test, 12 torchvision ImageNet models, one segmentation model, a face detector and
YOLOv8n give the same results as onnxruntime. Speed on the key: face detection 20 images/s
(YuNet), object detection 10 images/s (YOLOv8n, 224×224), classification 29 images/s
(MobileNet v3 small). A language model too: a llama2.c checkpoint (TinyStories-15M, or one
trained on a corpus of your own) writes text on the key at 15 tokens per second, its
conversation memory kept on the PC — transformers, once the network is written the way the
key's plugin computes them right. Requirements: Windows 10 or 11, Docker Desktop, Python 3.10
or later with numpy. The full documentation below is in French.

```
git clone https://github.com/duan78/NCSreborn.git
cd NCSreborn
py -3.12 -m pip install -e ".[convert]"
py -3.12 -m ncs1 build       # once: builds the engine image (about 1.5 GB to download)
py -3.12 -m ncs1 status      # the key must show "en etat bootloader"
py -3.12 -m ncs1 selftest
py -3.12 -m ncs1 faces photo.jpg       # face detection, on the key
py -3.12 -m ncs1 llm "Once upon a time"    # TinyStories-15M writes a story, on the key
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
- **Le modèle de langage** (`ncs1/llm.py`) fait écrire un point de contrôle llama2.c
  (TinyStories, ou un modèle entraîné sur un corpus à soi) : la clé calcule un pas de décodage
  à coût constant, l'ordinateur garde l'encodage, le classifieur et la mémoire de la conversation.

Les protocoles détaillés (USB, XLink, relais, échange avec le moteur) sont décrits dans
[`docs/protocoles.md`](docs/protocoles.md) ; les comportements du moteur de 2020.3 et leurs
parades, dans [`docs/moteur-2020.3.md`](docs/moteur-2020.3.md) ; les modèles utiles (visages,
objets), ce qu'ils coûtent sur la clé et comment s'en servir, dans
[`docs/modeles.md`](docs/modeles.md) ; le modèle de langage, dans
[`docs/langage.md`](docs/langage.md).

## Ce qui a été vérifié sur la clé

Tout ce qui suit a été exécuté sur la clé, par ce paquet, le 28 novembre 2026.

| Vérification | Résultat |
|---|---|
| démarrage de la clé par le moteur (firmware envoyé à travers relais et passerelle) | oui, à chaque session ; premier réseau chargé en 1,5 à 2 s |
| `ncs1 selftest` : 62 petits modèles, onnxruntime contre la clé | 59 exacts (écart au plus 0,12 % du maximum), 3 refus attendus, 0 échec |
| 12 réseaux ImageNet de torchvision, sur une photo et sur un bruit | même classe n°1 que onnxruntime à chaque fois, cosinus des logits ≥ 0,9998 |
| segmentation LR-ASPP MobileNet v3 (320×320) | même étiquette qu'onnxruntime sur 98,8 % des pixels |
| détection de visages YuNet, de 320×256 à 640×640 | visages identiques à onnxruntime ; décodage identique à `FaceDetectorYN` d'OpenCV |
| détection d'objets YOLOv8n (80 classes), suppression de doublons sur l'ordinateur | mêmes cadres et mêmes notes qu'onnxruntime, en 224 et en 320 |
| 40 chargements et déchargements dans une même session | aucun effet secondaire |
| deux modèles chargés ensemble | tous deux exacts, y compris après déchargement de l'un |
| commandes `status`, `check`, `bench`, `run`, `classify`, `detect`, `faces`, en sessions successives | toutes conformes ; la clé revient au bootloader après chaque session |
| `ncs1 llm` : TinyStories-15M (6 couches), un pas de décodage sur la clé, mémoire de la conversation sur l'ordinateur | conforme à onnxruntime à 0,16 % ; 50 jetons gloutons sur 50 identiques au modèle en flottant ; 15 jetons/s |

Débits mesurés sur la clé (inférence seule, côté moteur ; l'aller-retour depuis Windows
ajoute environ 1 ms) :

| Réseau | Latence | Images par seconde |
|---|---|---|
| YuNet, visages (320×320) | 47 ms | 21 |
| MobileNet v3 small (224×224) | 34 ms | 29 |
| ShuffleNet v2 ×0,5 (224×224) | 34 ms | 29 |
| MNASNet 0,5 (224×224) | 35 ms | 28 |
| SqueezeNet 1,1 (224×224) | 40 ms | 25 |
| MobileNet v2 (224×224) | 54 ms | 18,5 |
| ShuffleNet v2 ×1,0 (224×224) | 66 ms | 15 |
| EfficientNet-B0 (224×224) | 86 ms | 11,6 |
| YOLOv8n, 80 classes (224×224) | 89 ms | 11,2 |
| ResNet-18 (224×224) | 106 ms | 9,4 |
| GoogLeNet (224×224) | 128 ms | 7,8 |
| YOLOv8n (320×320) | 135 ms | 7,4 |
| YuNet, visages (640×640) | 138 ms | 7,2 |
| DenseNet-121 (224×224) | 210 ms | 4,8 |
| ResNet-50 (224×224) | 225 ms | 4,4 |
| Inception v3 (299×299) | 324 ms | 3,1 |
| LR-ASPP MobileNet v3, segmentation (320×320) | 1454 ms | 0,7 |

Bout à bout, capture, décodage sur l'ordinateur et dessin compris : 20,5 images/s pour
`ncs1 faces` (YuNet en 320×256) et 10,2 pour `ncs1 detect` (YOLOv8n en 224), mesuré sur un
fichier vidéo.

Non vérifié : les réseaux plus lourds que ResNet-50, les exécutions de plusieurs heures,
d'autres ports ou concentrateurs USB, une autre machine que celle-ci, et le mode `--show`
(fenêtre) des commandes `detect` et `faces`.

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
`openvino/ubuntu18_runtime:2020.3.2` (0,5 Go de téléchargement, 1,55 Go sur disque), puis
vérifie le firmware de la clé livré dans `ncs1/firmware/` (et l'extrait de l'image s'il
manque).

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
| `ncs1 selftest` | batterie d'opérations, onnxruntime contre le moteur |
| `ncs1 llm [MODÈLE] [DÉBUT]` | démo : un modèle de langage (llama2.c) écrit la suite d'un texte |
| `ncs1 reset` | ramène la clé au bootloader |
| `ncs1 build` | construit l'image Docker du moteur |

`--device CPU` fait tourner n'importe quelle commande sur le processeur du moteur, sans la clé :
pratique pour vérifier un modèle. `CIBLE` est un modèle `.onnx` ou un dossier déjà traduit
(`net.xml` et `net.bin`). `-v` ajoute le journal du moteur et la trace des entrées et sorties.

La clé n'accepte qu'une requête d'inférence à la fois : `--pipeline` (et `requests` en Python)
plus grand que 1 est accepté, sans gain.

Un modèle à axes dynamiques se convertit en fixant la forme de son entrée :
`ncs1 convert M.onnx --input-shape 1x3x320x256` (`nom=1x3x320x256`, à répéter, s'il y en a
plusieurs).

Sans `--model`, `classify` exporte une fois MobileNet v3 small de torchvision vers
`~/.ncs1/models` (demande `torch` et `torchvision`) ; tout modèle ONNX de classification
ImageNet à 224×224 convient aussi. Sans `--model`, `faces` télécharge une fois YuNet (232 Ko,
licence MIT), et `detect` exporte une fois YOLOv8n (demande le paquet `ultralytics` ; ses
poids sont sous licence AGPL-3.0). `detect` et `faces` travaillent sans fenêtre : sur les
images données, ou sur un flux (`--source` : numéro de caméra ou fichier vidéo), avec
`--save` pour écrire la vidéo annotée et `--show` pour l'afficher. Voir
[`docs/modeles.md`](docs/modeles.md).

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

Le modèle n'est chargé qu'une fois : chaque inférence ne paie que le calcul et le transfert.
Plusieurs modèles peuvent tenir chargés ensemble dans la limite de la mémoire de la clé.
`convert(m, input_shapes={"images": (1, 3, 320, 320)})` fixe la forme d'une entrée à axes
dynamiques. Quand un modèle ne tient pas entier sur la clé, `infer()` exécute ce qui manque
sur l'ordinateur, avec onnxruntime, et rend les sorties du modèle entier : `ms` ne mesure
alors que la clé.

## Un modèle de langage sur la clé

Un point de contrôle au format llama2.c — TinyStories de karpathy, ou un modèle de 15 M de
paramètres entraîné sur un corpus à soi (l'outillage de
[CoralTPU-Reborn](https://github.com/duan78/CoralTPU-Reborn) en produit, sur un processeur) —
écrit la suite d'un texte :

```
py -3.12 -m ncs1 llm "Once upon a time, there was a dragon"     TinyStories-15M, rapporté une fois (61 Mo)
py -3.12 -m ncs1 llm mon-modele.bin "Le début du texte" --tokenizer tokenizer.bin
py -3.12 -m ncs1 llm                                             une session : un début par ligne
```

```
> Once upon a time, there was a dragon. The dragon was big and green. He lived in a cave on a mountain. One day, the dragon was very hungry.
He wanted to eat something yummy. So, he went to the forest to find some food.
  [54 jetons en 4,0 s : 15 jetons/s, 52 ms par pas côté moteur]
```

**Comment.** La clé calcule un pas de décodage à coût constant. L'encodage des jetons et le
classifieur, les deux tables de 32 000 lignes, restent sur l'ordinateur ; la mémoire de la
conversation aussi : à chaque jeton, le réseau reçoit les clés et les valeurs de chaque couche
et rend celles du jeton courant. Sans cette mémoire portée par l'ordinateur, chaque jeton
devrait repasser tout le préfixe : 0,25 s par passe à 16 jetons de contexte, 0,93 s à 64, 3,6 s
à 256 — un peu plus d'un jeton par seconde. Avec, 52 ms par jeton, quel que soit le contexte.

Ce qui le rend possible : le greffon Myriad du moteur 2020.3 sait multiplier deux tenseurs
calculés par lots (les questions par les clés, les poids par les valeurs), dès qu'on lui
présente deux rangs 3 de même lot ; le convertisseur le traduit désormais, et trois cas
d'auto-test le vérifient. Les mesures, la méthode et les limites :
[`docs/langage.md`](docs/langage.md).

## Modèles pris en charge

Tout modèle **ONNX** (opset 10 ou plus) à formes fixes — ou dont on fixe la forme — construit
avec les opérations suivantes, de loin les plus courantes dans les réseaux de classification,
de détection et de pose :

- **Convolution** (y compris par groupes et par profondeur, dilatée), **MaxPool**,
  **AveragePool**, regroupements globaux ;
- **ReLU**, **LeakyReLU**, **PReLU**, **Clip** (ReLU6), **HardSigmoid**, **HardSwish**,
  **Sigmoid**, **Tanh**, **ELU**, **Sqrt**, **Exp**, **Log** ;
- **Add**, **Sub**, **Mul**, **Div**, **Sum**, **Mean**, **Gemm**, **MatMul**, **Concat**,
  **Split**, **Softmax**, **Flatten**, **Reshape**, **Transpose**, **Squeeze**, **Unsqueeze** ;
- **MatMul** de deux tenseurs calculés, par lots : `[B, N, K]` par `[B, K, M]`, les deux de même
  lot — l'attention d'un transformeur ;
- **BatchNormalization** (fondue dans les poids de la convolution qui la précède) ;
- **Pad** (zéros) et **Slice**/**Gather** à paramètres constants, **ReduceMean/Max/Min/Sum**,
  **Tile**, **Upsample**, **Resize** : plus proche voisin avec toute règle d'arrondi, linéaire
  sur toutes les grilles d'ONNX (demi-pixel, PyTorch, `align_corners`, asymétrique).

Tout ce qui ne dépend que de constantes ou de formes — calculs de `Shape`, `Gather`,
`Concat`, `Cast`, `Range`… — est évalué une fois à la conversion : les modèles exportés de
PyTorch ou TensorFlow ont des dizaines de ces nœuds, qui disparaissent. Une conversion
typique prend moins d'une seconde.

**Le post-traitement passe sur l'ordinateur.** Les opérations que la clé refuse —
`NonMaxSuppression`, `TopK`, `ArgMax`, `Where`… — et tout ce qui en dépend sont écrites à part
(`host.onnx`) et exécutées sur l'ordinateur par onnxruntime, la clé renvoyant les tenseurs
intermédiaires. C'est ce qui rend un YOLO utilisable tel quel. La coupure n'est acceptée que
si cette part est légère (au plus 2 % des multiplications) : une opération refusée au cœur
d'un réseau le fait refuser en entier.

Trois détails du moteur de 2020.3 et de son greffon Myriad sont corrigés à la conversion, sans
rien demander : son redimensionnement place ses échantillons sur sa propre grille (et arrondit
le plus proche voisin à sa façon), donc la traduction substitue deux produits matriciels
exacts partout où la couche du moteur ne convient pas (elle convient pour un agrandissement
entier au plus proche voisin) ; son greffon se trompe sur les moyennes dont le bourrage compte
dans la division, donc la traduction exclut le bourrage puis corrige le résultat ; et une
convolution 1×1 à très peu de canaux de sortie n'écrit qu'une partie de son résultat sur la
clé, donc la traduction la remplace par un produit matriciel — cinq fois plus rapide, au
passage.

`ncs1 inspect` dit immédiatement ce qu'un modèle contient et ce que la clé refusera.

### Limites, honnêtement

- **La clé calcule en FP16.** Les poids sont convertis en demi-précision : comptez jusqu'à
  1 % d'écart sur les sorties d'un réseau profond, sans changement de classe en pratique.
- **Elle est lente, et pas là où on croit.** Chaque étage coûte environ 0,12 ms quel que soit
  son travail, et une convolution « depthwise » coûte autant qu'une convolution dense quatre
  fois plus grosse : un réseau est limité par son nombre de couches au moins autant que par
  ses calculs. Peu de couches, denses, et une résolution modérée (voir
  [`docs/modeles.md`](docs/modeles.md)).
- **Non prises en charge** : ce qui est refusé au cœur d'un réseau — les déconvolutions, les
  formes qui restent dynamiques ; la normalisation de
  réponse locale (`LRN`, rare aujourd'hui : AlexNet, GoogLeNet d'origine), que la clé calcule
  faux ; le `Resize` linéaire anticrénelé en rétrécissement (PyTorch et onnxruntime n'en
  donnent pas la même valeur, la conversion refuse plutôt que de choisir).
- **Une requête d'inférence à la fois**, et un seul processeur sur la clé : le débit est
  l'inverse de la latence.
- **Pas de durée par couche** : ce moteur ne la fournit ni sur la clé ni sur son processeur.
  `ncs1 bench` donne les durées globales.
- **La mémoire de la clé limite la taille des réseaux.** ResNet-50 (25 millions de
  paramètres) y tient ; rien de plus gros n'a été essayé.
- **Le modèle de langage reste petit et lent.** 15 jetons par seconde pour 15 M de paramètres,
  sur un modèle qui prolonge un texte sans conversationner ; une seule requête à la fois. Le
  greffon Myriad refuse qu'un des deux membres d'un produit par lots diffuse sa dimension de
  lot, ce qui interdit certains raccourcis d'écriture ; le pas de décodage n'accepte pas les
  têtes de mémoire groupées (TinyStories-260K).
- **Un processeur de PC récent la bat largement.** Sur la machine qui a servi à ces essais,
  onnxruntime exécute YuNet en 6 à 8 ms, contre 47 ms sur la clé. L'intérêt de la clé est
  ailleurs : un coprocesseur USB (10 W au plus, d'après son descripteur) qui calcule à part,
  sans solliciter le processeur, pour de la présence ou de la détection en continu — et le
  plaisir de faire revivre du matériel.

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

- **Le moteur d'inférence** : il vient de l'image Docker officielle
  `openvino/ubuntu18_runtime:2020.3.2`, téléchargée par `ncs1 build`.
- **Des modèles** : les réseaux d'essai (torchvision) ne sont pas distribués avec ce dépôt ;
  `ncs1 classify` exporte le sien à la demande, `ncs1 faces` télécharge YuNet (licence MIT)
  et `ncs1 detect` exporte YOLOv8n (poids sous licence AGPL-3.0).

## Organisation du dépôt

| Fichier | Rôle |
|---|---|
| `ncs1/winusb.py` | accès WinUSB sans dépendance (énumération, descripteurs, transferts) |
| `ncs1/usbproto.py` | protocole entre le relais et la passerelle |
| `ncs1/relay.py` | le relais USB sur la boucle locale |
| `ncs1/xlink.py` | dialogue direct avec le firmware (sonde, redémarrage) |
| `ncs1/device.py` | état de la clé, démarrage du firmware, contrôle du firmware |
| `ncs1/rpc.py` | échange de messages et de tenseurs (utilisé des deux côtés) |
| `ncs1/client.py` | `Engine` et `Model` : relais, conteneur, inférences, mesures, post-traitement |
| `ncs1/ir.py` | écriture du format IR v10 du moteur |
| `ncs1/onnx_fold.py` | évaluation des calculs constants d'un modèle ONNX |
| `ncs1/onnx_to_ir.py` | la traduction proprement dite, et la coupure vers l'ordinateur |
| `ncs1/vision.py` | décodages et dessin sur l'ordinateur : suppression de doublons, YuNet, YOLO |
| `ncs1/apps.py` | les démonstrations `detect` et `faces`, sur images ou en flux |
| `ncs1/selftest.py` | batterie d'opérations, onnxruntime contre le moteur |
| `ncs1/llm.py` | modèle de langage : lecture d'un point de contrôle llama2.c, vocabulaire, réseau d'un pas de décodage écrit en ONNX, génération |
| `ncs1/cli.py`, `ncs1/__main__.py` | la ligne de commande |
| `ncs1/docker/` | image du moteur : `Dockerfile`, passerelle `libusb_relay.c`, serveur `ncs_server.py` |
| `ncs1/firmware/usb-ma2450.mvcmd` | le firmware Myriad 2 de la clé (1,8 Mo), binaire d'Intel pris dans l'image officielle 2020.3.2 |
| `ncs1/data/imagenet_classes.txt` | noms des classes ImageNet, pour la démonstration |
| `ncs1/data/coco_classes.txt` | noms des 80 classes de `detect` |
| `docs/modeles.md` | les modèles utiles, ce qu'ils coûtent sur la clé, comment s'en servir |
| `docs/langage.md` | le modèle de langage : le pas de décodage, la mémoire portée par l'ordinateur, les mesures, les limites |
| `docs/protocoles.md` | USB, XLink, relais, échange avec le moteur |
| `docs/moteur-2020.3.md` | comportements du moteur, parades, méthode de vérification |

Sources officielles dont tout est tiré : image Docker `openvino/ubuntu18_runtime:2020.3.2`
(moteur, plugin, firmware) ; protocoles USB et XLink dans les sources d'OpenVINO 2020.3.2.

## Licence

Le code de ce dépôt est sous licence MIT (voir [LICENSE](LICENSE)). Le firmware de la clé,
`ncs1/firmware/usb-ma2450.mvcmd`, ne l'est pas : c'est un binaire d'Intel, distribué ici tel
qu'il se trouve dans l'image Docker officielle `openvino/ubuntu18_runtime:2020.3.2`, et il garde
ses droits propres. Les modèles que les commandes rapportent ou exportent gardent aussi leurs
licences (YuNet : MIT ; les poids de YOLOv8 : AGPL-3.0).
