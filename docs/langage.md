# Un modèle de langage sur la clé

La clé fait écrire de très petits modèles de langage : un point de contrôle au format llama2.c — TinyStories de
karpathy (de 260 K à 42 M de paramètres), ou un modèle de 15 M de paramètres entraîné sur un corpus à soi. Seul,
ou plusieurs textes d'un même pas ; sous un guide de décodage ; derrière une API au format OpenAI et une page web.
En Python, sans rien d'autre que `numpy`, Docker Desktop et le paquet `onnx` pour la traduction.

```
py -3.12 -m ncs1 llm "Once upon a time, there was a dragon"        TinyStories-15M, rapporté une fois (61 Mo)
py -3.12 -m ncs1 llm tinystories260k "Once upon a time"             260 K, têtes de mémoire groupées (1 Mo)
py -3.12 -m ncs1 llm mon-modele.bin "Le début du texte" --tokenizer tokenizer.bin --guide mon_guide.py
py -3.12 -m ncs1 llm "Once upon a time" --variants 4 --temperature 0.8   quatre suites du même début, d'un même pas
py -3.12 -m ncs1 llm                                             une session : un début par ligne
py -3.12 -m ncs1 serve --port 8472                               l'API au format OpenAI
py -3.12 -m ncs1 web --port 8473 --presets sujets.json            la page dans un navigateur
```

```python
from ncs1 import Engine
from ncs1.llm import LLM, export, load_guide

export("mon-modele.bin", "mon-modele-pas", context=64)      # une fois : le réseau du pas, traduit pour la clé
with Engine() as engine:                                    # la clé branchée, Docker lancé
    lm = LLM(engine, "mon-modele-pas", tokenizer="tokenizer.bin")
    print(lm.generate("Le début du texte", 80))                                # glouton : toujours la même suite
    print(lm.generate("Le début du texte", 80, temperature=0.8, top_k=40, seed=3))
    print(lm.generate_batch(["Le début du texte"] * 8, 80, 0.8, seed=3))       # huit suites d'un même pas
    for piece in lm.stream("Le début du texte", 80, 0.8, seed=3): ...          # morceau par morceau
    print(lm.last)                                          # jetons, secondes, jetons/s, ms par pas côté moteur
```

Sans la clé ni Docker : `set NCS1_MOCK=1` (ou `--device MOCK`) exécute le même réseau sur l'ordinateur, à la
vitesse d'onnxruntime.

## Ce que la clé fait, en chiffres

Mesuré le 30 novembre 2026 sur cette clé et ce PC (Windows 11, Ryzen AI), par `bench/llm_check.py` : chaque
modèle est comparé au même réseau du pas calculé en flottant (onnxruntime, la mémoire en flottant aussi).
Journal : [`results/2026-11-30/llm/verification_langage.txt`](../results/2026-11-30/llm/verification_langage.txt).

| Modèle | Poids des couches | Jetons gloutons identiques au flottant | Perplexité (clé / flottant) | Seul |
|---|---|---|---|---|
| TinyStories-260K, 5 couches, 64 dimensions, 4 têtes de mémoire pour 8 de question | 0,5 Mo | 328 sur 328 | 0,909 / 0,908 | **34 jetons/s** (25 ms par pas) |
| **TinyStories-15M**, 6 couches, 288 dimensions | 12 Mo | 330 sur 340 (une divergence au 51ᵉ jeton) | 0,811 / 0,810 | **22 jetons/s** (38 ms par pas) |
| TinyStories-42M, 8 couches, 512 dimensions | 55 Mo | 299 sur 340 (une divergence au 15ᵉ jeton) | 0,888 / 0,890 | **13 jetons/s** (65 ms par pas) |

- **Qualité** : la perplexité de quatre textes est celle du modèle en flottant, à 0,002 nats près ; sur une
  trajectoire réelle, les logits s'écartent d'au plus 2 % (la clé calcule en FP16). Le texte glouton suit le
  modèle en flottant jusqu'au jeton que la demi-précision fait hésiter.
- **Avant et après la journée du 30 novembre** : le pas de TinyStories-15M est passé de 52 ms à 38 ms côté
  moteur, et de 15 à 19–22 jetons/s de bout en bout sur un texte (voir « Trois changements pour la vitesse »).
- Le réseau se charge en 1,7 s (15M) ; `--device CPU` fait tourner le même réseau sur le processeur du moteur,
  sans la clé : 9,5 ms par pas, mais 40 ms bout en bout, le temps de transport des entrées.

Par taille de contexte du réseau (`--context` ; TinyStories-15M, un texte de 60 jetons au plus) :

| Contexte du réseau | Pas de décodage, côté moteur | Bout en bout |
|---|---|---|
| 32 jetons | 30 ms | 26 jetons/s |
| 64 jetons (défaut) | 38 ms | 22 jetons/s |
| 128 jetons | 39 ms | 21 jetons/s |
| 256 jetons | 52 ms | 16 jetons/s |

Plusieurs textes d'un même pas (`--variants`, `generate_batch`, plusieurs débuts dans une requête du serveur ;
TinyStories-15M, contexte 64, 60 jetons chacun) :

| Textes ensemble | Pas de décodage, côté moteur | Jetons/s cumulés |
|---|---|---|
| 1 | 38 ms | 22 |
| 2 | 59 ms | 29 |
| 4 | 100 ms | 35 |
| 8 | 181 ms | 38 |
| 16 | 266 ms | 54 |

Le calcul de la clé grandit d'environ 15 ms par texte : ce qu'on gagne, c'est le prix fixe d'une inférence (le
protocole, voir [`protocoles.md`](protocoles.md)) et le travail de l'ordinateur, payés une fois pour tous les
textes. Deux fois et demie au mieux avec seize textes, pas cinquante : la clé n'est pas un Edge TPU.

## S'en servir

**Dans le terminal.** On tape le début d'un texte, le modèle écrit la suite, mot par mot :

```
py -3.12 -m ncs1 llm "Once upon a time, there was a dragon" --tokens 54
> Once upon a time, there was a dragon. The dragon was big and green. He lived in a cave on a mountain. One day,
  the dragon was very hungry. He wanted to eat something yummy. So, he went to the forest to find some food.
  [54 jetons en 2.9 s : 18.8 jetons/s, 39 ms par pas cote moteur]

py -3.12 -m ncs1 llm                        une session
> +                                         continue le dernier texte
> /t 0.8                                    la température (0 : toujours la même suite)
> /s 120                                    le nombre de jetons au plus
> /g                                        le guide de décodage, s'il y en a un : actif ou non
```

Le premier argument est le modèle quand il le désigne (`tinystories15m`, `tinystories260k`, `tinystories42m`, un
point de contrôle, un dossier traduit) ; sinon c'est le début du texte, et le modèle est TinyStories-15M. `\n`
dans une ligne fait un saut de ligne.

**Derrière une API.** `ncs1 serve` parle le format d'OpenAI : tout ce qui sait s'adresser à un serveur OpenAI
peut utiliser la clé, en lui donnant l'adresse `http://127.0.0.1:8472/v1`.

```
py -3.12 -m ncs1 serve --warm 4,8             les tailles de lot 4 et 8 sont chargées d'avance
curl http://127.0.0.1:8472/v1/completions -H "Content-Type: application/json" -d "{\"prompt\": \"Once upon a time\", \"max_tokens\": 60}"
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8472/v1", api_key="none")
r = client.completions.create(model="tinystories15m-ncs1", prompt="Once upon a time", max_tokens=60)
print(r.choices[0].text)
```

- Les routes : `/v1/completions`, `/v1/chat/completions` (le contenu des messages devient le texte à prolonger),
  `/v1/models`, `/health`.
- `"stream": true` répond au fil de l'eau, comme OpenAI. Plusieurs débuts dans une requête, ou `"n"` suites du
  même début, s'écrivent ensemble.
- `"seed"` fixe le tirage ; `"temperature": 0` donne toujours la même histoire ; `"top_k"` restreint le tirage.
- `"guide": false` se passe du guide chargé (`--guide`).
- Une génération à la fois : les autres requêtes attendent. `--id` nomme le modèle pour les clients.
- Le serveur suit la clé : débranchée, `/health` dit `away` et une génération reçoit 503 ; rebranchée, le serveur
  repart sur elle tout seul (une session moteur met la clé en route sans administrateur) et répond 200 —
  douze secondes dans la vérification, moteur tué en cours de route (`bench/server_check.py`, 23 vérifications,
  dont cinq avec le client officiel `openai`).

**Dans un navigateur.** Une page pour taper un début et voir le texte arriver, avec les réglages (température,
top-k, jetons au plus, graine) et jusqu'à seize variantes du même début écrites ensemble :

```
py -3.12 -m ncs1 web --model mon-modele.bin --presets sujets.json --guide mon_guide.py
```

Puis ouvrir http://127.0.0.1:8473. `--presets` prend une liste JSON de `{"nom", "début"}` (ou `{"name",
"prompt"}`, le format des préréglages de CoralTPU-Reborn : les mêmes fichiers servent) : chacun devient un bouton
qui remplit la zone de texte, un `|` dans le texte marquant l'endroit du curseur (`examples/presets.json`). La
page suit la clé comme le serveur : débranchée, elle le dit ; rebranchée, elle revient d'elle-même.

**Depuis Python.**

```python
lm = LLM(engine, "stories15m", tokenizer="tokenizer.bin")   # un objet par dossier traduit
print(lm.generate("Once upon a time"))                      # une histoire
print(lm.generate("Once upon a time", 60, temperature=0.8, top_k=40, seed=3))
for piece in lm.stream("Once upon a time", 100, 0.8, seed=3): ...        # morceau par morceau
stories = lm.generate_batch(["Once upon a time"] * 8, 100, 0.8, seed=3)  # huit histoires en parallèle
guide = load_guide("examples/guide_basic.py", lm)
print(lm.generate("Once upon a time", 100, 0.8, seed=3, guide=guide))
```

`lm.last` dit ce qu'a coûté la dernière génération : `tokens`, `seconds`, `tok_s`, `ms` par pas côté moteur,
`finished` (le modèle a-t-il terminé le texte lui-même), `batch`. Le premier appel d'une taille de lot jamais vue
traduit et charge son réseau (deux à quatre secondes) : `serve` et `web` acceptent `--warm 4,8` pour le faire
d'avance.

**Le guide de décodage.** Un petit modèle écrit des mots qui n'existent pas, un mot deux fois de suite, des
tournures que le corpus n'aurait pas permises. Un guide regarde les candidats de chaque pas avant le tirage, et dit
ce que chacun a contre lui :

```python
guide = load_guide("examples/guide_basic.py", lm)          # un fichier Python dont guide(lm) rend la fonction
print(lm.generate("Once upon a time", 100, 0.8, seed=3, guide=guide))
```

La fonction reçoit les identifiants des jetons candidats (les 256 meilleurs du pas) et le texte écrit jusqu'ici, et
rend une pénalité par candidat, ajoutée à son logit avant le top-k et le tirage : `-inf` interdit.
`examples/guide_basic.py` interdit un mot après lui-même et une phrase déjà écrite. Un guide à vous peut tenir un
vocabulaire (un mot qui se forme doit commencer comme un mot qui existe), des tournures interdites, des faits à ne
pas contredire : tout ce qu'une fonction du texte peut voir. `ncs1 llm --guide`, `serve --guide` et `web --guide`
en chargent un. Le même fichier sert sur la clé Coral (CoralTPU-Reborn) et sur celle-ci ; le guide tourne sur
l'ordinateur, pendant les 38 ms de la clé.

**Seulement les jetons du corpus.** Le vocabulaire de Llama-2 a 32 000 jetons ; un corpus d'un seul domaine en
utilise un tiers. Garde la liste à côté du point de contrôle sous le nom `<nom>.tokens.txt`
(`train\used_tokens.py` de CoralTPU-Reborn l'écrit), et le classifieur ne calcule les logits que de ceux-là : un
jeton d'une autre langue ne peut plus sortir. `LLM(…, tokens=False)` ignore la liste.

## Comment : un pas, sa mémoire dans le conteneur

Un transformeur génère un jeton à la fois. La façon naïve, sur une clé qui ne garde rien entre deux appels, est de
repasser tout le préfixe à chaque jeton :

| Préfixe recalculé | Une passe | Chargement |
|---|---|---|
| 16 jetons | 248 ms | 2,5 s |
| 64 jetons | 927 ms | 4,9 s |
| 256 jetons | 3,6 s | 20,8 s |

Environ 14 ms par jeton de contexte : un peu plus d'un jeton par seconde, et de moins en moins vite à mesure que le
texte s'allonge.

Le réseau du pas fait autre chose. Il reçoit **un** jeton, et la mémoire de la conversation : pour chacune des
couches, les clés et les valeurs de toutes les positions passées, `[têtes, contexte, dimension]`. Il rend l'état
caché du jeton courant, et ses clés et valeurs à chaque couche, pour le pas suivant. Le coût ne dépend plus de la
longueur du texte.

```
entrees  x [1,1,288]  cos, sin [1,1,48]  masque [1,1,T+1]  K0..K5, V0..V5 [6,T,48]
            |
        +---+--------------------------------------------------------------+
        | couche : norme, questions cles valeurs, rotation, concaténation |
        |         avec la mémoire, attention, norme, réseau d'avance      |
        +---+--------------------------------------------------------------+
sorties  h [1,1,288]  k0..k5, v0..v5 [6,1,48]
```

Ce qui reste sur l'ordinateur : l'encodage des jetons, le classifieur (les deux tables de 32 000 lignes : 0,5 ms
par jeton), et le choix du jeton. **La mémoire, elle, reste dans le conteneur du moteur** (depuis le 30 novembre) :
le serveur garde chaque entrée d'un réseau d'une inférence à la suivante, et le pas n'envoie que les lignes
nouvelles — les clés et valeurs du jeton précédent, 7 Ko — au lieu des 442 Ko de la mémoire entière. La mémoire
traverse donc l'USB une fois par pas (c'est le prix d'une clé qui ne garde rien), mais plus le trajet de Windows
au conteneur : 7 ms de moins par jeton.

Le réseau est écrit directement en ONNX, avec les opérations les plus simples : produit matriciel, multiplication,
addition, division, racine, moyenne, sigmoid, softmax, concaténation, transposition, remise en forme. Ni coupe, ni
gather.

- **La rotation des positions** tourne chaque tête du même angle : c'est un produit ordinaire à poids constant, par
  blocs diagonaux (un bloc par tête), qui les tourne toutes d'un coup. Le même calcul, un produit par tête « par
  lots », coûte six fois plus sur la clé : 5 ms de gagnées par pas.
- **Les têtes de mémoire groupées** (`n_kv_heads` inférieur à `n_heads`, comme TinyStories-260K) ne coûtent rien :
  la tête de mémoire j sert les têtes de question j·r à j·r+r−1 (r = H/Hm), comme dans llama2.c ; le réseau
  remodèle les questions en `[têtes de mémoire, r, dimension]` et calcule ensemble celles d'une même tête de
  mémoire. La mémoire reste compacte.
- **Plusieurs textes d'un pas** : textes et têtes partagent l'axe de lot du réseau, `[B·Hm, T, hd]`, et le travail
  linéaire se fait en `[B, dimension]`. Chaque texte avance d'un jeton à chaque appel ; ceux qui ont fini
  n'écrivent plus.
- **L'entrée est `[1, 1, 288]`**, pas `[1, 288]` : le greffon Myriad tient la première dimension d'une entrée pour
  un lot, et refuse une entrée de rang 2 remodelée en rang 3.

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
Le convertisseur exige donc deux rangs 3, de même lot. Deux autres règles apprises en route :

- **La première dimension d'une entrée est un lot, et le greffon la force à 1.** Une entrée `[16, 288]` était
  chargée comme `[1, 288]`, et la remise en forme qui suivait devenait impossible. Le jeton entre donc en `[1, 1, 288]`.
- **L'importateur ONNX du moteur plante** (erreur de segmentation) sur un fichier écrit par un `onnx` actuel : d'où
  le convertisseur du paquet, qui reste la seule porte d'entrée.

Et une troisième, mesurée le 30 novembre avec `bench/anatomy.py` : un produit par lots à petit lot coûte cinq fois
le même calcul en rang 2 (`[6, 1, 48]` par `[48, 48]` : 0,51 ms ; `[1, 288]` par `[288, 288]` : 0,08 ms), les
opérations élémentaires 0,02 ms au plus, les remodelages rien.

L'autotest en garde la trace : trois de ses 70 cas sont le réseau du pas — un texte, des têtes groupées, huit
textes d'un pas —, comparés à une référence écrite en numpy (`ncs1/selftest.py`, `reference_step`), sur la clé
comme sur le processeur du moteur et sur la clé simulée.

## Trois changements pour la vitesse (30 novembre)

Mesurés l'un après l'autre sur la clé, exactitude conservée (70 cas sur 70) ; le détail de là où va le temps est
dans [`protocoles.md`](protocoles.md), section 6.

| Changement | Où | Ce qu'il a coûté par pas de décodage |
|---|---|---|
| **Écritures acquittées d'avance** : la passerelle déclare faite une petite écriture dès qu'elle est partie vers le relais, et lit sa réponse avant celle de l'appel suivant | `ncs1/docker/libusb_relay.c` | −4 ms |
| **Rotation par blocs** : un produit ordinaire à poids constant au lieu de deux produits par tête | `ncs1/llm.py` | −5 ms |
| **Mémoire dans le conteneur** : le pas n'envoie plus que les lignes nouvelles de Windows au moteur | `ncs1/docker/ncs_server.py`, `ncs1/client.py`, `ncs1/llm.py` | −7 ms |

Avant : 52 ms côté moteur, 66 ms de bout en bout, 15 jetons/s. Après : 38 ms côté moteur, 42 ms de bout en bout
en médiane (`bench/transport.py`, machine au repos) : de 19 à 22 jetons/s sur un texte, selon la course ; sous un
entraînement de trente threads sur le même processeur, le même pas vaut de 49 à 59 ms. `NCSD_EARLY=0` dans le
conteneur rend les écritures synchrones, comme avant (`Engine(env={"NCSD_EARLY": "0"})`).

Ce qui reste : une vingtaine d'allers-retours entre le moteur et la clé, à environ une milliseconde chacun (le
trajet de Docker Desktop, 0,75 ms l'aller-retour au repos), que rien ne peut anticiper du côté des
lectures ; et le temps de la clé elle-même.

## S'en servir avec son propre modèle

Un point de contrôle au format legacy de llama2.c (celui de `export_meta_llama_bin.py`), avec le vocabulaire de
Llama-2 (`tokenizer.bin`). Pour entraîner un tel modèle sur un corpus à soi, sans GPU, l'outillage de
[CoralTPU-Reborn](https://github.com/duan78/CoralTPU-Reborn) (dossier `train`) produit exactement ce format : un
même modèle écrit alors sur les deux clés, avec les mêmes guides de décodage.

- `context` (64 par défaut) fixe la taille de la mémoire, donc du texte le plus long possible : prompt et suite
  compris. Plus grand ralentit un peu chaque jeton (voir le tableau).
- `--tokenizer` donne le vocabulaire ; sans lui, `tokenizer.bin` placé à côte du point de contrôle, sinon celui de
  llama2.c (rapporté une fois).
- La liste `<nom>.tokens.txt` à côté du point de contrôle restreint le classifieur aux jetons du corpus.
- Le point de contrôle reste sur l'ordinateur ; seules les couches partent sur la clé. Un modèle entraîné sur un
  corpus privé ne quitte pas la machine.
- Un objet `LLM` par dossier traduit : deux objets sur le même dossier se disputent son réseau.

## Limites

- **Petit et lent.** 19 à 22 jetons par seconde pour 15 millions de paramètres, 13 pour 42 M ; un modèle qui prolonge un
  texte sans conversationner (TinyStories écrit des histoires d'enfants en anglais ; un modèle à vous écrit dans
  la langue de son corpus).
- **Un seul processeur sur la clé** : une génération à la fois, et plusieurs textes ensemble gagnent au mieux un
  facteur deux et demi.
- **Le contexte du réseau est fixe** (`--context`, 256 au plus en pratique) : le texte le plus long possible est
  borné, prompt compris. La mémoire reste compacte pour les têtes groupées, mais le pas de décodage n'a pas été
  écrit pour d'autres formes d'attention.
- **La demi-précision fait hésiter** : sur un prompt, le texte glouton peut s'écarter du modèle en flottant dès
  qu'un jeton est indécis (une fois sur six amorces pour le 15M, au 51ᵉ jeton).
- **Le rebranchement réel de la clé pendant qu'un serveur la sert** n'a pas été rejoué le 30 novembre : la reprise
  après la mort du moteur, oui.
- **Tout dépend de ce que fait l'ordinateur.** Les débits ci-dessus sont à machine au repos ; avec un
  entraînement de trente threads sur le même processeur, le pas monte de 38 à 50–60 ms, le prix fixe d'une
  inférence de 9 à 25 ms : le trajet de Docker Desktop se partage comme le reste.
