# Le moteur OpenVINO 2020.3.2 : comportements, parades, vérification

Le moteur qui fait tourner la clé a cinq ans de plus que les outils actuels, et il a ses
habitudes. Ce document rassemble ce qui a été constaté dessus en écrivant ce paquet, ce que
le paquet en fait, et comment vérifier qu'une modification ne casse rien. Il s'adresse à
celui qui veut modifier le convertisseur ou le serveur.

## D'où vient le moteur

- **Image Docker** `openvino/ubuntu18_runtime:2020.3.2` (Docker Hub) : la dernière distribution
  officielle qui contient le greffon Myriad 2. Le moteur y est sous
  `/opt/intel/openvino_2020.3.355`, avec `libmyriadPlugin.so`, `libngraph.so`, les firmwares
  et une API Python 3.6 compilée (`ie_api.so`, sans source) qui demande
  `source /opt/intel/openvino/bin/setupvars.sh`.
- **Ce qui a disparu** : le NCSDK (son archive répond 403), les installateurs d'OpenVINO
  2020.3, et tout `openvino` de PyPI (le premier, 2021.2, ne connaît plus le Myriad 2). Le
  greffon MYRIAD a été retiré d'OpenVINO en 2023.0.
- `ncs1 build` ajoute à cette image la passerelle libusb et le serveur d'inférence
  (`ncs1/docker/Dockerfile`), compilés avec les en-têtes de la libusb embarquée dans le
  moteur, sans y être liés.

## Le format IR v10 attendu

Le lecteur d'IR de 2020.3 accepte le « dialecte nGraph » : chaque couche porte un ensemble
d'opérations (`version="opset1"`), les poids sont des couches `Const` à part entière, et non
des blocs de données dans la couche. `ncs1/ir.py` respecte ces règles :

- les noms de couches sont uniques ; les attributs inconnus du lecteur sont ignorés ;
- les ports d'entrée d'une couche sont numérotés de 0 à n, les ports de sortie portent des
  identifiants qui servent d'`from-port` dans les arcs ;
- les poids flottants sont rangés en FP16, alignés sur 64 octets, avec `offset` et `size` ;
- **les tenseurs de sortie portent le nom de leur couche** : la dernière couche d'un nœud
  n'a pas de suffixe, les intermédiaires en ont un ;
- le lecteur ignore le bourrage explicite d'une couche de type `Convolution` : le
  convertisseur émet toujours `GroupConvolution`, avec des poids
  `[groupes, sorties par groupe, entrées par groupe, kH, kW]`, qu'il honore.

## Ce que le moteur fait autrement, et les parades

| Constat (vérifié) | Parade dans ce paquet |
|---|---|
| L'API Python expose un bloc FP16 comme un tableau **int16** (les bits des demi-flottants, que son ancien Cython ne sait pas exposer). Convertir « dans le type du bloc » envoyait des zéros à la clé. | `ncs_server.py` convertit selon la précision déclarée par le réseau, puis présente les bits sous le type attendu (`as_blob`) ; les sorties sont relues en demi-flottants. |
| `ExecutableNetwork.create_infer_request` n'existe pas : on ne peut pas créer de requêtes. Le greffon Myriad n'en fait qu'une. | Le serveur prend celles que le greffon a faites. `requests` et `pipeline` plus grands que 1 sont acceptés, sans effet. |
| `get_metric("PERF_COUNT")` sur un réseau executable Myriad **tue le processus** ; `get_perf_counts()` ne rend aucune durée, même sur le processeur ; `VPU_PERF_REPORT` est refusé. | Aucune durée par couche n'est proposée : la fonction a été retirée plutôt que d'exister en trompe-l'œil. `bench` mesure la durée globale. |
| Le greffon Myriad se trompe sur une moyenne dont le bourrage compte dans la division (`exclude-pad=false`) dès que le pas dépasse 1 — et **corrompt la clé** : plus aucun réseau ne se charge ensuite (« Failed to allocate graph: NC_ERROR »). | `onnx_to_ir.py` émet toujours `exclude-pad=true`, puis corrige par une multiplication par la carte `[1, 1, H', W']` des rapports cases valides / cases comptées de chaque fenêtre. |
| La couche `Interpolate` place ses échantillons sur sa propre grille et arrondit le plus proche voisin à sa façon. | Un redimensionnement est séparable : la traduction substitue deux produits matriciels, un par axe, avec les poids exacts d'ONNX (`resize_matrix`, `nearest_matrix`). La couche native n'est gardée que lorsque le plus proche voisin va de soi. |
| La couche `LRN` ne normalise pas. | Refus explicite à la conversion. |
| Un réseau sans aucune couche réelle (qui ne fait que transmettre) est refusé (« !sortedLayers.empty() », « Unexpected network batch size : 0 »). | Rien à faire : c'est une limite du greffon, sans usage réel. |
| Le périphérique CPU n'accepte pas les entrées FP16 ; la clé, elle, travaille en FP16. | Les entrées et sorties sont FP16 sur la clé, FP32 ailleurs. |
| Les entrées et sorties standard de `docker run` perdent des données par intermittence. | Échange par un port TCP publié sur `127.0.0.1` ; le serveur écoute avant d'initialiser le moteur. |
| PyTorch et onnxruntime ne donnent pas la même valeur au `Resize` linéaire anticrénelé en rétrécissement. | Refus explicite, plutôt que de choisir un camp. |
| Une convolution 1×1 à très peu de canaux de sortie (les têtes de détection : 1, 4, 10 sorties) prend un chemin lent, et peut n'écrire qu'une partie de sa sortie : des NaN apparaissent, et le matériel en reste abîmé. | `onnx_to_ir.py` la remplace par un produit matriciel (aplatir, multiplier, remettre en forme) dès 16 sorties ou moins : même calcul, exact partout, et cinq fois plus vite sur YuNet. |
| La couche `Interpolate`, en plus proche voisin, ne retient l'échantillon d'ONNX que pour un agrandissement entier, ses deux axes à la fois : elle refuse un seul axe (« should be converted to Interp »), se trompe si un axe garde sa taille, et suit sa propre règle ailleurs. | Couche native dans ce seul cas ; ailleurs deux produits matriciels exacts (45 tailles vérifiées, sur la clé et sur le processeur). |
| Le moteur nomme une sortie d'après sa couche, nettoyée des caractères qu'il n'admet pas, jamais d'après son tenseur. | La conversion écrit la correspondance dans `model.json` ; le client renomme les sorties. |
| Après une session qui s'est mal passée, la clé peut rester en état firmware. | Toute session `Engine` la ramène d'elle-même au bootloader (redémarrage XLink) avant de démarrer ; `ncs1 reset` le fait à la main. |
| Une addition à une constante **nulle** est éliminée, et le réseau qui n'avait qu'elle est refusé (« !sortedLayers.empty() »). | Rien à faire. Pour sonder la clé avec un réseau presque vide, une constante non nulle (`bench/transport.py`). |
| Une **entrée de rang 2** remodelée en rang 3 est refusée : « AssertionFailed: output->usage() == DataUsage::Intermediate ». Le greffon tient la première dimension d'une entrée pour un lot ; le processeur du moteur accepte le réseau. | Le pas de décodage entre en `[1, 1, D]` (`ncs1.llm.step_model`). Un autotest qui passe sur CPU ne prouve rien : voir plus bas. |
| Un produit **par lots** à petit lot coûte six fois le même calcul en rang 2 : `[6, 1, 48]` par `[48, 48]`, 0,51 ms ; `[1, 288]` par `[288, 288]`, 0,08 ms (`bench/anatomy.py`). | La rotation de position du pas de décodage se fait par un produit ordinaire à poids constant, par blocs diagonaux : un pas gagne 5 ms. |
| Le conteneur restait vivant quand son client mourait sans avoir envoyé `shutdown`. | Un moteur, un client : le serveur s'arrête quand le client part, et le conteneur (`--rm`) rend la clé. |

Une observation faite un premier jour — « un bootloader obtenu par redémarrage XLink refuse
le firmware et la clé se bloque » — était fausse : c'était un compte d'octets nul, renvoyé par
la passerelle sur les écritures, qui faisait croire au moteur que la clé n'acceptait plus rien.

## Comment le convertisseur travaille

`ncs1/onnx_to_ir.py` parcourt le graphe ONNX en ordre topologique et traduit nœud par nœud.
Autour de cette boucle :

- **Ce que la clé refuse part sur l'ordinateur.** Les opérations sans traduction (et tout ce
  qui en dépend) sont d'emblée laissées à l'hôte ; une opération traduite mais refusée pour ses
  paramètres l'est à son tour, et la conversion recommence avec un nœud de plus. La coupure
  n'est acceptée que si la part de l'hôte pèse moins de 2 % des multiplications du modèle, et
  qu'il reste quelque chose à calculer sur la clé : un modèle refusé au cœur de son calcul
  reste refusé. Le reste du graphe est écrit tel quel dans `host.onnx`, avec les constantes
  évaluées (rendues à leur forme et à leur type d'origine) et les indications de formes, sans
  lesquelles l'inférencement d'onnxruntime s'égare.
- **Pliage des constantes** (`ncs1/onnx_fold.py`) : tout ce qui ne dépend que de constantes ou
  de formes — `Shape`, `Gather`, `Concat`, `Cast`, `Range`, `Slice`, `Transpose`, calculs
  sur les formes… — est évalué une fois, en numpy, avec repli sur onnxruntime. Les modèles
  exportés de PyTorch ou TensorFlow en ont des dizaines.
- **Fusions et absorptions**, faites à l'avance pour que la clé ne voie que des couches
  simples : une normalisation par lots est fondue dans les poids de la convolution qui la
  précède ; un bourrage de zéros avant une convolution ou un regroupement est absorbé dans
  ses marges ; des `Slice` égaux et adjacents deviennent un `Split` ; un `Slice` ou un
  `Gather` sur les canaux devient une convolution 1×1 d'identité ; `HardSigmoid` et
  `HardSwish` sont décomposés en multiplication, addition et bornage.
- **Refus explicites** plutôt que des résultats faux : `LRN`, les opérations propres aux
  transformeurs, les formes dynamiques, les déconvolutions, le `Resize` anticrénelé en
  rétrécissement, un `Split` en parts inégales. `ncs1 inspect` les annonce avant toute conversion.
- **`Split` selon la norme** (corrigé le 30 novembre) : l'axe est toujours un attribut ; les tailles des
  parts sont un attribut jusqu'à l'ensemble 12, une entrée facultative à partir de 13 (18 ajoute
  `num_outputs`). Le convertisseur prenait ces tailles pour l'axe à partir de 18, et ne les lisait
  pas de 13 à 17 — d'où des parts inégales acceptées comme égales.
- **numpy 2** (corrigé le 30 novembre) : il refuse `float()` et `int()` sur un tableau d'un élément,
  ce que faisaient quatre lectures de constantes scalaires (bornes de `Clip`, valeur d'un `Pad`,
  axe d'un `Split`). Toutes passent par `scalar()` ; l'autotest passe avec numpy 1.26 comme avec 2.5.
- **`device.onnx`** : à côté du réseau IR, la conversion écrit le graphe ONNX de ce que la clé
  calcule (les nœuds laissés à la clé, pris à leurs sorties là où la coupure les donne à
  l'ordinateur). C'est ce qu'exécute la clé simulée (`ncs1.mock`, `--device MOCK`,
  `NCS1_MOCK=1`) : onnxruntime le calcule en flottant, entrées et sorties en demi-précision.
  Le simulateur dit si un modèle passe et s'il est câblé juste, sans la clé ni Docker ; il ne
  dit ni s'il est exact sur la clé, ni à quelle vitesse.

## Vérifier une modification

```
ncs1 selftest --device MOCK       la conversion entière, sans la clé ni Docker (la clé simulée) — sous Linux comme sous Windows
ncs1 selftest --device CPU        rapide, sans la clé (Docker) : le processeur du moteur
ncs1 selftest --device MYRIAD     la vérité : sur la clé elle-même
```

**Les deux dernières sont nécessaires.** Le périphérique CPU du moteur accepte et calcule juste des
réseaux que le greffon Myriad calcule faux (la moyenne au bourrage compté et la convolution fine
en sont des exemples) — et il en accepte que le greffon refuse (une entrée de rang 2 remodelée en
rang 3) : un autotest qui passe sur CPU ne prouve rien pour la clé. Chaque cas de l'autotest
(`ncs1/selftest.py`, 70 cas) est un petit modèle ONNX d'une opération, comparé à onnxruntime ;
trois d'entre eux sont le réseau d'un pas de décodage (un texte, des têtes de mémoire groupées,
huit textes d'un pas), comparés à une référence écrite en numpy (`reference_step`) ; un cas attendu
comme refusé est compté en échec s'il est accepté.

Sans la clé, le reste se vérifie aussi (`bench/`) : le modèle de langage contre sa référence en
flottant (`llm_check.py --device MOCK`), le serveur au format OpenAI avec le client officiel
(`server_check.py --device MOCK`), la page web (`web_check.py`), YuNet contre onnxruntime
(`catalog.py --device MOCK --skip classification,objets`). C'est ce que lance la CI à chaque
poussée (`.github/workflows/ci.yml`), sous Linux et sous Windows ; sous Linux seulement, où
Docker est disponible, l'image se construit et le moteur réel passe l'autotest sur son processeur.

Sur la clé, les scripts de `bench/` donnent les chiffres du README, et leurs journaux sont dans
`results/` : `anatomy.py` (le prix de chaque sorte de couche), `transport.py` (où va le temps
d'une inférence), `llm_check.py` (qualité et débits du modèle de langage), `catalog.py` (douze
réseaux ImageNet, YuNet, YOLOv8n, contre onnxruntime et chronométrés), `endurance.py` (en continu),
`server_check.py` (jusqu'à la mort du moteur, et la reprise).

Pour situer une erreur dans un réseau réel, le découper : ne garder que les nœuds dont dépend
une sortie intermédiaire, convertir ce tronçon et le comparer à onnxruntime, puis reculer la
coupure jusqu'à la première sortie fausse. C'est ainsi qu'ont été trouvées les deux lignes
« moyenne » et « convolution fine » du tableau ci-dessus. Attention, un réseau fautif peut
laisser la clé abîmée (« Failed to allocate graph: NC_ERROR » pour les suivants) : chaque
essai repart d'une session `Engine` neuve.

Pour aller plus loin, les réseaux de torchvision se comparent bien à onnxruntime : exporter
en ONNX (opset 13, `dynamo=False`), puis `ncs1 check M.onnx` sur la clé.

## Où va le temps d'une inférence

Mesuré le 30 novembre 2026 (`bench/transport.py`, `bench/anatomy.py` ; le détail est dans
[`protocoles.md`](protocoles.md), section 6). Un pas de décodage de TinyStories-15M, côté moteur :

| | |
|---|---|
| Le prix fixe : une vingtaine d'allers-retours relais ↔ passerelle (le trajet Windows ↔ conteneur de Docker Desktop, 0,75 ms l'aller-retour) | 9 à 10 ms au repos, 12 à 25 sous charge |
| Le calcul de la clé, à partir du prix de chaque couche (`bench/anatomy.py`) | ≈ 10 ms |
| Les octets : 442 Ko à ≈ 150 Mo/s par l'USB | ≈ 3 ms |
| Le reste : le temps que la clé met à répondre aux événements du protocole et à rendre ses résultats | ≈ 15 ms |

Ce n'est donc pas « 0,12 ms par étage quel que soit son travail » : à ces tailles, une opération
élémentaire coûte 0,02 ms au plus et un remodelage rien ; ce qui coûte, ce sont les produits
(0,08 ms pour 288×288, 0,47 ms pour la paire 288→768→288 du réseau d'avance), les produits *par
lots* (six fois plus : 0,51 ms pour six têtes d'un coup), les convolutions depthwise (0,07 ms
contre 0,04 ms pour une convolution 3×3 dense de même taille à 8 canaux) — et surtout, pour un
petit réseau, le prix fixe. YuNet à 47 ms, c'est un cinquième de trajet Docker.

## Limites connues

- La clé calcule en FP16 : comptez jusqu'à 1 % d'écart sur les sorties d'un réseau profond.
- Chaque inférence paie le prix fixe du protocole (9 à 10 ms au repos, 12 à 25 sous charge) : un réseau petit
  ou rapide en est surtout fait. Les opérations élémentaires sont données ; les produits, surtout par lots,
  coûtent (voir ci-dessus et [`modeles.md`](modeles.md)).
- Une requête d'inférence à la fois ; la mémoire de la clé limite la taille des réseaux
  (ResNet-50 y tient, et le 42 M de paramètres de TinyStories-42M : 27 M de poids de couches).
- Non vérifié : les exécutions de plusieurs heures (voir `bench/endurance.py` et
  `results/`), d'autres ports ou concentrateurs USB, une autre machine.
- Le trajet Windows ↔ conteneur dépend de Docker Desktop (0,75 ms l'aller-retour ici au repos, jusqu'à 2,5 ms quand le processeur est occupé) : sur une
  autre machine, ou avec un autre mode de réseau de WSL 2, le prix fixe change.
