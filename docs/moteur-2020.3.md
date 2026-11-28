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
  rétrécissement. `ncs1 inspect` les annonce avant toute conversion.

## Vérifier une modification

```
ncs1 selftest --device CPU      # rapide, sans la clé
ncs1 selftest --device MYRIAD   # la vérité : sur la clé elle-même
```

**Les deux sont nécessaires.** Le périphérique CPU du moteur accepte et calcule juste des
réseaux que le greffon Myriad calcule faux (la moyenne au bourrage compté et la convolution fine
en sont des exemples) : un autotest qui passe sur CPU ne prouve rien pour la clé. Chaque cas de
l'autotest (`ncs1/selftest.py`) est un petit modèle ONNX d'une opération, comparé à
onnxruntime ; un cas attendu comme refusé est compté en échec s'il est accepté.

Pour situer une erreur dans un réseau réel, le découper : ne garder que les nœuds dont dépend
une sortie intermédiaire, convertir ce tronçon et le comparer à onnxruntime, puis reculer la
coupure jusqu'à la première sortie fausse. C'est ainsi qu'ont été trouvées les deux lignes
« moyenne » et « convolution fine » du tableau ci-dessus. Attention, un réseau fautif peut
laisser la clé abîmée (« Failed to allocate graph: NC_ERROR » pour les suivants) : chaque
essai repart d'une session `Engine` neuve.

Pour aller plus loin, les réseaux de torchvision se comparent bien à onnxruntime : exporter
en ONNX (opset 13, `dynamo=False`), puis `ncs1 check M.onnx` sur la clé.

## Limites connues

- La clé calcule en FP16 : comptez jusqu'à 1 % d'écart sur les sorties d'un réseau profond.
- Chaque étage coûte environ 0,12 ms quel que soit son travail, et une convolution
  « depthwise » autant qu'une convolution dense quatre fois plus grosse : la clé est limitée
  par son nombre de couches au moins autant que par ses calculs (voir
  [`modeles.md`](modeles.md)).
- Une requête d'inférence à la fois ; la mémoire de la clé limite la taille des réseaux
  (ResNet-50 y tient, rien de plus gros n'a été essayé).
- Non vérifié : les exécutions de plusieurs heures, d'autres ports ou concentrateurs USB,
  une autre machine.
