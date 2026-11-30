# Protocoles : USB, XLink, relais, échange avec le moteur

Ce document décrit les échanges dont ce paquet a besoin, tels qu'ils ont été établis dans
les sources d'OpenVINO 2020.3.2 et vérifiés sur le matériel (une clé Neural Compute Stick 1).
Tout est en *petit boutien*. Les fichiers qui les implémentent sont cités à chaque section ;
toute modification de l'un d'eux doit être reportée dans ce document.

## 1. La clé sur le bus USB

| État | Identifiant USB | Endpoints de masse |
|---|---|---|
| bootloader | `03e7:2150` (« Movidius MA2X5X ») | `0x01` en sortie, `0x81` en entrée |
| firmware | `03e7:f63b` (« Intel Corporation ») | `0x01`, `0x02`, `0x03` en sortie ; `0x81`, `0x82`, `0x83` en entrée |

- Dans les deux états, la clé porte des descripteurs WCID (descripteurs « Microsoft OS ») qui
  désignent le pilote générique **WinUSB** : Windows le charge tout seul, sans installation
  ni privilège. `ncs1/winusb.py` trouve l'interface par la classe d'interface WinUSB
  `{dee824ef-729b-4a0e-9c14-b7117d33a817}`, ou par la classe de périphérique USB
  `{a5dcbf10-6530-11d2-901f-00c04fb951ed}`.
- Deux excentricités du descripteur, que `ncs1 status` rapporte telles quelles : la version
  USB annoncée est nulle (`bcdUSB = 0x0000`), alors que la clé négocie le SuperSpeed ; et
  `bMaxPower` vaut 250, soit 2000 mA en unités de l'USB 3.
- Points constatés avec WinUSB sur cette clé (chacun a coûté des heures) :
  - le périphérique doit être ouvert avec `FILE_FLAG_OVERLAPPED` : `WinUsb_Initialize`
    refuse un descripteur synchrone (erreur 6) ;
  - l'identifiant de tuyau (*pipe id*) rendu par `WinUsb_QueryPipe` est l'**adresse de
    l'endpoint**, pas le rang du tuyau ;
  - `WinUsb_ControlTransfer` échoue sur cette clé (erreur 31) : seuls les descripteurs sont
    lus, par `WinUsb_GetDescriptor` ;
  - quand une lecture se termine dès l'appel, le nombre d'octets est dans l'argument ; quand
    elle se termine plus tard, il faut `GetOverlappedResult` ;
  - à la fermeture, les tuyaux sont annulés et l'on laisse jusqu'à 3 s aux transferts en
    cours pour finir.

## 2. Démarrage du firmware

Le bootloader attend le firmware `usb-ma2450.mvcmd` (1 795 780 octets) écrit **brut** sur
l'endpoint `0x01`, sans aucun échange préalable ni acquittement. La dernière écriture terminée,
la clé disparaît et réapparaît avec l'identifiant `03e7:f63b`.

C'est ce que fait le greffon Myriad à chaque session (à travers le relais et la passerelle,
par tranches de 262 144 octets), et ce que reproduit `ncs1.device.boot` directement depuis
Windows, par tranches de 1 Mo. Le firmware est livré dans `ncs1/firmware/` (pris dans
l'image officielle du moteur, empreinte dans le `README.md` de ce dossier) ; `ncs1 build` en
vérifie l'empreinte et l'extrait de l'image s'il manque (`ncs1/device.py`, `ensure_firmware`).

## 3. XLink : le dialogue avec le firmware

Un événement XLink est un en-tête de 84 octets écrite telle quelle sur le bus, suivie de
données seulement pour les écritures. Le format est celui du `xLinkEventHeader_t` des sources
d'OpenVINO :

```
<i32 identifiant><i32 type><64 octets : nom du flux><u32 identifiant du flux><u32 taille><u32 indicateurs>
```

`ncs1/xlink.py` n'implémente que les événements utiles en dehors du moteur :

| Type | Valeur | Effet |
|---|---|---|
| `PING_REQ` | 5 | sonde : le firmware répond `PING_RESP` (13) |
| `RESET_REQ` | 6 | la clé redémarre sur son bootloader ; elle s'acquitte par `RESET_RESP` (14) |

Deux détails : après une sonde, le firmware peut encore émettre une demande de flux
(*graphMonitor*), donc on lit jusqu'à l'accusé attendu ; et le redémarrage peut emporter
l'accusé de redémarrage. Le reste du dialogue — ouverture de flux, écriture et lecture des
données du graphe compilé, des entrées et des sorties — est assuré par la couche XLink du
moteur : ce paquet ne l'implémente pas, il le transporte.

## 4. Relais ↔ passerelle

Le relais (`ncs1/relay.py`, sous Windows) et la passerelle (`ncs1/docker/libusb_relay.c`,
dans le conteneur) échangent des trames sur TCP, sur la boucle locale de Windows. Le même
format est écrit deux fois, en Python et en C : toute modification de l'un doit être reportée
dans l'autre.

```
requête   : [u8 op][u32 taille][corps]        le corps commence toujours par l'identifiant de session (u64)
réponse   : [i32 statut][u32 taille][corps]   le statut est un code libusb (0 : succès, négatif : erreur)
```

| Opération | Valeur | Corps après la session | Réponse |
|---|---|---|---|
| `LIST` | 1 | — | `[u32 nombre]` puis une entrée par clé |
| `OPEN` | 2 | `<u16 vid><u16 pid><u16 taille>` + identifiant d'instance | `<u32 poignée>` |
| `CLOSE` | 3 | `<u32 poignée>` | — |
| `BULK_OUT` | 4 | `<u32 poignée><u8 endpoint><u32 délai><u32 longueur>` + données | `<u32 octets écrits>` |
| `BULK_IN` | 5 | `<u32 poignée><u8 endpoint><u32 délai><u32 longueur>` | `<u32 octets lus>` + données |
| `CONTROL` | 6 | `<u32 poignée>` + `<u8 type><u8 requête><u16 valeur><u16 index><u16 longueur>` | `<u16 taille>` + données |
| `ABORT` | 7 | `<u32 poignée><u8 endpoint>` | — |
| `PING` | 8 | — | `<u32 version du protocole>` |
| `ATTACH` | 9 | — | — |

- Les délais sont en millisecondes ; `0xFFFFFFFF` note « sans limite » (ce que libusb note 0).
  Le relais ne laisse jamais une écriture bloquée plus de 10 s.
- Une *entrée* de `LIST` décrit une clé : `<u16 vid><u16 pid><u16 révision><u8 bus><u8 adresse>
  <u8 nombre de ports>` + les ports, puis trois blocs `[u16 taille] + données` : l'identifiant
  d'instance Windows, le descripteur de périphérique, le descripteur de configuration.
- **Sessions.** La passerelle génère un identifiant de session par processus et ouvre une
  connexion de contrôle marquée `ATTACH` : quand cette connexion se ferme, le relais ferme
  tout ce que la session avait ouvert — un moteur qui s'arrête rend donc la clé. Chaque fil
  d'exécution de la passerelle a sa propre connexion, rouverte au besoin.
- **Transferts.** La passerelle découpe chaque transfert en requêtes de 262 144 octets
  au plus. En lecture, une réponse plus courte que la demande marque la fin du transfert
  (paquet court). Le compte d'octets de la réponse fait foi : un compte nul sur une écriture
  fait croire au moteur que la clé n'accepte plus rien (piège rencontré et corrigé).
- **Écritures acquittées d'avance.** Chaque aller-retour jusqu'au relais coûte environ une
  milliseconde (le trajet Windows ↔ conteneur de Docker Desktop), et une inférence en fait une
  vingtaine, écritures et lectures en alternance stricte. Une lecture ne peut pas être
  anticipée, elle dépend de la précédente ; une écriture le peut : le relais sert chaque
  connexion dans l'ordre, donc la passerelle déclare faite une petite écriture (64 Ko au plus)
  dès qu'elle est partie, et lit sa réponse juste avant celle de l'appel suivant. L'ordre sur
  le bus USB ne change pas ; une écriture qui échoue est rapportée à l'appel suivant. Les
  grosses écritures (le firmware, 256 Ko à la fois) restent synchrones. `NCSD_EARLY=0` dans le
  conteneur rend toutes les écritures synchrones, comme avant (`Engine(env={"NCSD_EARLY": "0"})`).
  Mesuré le 30 novembre 2026, sous charge : 2,5 ms de moins par inférence sur un réseau vide, 4 ms sur
  un pas de décodage.
- La passerelle n'implémente que les fonctions synchrones de libusb, tout ce dont le greffon
  se sert ; les autres rendent « non pris en charge ». Elle est chargée par `LD_PRELOAD`,
  trouve le relais par `NCSD_HOST` et `NCSD_PORT`, et journalise chaque transfert avec
  `NCSD_DEBUG=1`. Sa liste de périphériques se termine par un pointeur nul, comme libusb.

## 5. Client ↔ moteur

Le client (`ncs1/client.py`, sous Windows) parle au serveur (`ncs1/docker/ncs_server.py`,
dans le conteneur) par un canal TCP que Docker publie sur `127.0.0.1` uniquement (`docker run
-p 127.0.0.1::4999` : port hôte choisi au hasard, relu par `docker port`). Les entrées et
sorties standard de `docker run` ne sont pas utilisées : elles perdent des données par
intermittence sur certaines machines. Le serveur écoute *avant* d'initialiser le moteur, pour
qu'un client déjà arrivé attende au lieu d'échouer.

**Un moteur, un client.** Le conteneur sert un client, et s'arrête quand il part — même tué
net : le conteneur (`--rm`) disparaît et rend la clé, au lieu de rester là à attendre un
client qui ne reviendra pas. Avant de lancer un moteur, le client retire celui qui porterait
le même nom (un processus mort sans avoir rendu la clé).

Le format des messages est dans `ncs1/rpc.py`, commun aux deux côtés :

```
[u32 taille du json][json][u32 taille des tenseurs][tenseurs]

tenseurs : [u32 nombre] puis, pour chacun,
           [u16 taille du nom][nom][u8 type][u8 rang][rang × u32 dimensions][u32 taille des données][données]
```

| Opération | Paramètres (json) | Tenseurs en entrée | Renvoie |
|---|---|---|---|
| `hello` | — | — | version du moteur, périphériques |
| `devices` | — | — | périphériques et leurs caractéristiques |
| `load` | `device`, `precision`, `config`, `requests`, `key` | `xml`, `bin` du réseau | entrées et sorties du réseau, durée du chargement |
| `infer` | `key`, `request`, `wait`, `rows`, `keep` | les entrées du réseau | sorties, durée |
| `wait` | `key`, `request` | — | sorties, durée |
| `bench` | `key`, `runs`, `warmup`, `pipeline` | entrées, ou rien (aléatoires) | latences, débit |
| `ping` | — | ce qu'on veut | le nombre d'octets reçus : la mesure du trajet |
| `unload` | `key` | — | — |
| `shutdown` | — | — | — |

- Les entrées arrivent du client telles quelles (FP32 en général) ; le serveur les convertit dans la précision des
  blocs du réseau (FP16 sur la clé) et rend les sorties dans leur précision réelle.
- **Le serveur garde chaque entrée d'un réseau d'une inférence à la suivante** (son tampon).
  Une entrée peut être donnée en entier ; par une seule de ses lignes, `rows` :
  `{entrée : position}` (le long de l'axe 1, de la forme `[lot, 1, dernière dimension]`) ; ou
  pas du tout, si elle est dans `keep` : elle reste telle quelle. C'est la mémoire d'un modèle
  de langage (`ncs1.llm`) : le pas n'envoie que les clés et valeurs du jeton précédent, 7 Ko
  au lieu de 442 Ko par pas.
- Une erreur côté serveur part au client sous forme de texte, avec la trace dans le journal.
- `NCSD_TRACE=1` (posé par `-v`) journalise, à chaque inférence, le contenu des entrées et
  des sorties : c'est ce qui a permis de trouver l'erreur de demi-flottants (voir
  [`moteur-2020.3.md`](moteur-2020.3.md)).
- `NCSD_TIMING=1` journalise, à chaque inférence, d'où vient son temps : l'arrivée de la
  requête, la préparation des entrées, le lancement, le moteur, les sorties
  (`bench/transport.py`).

## 6. Où va le temps d'une inférence

Mesuré le 30 novembre 2026 (`bench/transport.py`, `bench/anatomy.py`), sur la clé et ce PC.

| | |
|---|---|
| Un aller-retour Windows → conteneur, à vide (`ping`) | 0,75 ms machine au repos ; de 1,1 à 2,5 ms quand trente threads occupent le processeur |
| Le même, avec une charge | +2,7 ms pour 442 Ko, +44 ms pour 7 Mo au repos (≈ 160 Mo/s) ; +90 ms pour 7 Mo sous charge (≈ 80 Mo/s) |
| Les octets du conteneur à la clé (par le relais et l'USB) | ≈ 150 Mo/s : 3 ms pour les 442 Ko d'un pas |
| Un réseau d'une seule couche, côté moteur | 8,0 ms au minimum, 9,3 en médiane, 12,7 au plus (machine au repos) ; de 12 à 25 ms sous charge : le prix fixe |
| Une inférence | une vingtaine d'allers-retours relais ↔ passerelle (10 lectures, 10 ou 11 écritures), en ping-pong strict |

Le prix fixe, c'est le protocole XLink : chaque aller-retour passe par le trajet Docker Desktop
(0,75 ms l'aller-retour au repos), et les lectures ne peuvent pas être anticipées. Ce n'est ni du calcul,
ni de l'USB. `bench/anatomy.py` donne le prix de chaque sorte de couche par ailleurs :
0,02 ms au plus pour une opération élémentaire sur `[1, 288]`, rien pour un remodelage,
0,08 ms pour un produit 288×288 — et 0,51 ms pour le même produit *par lots* (six têtes d'un
coup) : six fois plus, ce qui a fait réécrire la rotation de position du pas de décodage.

## 7. Sources

- Image Docker `openvino/ubuntu18_runtime:2020.3.2` : moteur, greffon Myriad, firmwares
  (`usb-ma2450.mvcmd` pour la clé, `usb-ma2x8x.mvcmd` pour la Neural Compute Stick 2).
- Sources d'OpenVINO, étiquette `2020.3.2`, sur `github.com/openvinotoolkit/openvino` :
  - `inference-engine/thirdparty/movidius/XLink/` : démarrage USB brut et en-têtes d'événements ;
  - `inference-engine/src/inference_engine/ie_ir_parser.cpp` : lecteur du format IR v10 ;
  - `inference-engine/src/vpu/graph_transformer/src/frontend/frontend.cpp` : types de couches
    acceptés par le greffon Myriad.
