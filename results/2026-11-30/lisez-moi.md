# Les mesures du 30 novembre 2026

Tout a été exécuté sur la clé, par ce dépôt, le 30 novembre 2026, sur un PC (Windows 11, Ryzen AI Max+ 395,
Docker Desktop 29.8.2). Chaque fichier est le journal brut d'un script de `bench/` ou d'une commande, tel qu'il
est sorti, précédé de sa ligne de commande et de son heure.

| Fichier | Ce que c'est | Machine |
|---|---|---|
| `selftest_cle.txt` | `ncs1 selftest --device MYRIAD` : les 70 cas (67 opérations et petits réseaux contre onnxruntime, dont 4 refus attendus ; 3 cas du réseau d'un pas de décodage contre une référence numpy), 0 échec. Repris à la fin de la séance, après que les modules de la clé ont cessé d'être chargés à l'importation | occupée |
| `setup_depuis_rien.txt` | `setup.cmd` dans une copie du dépôt, depuis rien : environnement créé, paquet installé (numpy 2.5.5), image construite, autotest sur la clé, 70 cas. Il date d'avant la correction du paquetage : ses trois avertissements « Package 'ncs1.data' is absent from the `packages` configuration » (aussi `docker` et `firmware`) ont disparu depuis, vérifié par la construction d'une roue (33 fichiers, données et firmware compris) et par une installation editable dans un environnement jetable | au repos |
| `selftest_cpu.txt` | le même autotest (70 cas) sur le processeur du moteur, sans la clé | occupée |
| `anatomie_cle.txt` | `bench/anatomy.py` : le prix fixe d'une inférence, et celui de chaque sorte de couche (la marge sur 50 répétitions, 100 inferences par réseau) | **au repos** |
| `trajet_cle.txt` | `bench/transport.py` : l'aller-retour Windows → moteur, le prix fixe, et la revue d'un pas de décodage (moteur, trajet, travail de l'ordinateur) | **au repos** |
| `trajet_cle_sous_charge.txt` | le même script pendant le second entraînement : ce que la charge de l'ordinateur fait au trajet | occupée |
| `catalogue_vision.txt` | `bench/catalog.py` : douze réseaux ImageNet de torchvision, YuNet et YOLOv8n, contre onnxruntime et chronométrés | occupée |
| `endurance.txt` | `bench/endurance.py` : 30 minutes en continu, YuNet et pas de décodage en alternance, un compte rendu toutes les 5 minutes | au repos les 5 premières minutes, occupée ensuite |
| `llm/verification_langage.txt` | `bench/llm_check.py` : TinyStories 15M, 260K et 42M contre le même réseau en flottant (jetons gloutons, perplexité, logits), débits par contexte et par nombre de textes | **au repos** |
| `llm/verification_serveur.txt`, `llm/serveur.log` | `bench/server_check.py` : l'API au format OpenAI, avec le client officiel `openai` ; et le journal du serveur pendant la vérification | occupée |
| `llm/verification_page.txt`, `llm/page.log` | `bench/web_check.py` : la page web ; et le journal du serveur de la page | occupée |
| `llm/exemple_terminal.txt` | `ncs1 llm "Once upon a time, there was a dragon"` : la sortie citée dans les README | au repos |
| `llm/lots_et_tetes_groupees.txt` | `ncs1 llm --variants` et `ncs1 llm tinystories260k` sur la clé, en début d'après-midi (avant les trois changements pour la vitesse) | occupée |
| `etat_de_la_cle_apres.txt` | `ncs1 status` après la dernière série, et les conteneurs restants (aucun) | — |
| `images/` | les trois photos d'essai du catalogue (les mêmes que celles de CoralTPU-Reborn) | — |

## Ce qui tournait en même temps sur la machine

Des travaux d'un autre projet (l'entraînement `train\qat.py` de CoralTPU-Reborn, entre autres) ont occupé le
processeur par intermittence : **de 14 h 35 à environ 15 h 27, puis de
15 h 37 31 à environ 16 h 30** (deux entraînements de trente threads), et encore après 16 h 35. L'unique
fenêtre calme a donc été 15 h 27–15 h 37 ; les trois journaux de référence (langage, anatomie, trajet) y ont été
pris. Ailleurs, les latences sont plus élevées et plus dispersées : le prix fixe d'une inférence passe de 9 ms
au repos à 25 ms sous charge, l'aller-retour Windows → moteur de 0,75 à 2,45 ms. La clé n'en est pas
responsable : c'est le trajet de Docker Desktop, qui se partage comme le reste.

## Comment lire deux de ces journaux

- **`endurance.txt`** : le débit baisse d'un tiers entre la première tranche (76 cycles) et les suivantes
  (52, 51, 53, 54) — à 15 h 37 31, quand le second entraînement a démarré. Et ses « img/s » et « /s » sont
  comptés sur le temps total de la tranche, où les deux réseaux alternent (un cycle = 20 inferences de YuNet,
  puis un contexte de 64 pas de décodage) : ils disent la part de chaque réseau, pas son débit seul — 76 cycles
  en 5 minutes, c'est 1 520 inferences de YuNet et 4 864 pas. Le script, depuis, chronomètre chaque réseau à
  part. Ce que ce journal établit : 6 740 inferences et 21 568 pas sans un écart aux sorties du début.
- **`catalogue_vision.txt`** : pour YuNet, la sortie la moins conforme de la photo du chat (aucun visage) est
  `obj_16`, avec un cosinus de 0,72 — sur un tenseur dont le maximum absolu vaut 0,000 : du bruit de
  demi-précision sur des scores nuls. Les cadres décodés sont les mêmes qu'onnxruntime, à 0,3 pixel près.
