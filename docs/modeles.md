# Des modèles utiles sur la clé

Ce que la clé sait faire tourner de vraiment utile en 2026, ce que ça donne sur le matériel, et
comment s'en servir. Tout ce qui est chiffré ici a été mesuré sur la clé, le 28 novembre 2026.

## Ce qui coûte sur cette clé

Mesuré bloc par bloc sur le matériel, à garder en tête avant de choisir un modèle :

- **Chaque étage coûte environ 0,12 ms**, quel que soit son travail : un biais, une fonction
  d'activation, une addition résiduelle. Un réseau est donc limité par son nombre de couches
  au moins autant que par ses calculs.
- **Les couches minces ne paient pas.** Une convolution « depthwise » (un canal à la fois)
  coûte 0,8 à 1,1 ms, autant qu'une convolution dense quatre fois plus grosse. Les réseaux à
  convolutions séparables (MobileNet et compagnie) sont donc bien moins efficaces ici que leur
  nombre d'opérations ne le laisse croire : ResNet-18 y traite dix fois plus de multiplications
  par seconde que MobileNet v3 small.
- **La haute résolution est chère** : la première couche de MobileNet, en 112×112, coûte à
  elle seule 3 ms.
- **Une convolution 1×1 qui sort très peu de canaux** (les têtes de détection : 1, 4, 10
  sorties) prend un chemin lent, et peut n'écrire qu'une partie de sa sortie. La conversion la
  remplace par un produit matriciel : YuNet y a gagné un facteur 5,5.

En pratique : peu de couches, denses, une résolution modérée. Et toujours essayer sur la clé :
le processeur du moteur accepte des réseaux que la clé calcule faux.

## Modèles mesurés sur la clé

| Modèle | Tâche | Licence des poids | Entrée | Sur la clé | Bout à bout | Conformité |
|---|---|---|---|---|---|---|
| YuNet (OpenCV Zoo) | visages et 5 points | MIT | 320×256 | 49 ms | 20,5 img/s | décodage identique à `FaceDetectorYN` d'OpenCV |
| YuNet | | | 320×320 | 47 ms | 21 img/s | idem |
| YuNet | | | 480×320 | 61 ms | 16 img/s | idem |
| YuNet | | | 640×640 | 138 ms | 7,2 img/s | idem |
| YOLOv8n (Ultralytics) | 80 classes COCO | AGPL-3.0 | 224×224 | 89 ms | 10,2 img/s | mêmes cadres et notes qu'onnxruntime |
| YOLOv8n | | | 320×320 | 135 ms | 7,4 img/s | idem |
| MobileNet v3 small | classification | BSD | 224×224 | 34 ms | 29 img/s | même classe qu'onnxruntime |
| LR-ASPP MobileNet v3 | segmentation | Apache-2.0 | 320×320 | 1454 ms | 0,7 img/s | même étiquette sur 98,8 % des pixels |

« Sur la clé » est le temps d'inférence mesuré côté moteur ; « bout à bout » comprend la
capture, le décodage sur l'ordinateur et le dessin, sur les images d'essai. Les réseaux de
classification mesurés sont dans le [README](../README.md#ce-qui-a-été-vérifié-sur-la-clé).

YOLOv8n en 224×224 perd un peu de précision par rapport à 320 (son étiquette pour le chien de
la photo d'essai devient « chat » ; onnxruntime fait pareil). La taille minimale d'un visage
détecté par YuNet n'a pas été mesurée.

## Deux commandes prêtes à l'emploi

```
ncs1 faces photo.jpg                      # visages et points, image annotée à côté
ncs1 detect photo.jpg --size 320          # objets, plus précis qu'en 224
ncs1 faces --source 0 --show              # la caméra, dans une fenêtre (Echap pour fermer)
ncs1 detect --source 0 --save sortie.mp4  # la caméra, annotée et enregistrée
ncs1 faces --source video.mp4 --frames 100
```

Sans `--show`, le mode flux se contente d'écrire le débit sur la console (et la vidéo si
`--save` est donné) : il fonctionne sans fenêtre, par exemple depuis une tâche planifiée.
`--source` accepte un numéro de caméra ou un fichier vidéo.

- `ncs1 faces` télécharge une fois YuNet depuis OpenCV Zoo (232 Ko) dans `~/.ncs1/models`.
- `ncs1 detect` exporte une fois YOLOv8n, ce qui demande le paquet `ultralytics`
  (`py -3.12 -m pip install ultralytics`). Les poids d'Ultralytics sont sous licence AGPL-3.0 :
  à vos yeux de juger ce que cela implique pour votre usage. Un modèle déjà exporté se donne
  avec `--model`.

Pour exporter YOLO vous-même (la suppression de doublons doit être dans le modèle) :

```
yolo export model=yolov8n.pt format=onnx imgsz=224 opset=12 nms=True
```

## Comment la clé y arrive

Trois mécanismes de la conversion rendent ces modèles utilisables tels quels :

- **Post-traitement sur l'ordinateur.** Une suppression de doublons (`NonMaxSuppression`),
  une recherche de maxima (`TopK`, `ArgMax`)… sont refusées par la clé. La conversion arrête le
  réseau à la première opération refusée, écrit le reste dans `host.onnx`, et l'exécute sur
  l'ordinateur avec onnxruntime. La clé renvoie les tenseurs intermédiaires ; `infer()` rend
  les sorties du modèle entier. La coupure n'est acceptée que si la part laissée à
  l'ordinateur est légère (au plus 2 % des multiplications) : un modèle refusé au cœur de son
  calcul reste refusé, il ne part pas en silence sur le processeur.
- **Forme d'entrée fixée.** Un modèle à axes dynamiques se convertit avec
  `--input-shape 1x3x320x256` (ou `convert(modele, input_shapes=...)`).
- **Décodage en numpy** pour les modèles qui rendent des tenseurs bruts : `ncs1.vision` décode
  YuNet comme `FaceDetectorYN` (comparé ligne à ligne), lit les deux formes d'export d'Ultralytics,
  et fournit la suppression de doublons, le letterbox et le dessin.

## Candidats repérés, non essayés

Repérés dans les sources officielles, avec seulement les opérations que la clé accepte. À
essayer dans cet ordre :

| Modèle | Tâche | Licence | Entrée | Où |
|---|---|---|---|---|
| Détection de paume (MediaPipe) | main | Apache-2.0 | 192×192 | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/palm_detection_mp_palmdet) |
| Points de la main (MediaPipe) | 21 points | Apache-2.0 | 224×224 | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/handpose_estimation_mphand) |
| Points du corps (MediaPipe) | 33 points | Apache-2.0 | 256×256 | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/pose_estimation_mppose) |
| PPHumanSeg | silhouette | Apache-2.0 | 192×192 | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/human_segmentation_pphumanseg) |
| Expressions du visage (MobileFaceNet) | 7 émotions | Apache-2.0 | 112×112 | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/facial_expression_recognition) |
| SFace | reconnaissance de visage | Apache-2.0 | 112×112 | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) |
| NanoDet-Plus-m | détection COCO | Apache-2.0 | 320, 416 | [NanoDet](https://github.com/RangiLyu/nanodet) |
| YOLOX-Nano, YOLOX-Tiny | détection COCO | Apache-2.0 | 416×416 | [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) |
| RTMPose-t | 17 points du corps | Apache-2.0 | 256×192 | [mmpose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) |

Deux réserves sur ces fichiers. Leur post-traitement n'est jamais dans le ONNX : il est écrit
en C++ dans OpenCV ou en Python dans les démonstrations, et demande un portage comme celui de
YuNet (ou une coupure vers `host.onnx` quand les opérations s'y prêtent). Et certains fichiers
de OpenCV Zoo (NanoDet, expressions du visage) listent leurs poids parmi les entrées du
graphe, qu'il faut en retirer avant conversion. Les modèles d'insightface (SCRFD, ArcFace) ne
sont pas listés : leur licence interdit tout usage commercial.

## Ce qui reste hors de portée

- Les transformeurs et tout ce qui demande de l'attention : refusés au cœur du réseau.
- Les réseaux à base de convolutions depthwise nombreuses restent lents, même s'ils sont
  justes (LR-ASPP : 1,45 s).
- YOLO26, dont l'export officiel contient `TopK`, `GatherElements` et `Mod` : non essayé ; sa
  fin de réseau pourrait passer en post-traitement sur l'ordinateur.
