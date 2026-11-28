"""Post-traitements des modeles de detection, sur l'ordinateur.

La cle rend des tenseurs bruts (ou un modele coupe s'arrete avant sa fin) ; ces fonctions en
tirent des cadres. Elles n'ont besoin que de numpy.
"""

import numpy as np


def nms(boxes, scores, overlap=0.3):
    """Indices des cadres a garder, par score decroissant, apres suppression des doublons.

    boxes : [N, 4] en (x1, y1, x2, y2) ; deux cadres dont l'intersection sur l'union depasse
    `overlap` designent la meme cible : le moins bien note disparait.
    """
    boxes, scores = np.asarray(boxes, np.float64).reshape(-1, 4), np.asarray(scores, np.float64).ravel()
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        best, order = order[0], order[1:]
        keep.append(int(best))
        others = boxes[order]
        width = np.maximum(np.minimum(boxes[best, 2], others[:, 2]) - np.maximum(boxes[best, 0], others[:, 0]), 0)
        height = np.maximum(np.minimum(boxes[best, 3], others[:, 3]) - np.maximum(boxes[best, 1], others[:, 1]), 0)
        inter = width * height
        union = ((boxes[best, 2] - boxes[best, 0]) * (boxes[best, 3] - boxes[best, 1])
                 + (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1]) - inter)
        order = order[inter <= overlap * union]
    return keep


def pad(image, multiple=32):
    """Image (H, W, 3) completee a droite et en bas par des zeros jusqu'a un multiple de `multiple`.

    Renvoie (image, largeur, hauteur) de l'image completee. YuNet l'exige : son entree a des
    dimensions multiples de 32, et il attend l'image brute, en BGR de 0 a 255, sans normalisation.
    """
    import cv2
    width = -(-image.shape[1] // multiple) * multiple
    height = -(-image.shape[0] // multiple) * multiple
    return cv2.copyMakeBorder(image, 0, height - image.shape[0], 0, width - image.shape[1], cv2.BORDER_CONSTANT, value=(0, 0, 0)), width, height


def yunet(outputs, shape, score=0.6, overlap=0.3, top_k=5000):
    """Visages d'apres les sorties brutes de YuNet (OpenCV Zoo) : [F, 15].

    shape : (largeur, hauteur) de l'image completee donnee au modele. Chaque ligne : x1, y1, x2,
    y2, note, puis 5 points (x, y) : oeil droit, oeil gauche, nez, coins droit et gauche de la
    bouche. Decodage et suppression des doublons reprennent ceux de FaceDetectorYN d'OpenCV
    (modules/objdetect/src/face_detect.cpp), avec ses seuils par defaut.
    """
    faces = []
    for stride in (8, 16, 32):
        tag = "_%d" % stride
        cls = np.clip(outputs["cls" + tag][0, :, 0], 0, 1)
        obj = np.clip(outputs["obj" + tag][0, :, 0], 0, 1)
        box, kps = outputs["bbox" + tag][0], outputs["kps" + tag][0]
        notes = np.sqrt(cls * obj)
        rows, cols = np.divmod(np.arange(cls.shape[0]), shape[0] // stride)
        kept = notes >= score
        if not kept.any():
            continue
        box, kps, notes, cols, rows = box[kept], kps[kept], notes[kept], cols[kept], rows[kept]
        center_x, center_y = (cols + box[:, 0]) * stride, (rows + box[:, 1]) * stride
        width, height = np.exp(box[:, 2]) * stride, np.exp(box[:, 3]) * stride
        points = np.empty((len(notes), 10))
        points[:, 0::2] = (cols[:, None] + kps[:, 0::2]) * stride
        points[:, 1::2] = (rows[:, None] + kps[:, 1::2]) * stride
        faces.append(np.column_stack([center_x - width / 2, center_y - height / 2,
                                      center_x + width / 2, center_y + height / 2, notes, points]))
    if not faces:
        return np.zeros((0, 15), np.float32)
    faces = np.concatenate(faces)
    return faces[nms(faces[:, :4], faces[:, 4], overlap)][:top_k].astype(np.float32)


def detections(outputs):
    """Cadres d'apres les sorties d'un modele de detection exporte avec sa suppression de doublons
    (Ultralytics, `nms=True`) : [D, 6], une ligne par cadre : x1, y1, x2, y2, note, classe.

    Les deux formes d'export sont lues : un seul tenseur [1, N, 6], dont les lignes nulles
    comblent jusqu'a N, ou quatre tenseurs (num_dets, det_boxes, det_scores, det_classes).
    """
    if "num_dets" in outputs:
        count = int(np.asarray(outputs["num_dets"]).ravel()[0])
        if not count:
            return np.zeros((0, 6), np.float32)
        return np.column_stack([outputs["det_boxes"][0, :count], outputs["det_scores"][0, :count],
                                outputs["det_classes"][0, :count]]).astype(np.float32)
    rows = np.asarray(next(iter(outputs.values())), np.float32)
    rows = rows[0] if rows.ndim == 3 else rows
    rows = rows.reshape(-1, rows.shape[-1])
    return rows[rows[:, 4] > 0][:, :6].astype(np.float32)


def letterbox(image, width, height, color=(114, 114, 114)):
    """Image (H, W, 3), en RGB, mise aux dimensions demandees sans deformer : bandes grises.

    Renvoie (image, rapport, decalage x, decalage y) : un cadre de l'image de sortie se ramene a
    l'original par (x - decalage) / rapport.
    """
    import cv2
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(image, (int(round(image.shape[1] * scale)), int(round(image.shape[0] * scale))),
                         interpolation=cv2.INTER_LINEAR)
    canvas = np.empty((height, width, 3), np.uint8)
    canvas[:] = color
    left, top = (width - resized.shape[1]) // 2, (height - resized.shape[0]) // 2
    canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    return canvas, scale, left, top


def draw(image, boxes, labels=(), landmarks=False, color=(0, 255, 0)):
    """Trace des cadres sur une image RGB, et la renvoie.

    boxes : une ligne par cadre : x1, y1, x2, y2, note, puis soit l'indice de la classe (`labels`
    le nomme), soit, avec `landmarks`, des points (x, y) a marquer.
    """
    import cv2
    boxes = np.asarray(boxes, np.float64)
    if boxes.size == 0:
        return image
    for box in boxes.reshape(-1, boxes.shape[-1]):
        x1, y1, x2, y2 = (int(round(v)) for v in box[:4])
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        text = "%.0f %%" % (100 * box[4])
        if landmarks:
            for point in box[5:].reshape(-1, 2):
                cv2.circle(image, (int(round(point[0])), int(round(point[1]))), 2, (0, 0, 255), -1)
        elif len(box) > 5:
            index = int(box[5])
            text = "%s %s" % (labels[index] if index < len(labels) else "classe %d" % index, text)
        cv2.putText(image, text, (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return image
