"""Deux usages tout faits de la cle : detecter des objets (YOLO) et des visages (YuNet), sur des
images, une camera ou un fichier video.

Le gros du modele tourne sur la cle ; le decodage et la suppression des doublons, sur
l'ordinateur (voir vision.py). Demande opencv-python pour la camera et le dessin.
"""

import os
import shutil
import time

import numpy as np

from . import vision

CACHE = os.path.join(os.path.expanduser("~"), ".ncs1", "models")
COCO_LABELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "coco_classes.txt")
YUNET = os.path.join(CACHE, "face_detection_yunet_2023mar.onnx")
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"


def _labels(path):
    with open(path, encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def detector(size):
    """Modele de detection YOLOv8n (80 classes) en ONNX, avec sa suppression de doublons integree.

    L'export se fait a la demande par Ultralytics (poids sous licence AGPL-3.0) ; sans ce paquet,
    il faut donner un modele deja exporte avec nms=True.
    """
    path = os.path.join(CACHE, "yolov8n_%d.onnx" % size)
    if os.path.isfile(path):
        return path
    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("sans --model, la demonstration exporte YOLOv8n d'Ultralytics (poids sous licence "
                         "AGPL-3.0) : installer le paquet ultralytics, ou donner un modele .onnx exporte avec "
                         "nms=True.")
    os.makedirs(CACHE, exist_ok=True)
    previous = os.getcwd()
    try:
        os.chdir(CACHE)  # les poids se telechargent et l'export s'ecrit ici
        exported = YOLO("yolov8n.pt").export(format="onnx", imgsz=size, opset=12, nms=True, dynamic=False,
                                             simplify=False, verbose=False)
    finally:
        os.chdir(previous)
    shutil.move(exported, path)
    return path


def faces_model():
    """Le detecteur de visages YuNet d'OpenCV Zoo (232 Ko, licence MIT) ; le telecharge une fois."""
    if not os.path.isfile(YUNET):
        print("Telechargement de YuNet (OpenCV Zoo, licence MIT)...", flush=True)
        os.makedirs(CACHE, exist_ok=True)
        import urllib.request
        urllib.request.urlretrieve(YUNET_URL, YUNET + ".part")
        os.replace(YUNET + ".part", YUNET)
    return YUNET


class Detector:
    """Un detecteur sur la cle : prepare une image, decode les sorties, annote l'image.

    kind : « objets » (YOLO, entree carree) ou « visages » (YuNet, entree en largeur x hauteur,
    image brute completee par des zeros).
    """

    def __init__(self, kind, size):
        self.kind, self.size = kind, size
        self.labels = _labels(COCO_LABELS) if kind == "objets" else ()
        self.padded = None  # dimensions de l'image completee, pour le decodage de YuNet

    def prepare(self, frame):
        """Image BGR -> (entree du modele, de quoi revenir a l'image d'origine)."""
        import cv2
        if self.kind == "objets":
            canvas, scale, left, top = vision.letterbox(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), self.size, self.size)
            return canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0, (scale, left, top)
        width, height = self.size
        resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
        padded, padded_width, padded_height = vision.pad(resized)
        self.padded = (padded_width, padded_height)
        return np.ascontiguousarray(padded.transpose(2, 0, 1)[None].astype(np.float32)), (frame.shape[1] / width, frame.shape[0] / height)

    def decode(self, outputs, geometry):
        """Sorties du modele -> cadres dans les coordonnees de l'image d'origine."""
        if self.kind == "objets":
            boxes, scale, left, top = vision.detections(outputs), *geometry
            if len(boxes):
                boxes = boxes.copy()
                boxes[:, [0, 2]] = (boxes[:, [0, 2]] - left) / scale
                boxes[:, [1, 3]] = (boxes[:, [1, 3]] - top) / scale
            return boxes
        boxes = vision.yunet(outputs, self.padded)
        if len(boxes):
            boxes = boxes.copy()
            boxes[:, [0, 2]], boxes[:, 5::2] = boxes[:, [0, 2]] * geometry[0], boxes[:, 5::2] * geometry[0]
            boxes[:, [1, 3]], boxes[:, 6::2] = boxes[:, [1, 3]] * geometry[1], boxes[:, 6::2] * geometry[1]
        return boxes

    def annotate(self, model, frame):
        """Image annotee (BGR) et cadres."""
        import cv2
        source, geometry = self.prepare(frame)
        outputs, _ = model.infer({next(iter(model.inputs)): source})
        boxes = self.decode(outputs, geometry)
        canvas = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        vision.draw(canvas, boxes, self.labels, landmarks=self.kind == "visages")
        return cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), boxes

    def names(self, boxes):
        if self.kind == "objets":
            return ["%s %.0f %%" % (self.labels[int(b[5])] if int(b[5]) < len(self.labels) else "classe %d" % int(b[5]), 100 * b[4]) for b in boxes]
        return ["visage %.0f %% [%d, %d, %d, %d]" % (100 * b[4], b[0], b[1], b[2], b[3]) for b in boxes]


def _frames(source, limit):
    """Images d'un flux, en BGR : numero de camera ou fichier video."""
    import cv2
    capture = cv2.VideoCapture(source, cv2.CAP_DSHOW) if isinstance(source, int) else cv2.VideoCapture(source)
    if not capture.isOpened():
        raise SystemExit("flux impossible a ouvrir : %s" % source)
    try:
        count = 0
        while limit is None or count < limit:
            ok, frame = capture.read()
            if not ok:
                break
            yield frame
            count += 1
    finally:
        capture.release()


def run(model, detector, args):
    """Traite les images donnees, ou le flux ; annote, enregistre ou affiche, et resume."""
    import cv2
    if args.images:
        for path in args.images:
            frame = cv2.imread(path)
            if frame is None:
                raise SystemExit("image illisible : %s" % path)
            canvas, boxes = detector.annotate(model, frame)
            root, extension = os.path.splitext(path)
            target = os.path.join(args.out or os.path.dirname(path), os.path.basename(root) + "_detecte" + (extension or ".jpg"))
            if args.out:
                os.makedirs(args.out, exist_ok=True)
            cv2.imwrite(target, canvas)
            print("%s : %d detection(s) -> %s" % (path, len(boxes), target))
            for line in detector.names(boxes):
                print("   " + line)
            if args.show:
                cv2.imshow("ncs1", canvas)
                cv2.waitKey(0)
        if args.show:
            cv2.destroyAllWindows()
        return 0
    source = int(args.source) if args.source is not None and args.source.isdigit() else (args.source if args.source is not None else 0)
    writer, durations, counts = None, [], []
    for frame in _frames(source, args.frames):
        started = time.perf_counter()
        canvas, boxes = detector.annotate(model, frame)
        durations.append(time.perf_counter() - started)
        counts.append(len(boxes))
        recent = durations[-20:]
        cv2.putText(canvas, "%.1f img/s, %d detection(s)" % (len(recent) / sum(recent), len(boxes)), (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, "%.1f img/s, %d detection(s)" % (len(recent) / sum(recent), len(boxes)), (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        if args.save:
            if writer is None:
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 15, (canvas.shape[1], canvas.shape[0]))
            writer.write(canvas)
        if args.show:
            cv2.imshow("ncs1", canvas)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
    if writer is not None:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()
    if not durations:
        raise SystemExit("aucune image lue : --source attend un numero de camera ou un fichier video")
    print("%d image(s) : %.1f ms par image (%.1f img/s), %.1f detection(s) par image en moyenne%s" % (
        len(durations), 1000 * sum(durations) / len(durations), len(durations) / sum(durations),
        sum(counts) / len(counts), ", ecrites dans %s" % args.save if args.save else ""))
    return 0
