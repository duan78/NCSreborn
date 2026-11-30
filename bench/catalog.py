# -*- coding: utf-8 -*-
"""Les modeles de vision sur la cle, verifies contre onnxruntime et chronometres : douze reseaux ImageNet de
torchvision, YuNet (visages) et YOLOv8n (objets). Les tableaux du README viennent d'ici ; les journaux bruts
sont dans results/.

    python bench/catalog.py [--device MYRIAD|CPU|MOCK] [--images dossier] [--skip classification|visages|objets]

Les poids de torchvision se telechargent une fois dans ~/.ncs1/models (environ 430 Mo pour les douze), les
modeles y sont exportes en ONNX une fois. Chaque reseau est compare a onnxruntime sur un bruit (cosinus des
logits, ecart maximal) et sur les images du dossier (meme classe n°1) ; puis chronometre cote moteur.
"""
import argparse
import os
import pathlib
import shutil
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import onnx  # noqa: E402
import onnxruntime  # noqa: E402

from ncs1 import Engine  # noqa: E402
from ncs1 import apps, vision  # noqa: E402
from ncs1.cli import CACHE, _imagenet_input  # noqa: E402
from ncs1.onnx_to_ir import convert, fix_input_shapes  # noqa: E402

CLASSIFICATION = ["mobilenet_v3_small", "shufflenet_v2_x0_5", "mnasnet0_5", "squeezenet1_1", "mobilenet_v2",
                  "shufflenet_v2_x1_0", "efficientnet_b0", "resnet18", "googlenet", "resnet50", "densenet121", "inception_v3"]


def session_of(model):
    """onnxruntime sur un modele donne par son chemin, ses octets ou son objet."""
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    return onnxruntime.InferenceSession(model if isinstance(model, (str, bytes)) else model.SerializeToString(),
                                        sess_options=options, providers=["CPUExecutionProvider"])


def compare(got, expected):
    """(cosinus, ecart maximal relatif) de tenseurs de meme forme, aplatis."""
    a, b = np.asarray(got, np.float64).ravel(), np.asarray(expected, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)), float(np.abs(a - b).max() / (float(np.abs(b).max()) + 1e-9))


def export(name):
    """Un modele ImageNet de torchvision en ONNX (opset 13), une fois, dans le cache."""
    import warnings
    warnings.filterwarnings("ignore", category=DeprecationWarning)  # l'export historique de torch.onnx
    import torch
    import torchvision
    torch.set_num_threads(8)
    path = os.path.join(CACHE, "catalog", name + ".onnx")
    if not os.path.isfile(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.hub.set_dir(os.path.join(CACHE, "torch"))
        network = getattr(torchvision.models, name)(weights="IMAGENET1K_V1").eval()
        size = 299 if name == "inception_v3" else 224
        torch.onnx.export(network, torch.zeros(1, 3, size, size), path + ".tmp", opset_version=13, input_names=["input"],
                          output_names=["logits"], do_constant_folding=True, dynamo=False)
        os.replace(path + ".tmp", path)
    return path


def classification(engine, folder, images):
    print("\nClassification ImageNet (torchvision, poids IMAGENET1K_V1) : compare a onnxruntime sur un bruit et sur %d image(s) ; "
          "latence cote moteur, %d inferences" % (len(images), 30))
    print("%-20s %7s %6s %8s %8s  %-10s %8s %7s" % ("reseau", "Millions", "couches", "cosinus", "ecart", "classe n°1", "ms", "img/s"))
    rows, rng = [], np.random.default_rng(0)
    for name in CLASSIFICATION:
        path = export(name)
        model = onnx.load(path)
        size = model.graph.input[0].type.tensor_type.shape.dim[2].dim_value
        millions = sum(int(np.prod(t.dims)) for t in model.graph.initializer) / 1e6
        reference = session_of(model)
        noise = rng.uniform(-2, 2, (1, 3, size, size)).astype(np.float32)
        expected = reference.run(None, {"input": noise})[0]
        converted = convert(path, os.path.join(folder, name))
        loaded = engine.load(converted.directory)
        try:
            got = np.asarray(loaded.infer({"input": noise})[0]["logits"])
            cosine, error = compare(got, expected)
            classes = []
            for image in images:
                feed = _imagenet_input(str(image), size)
                classes.append("oui" if int(np.argmax(loaded.infer({"input": feed})[0]["logits"].ravel())) ==
                               int(np.argmax(reference.run(None, {"input": feed})[0])) else "NON")
            result = loaded.bench(runs=30, warmup=5)
        finally:
            loaded.unload()
        latency = result["latency_ms"]["mean"]
        rows.append((name, latency))
        print("%-20s %7.1f %6d %8.5f %7.2f %%  %-10s %8.1f %7.1f" % (
            name, millions, converted.layers, cosine, 100 * error, " ".join(classes) or "-", latency, 1000 / latency), flush=True)
    return rows


def detection(engine, folder, images, kind):
    """YuNet (« visages ») ou YOLOv8n (« objets ») : sorties brutes contre onnxruntime, detections decodees, latence."""
    visages = kind == "visages"
    if visages:
        cibles = [(320, 320), (480, 320), (640, 640)]
    else:
        cibles = [224, 320]
    print("\n%s, %d image(s) : sorties brutes contre onnxruntime, image par image (la sortie la moins conforme : son "
          "nom, son cosinus, le maximum absolu de la reference) ; detections decodees comme ncs1 le fait ; latence cote "
          "moteur, %d inferences" % (
              "Visages, YuNet (OpenCV Zoo)" if visages else "Objets, YOLOv8n (80 classes COCO)", len(images), 30))
    rows = []
    import cv2
    for cible in cibles:
        detector = apps.Detector("visages" if visages else "objets", cible)
        source = apps.faces_model() if visages else apps.detector(cible)
        converted = convert(source, os.path.join(folder, ("yunet-%dx%d" % cible) if visages else "yolo-%d" % cible),
                            input_shapes=(1, 3, cible[1], cible[0]) if visages else None)
        # la reference execute le modele d'origine, a la meme forme d'entree fixee que la conversion (YuNet est declare en 640x640)
        reference = session_of(fix_input_shapes(onnx.load(source), (1, 3, cible[1], cible[0])) if visages else source)
        entree = reference.get_inputs()[0].name
        loaded = engine.load(converted.directory)
        cosinus, comptes, memes, ecart = [], [], True, 0.0
        try:
            for image in images:
                feed, geometry = detector.prepare(cv2.imread(str(image)))
                attendu = dict(zip([o.name for o in reference.get_outputs()], reference.run(None, {entree: feed})))
                sorties, _ = loaded.infer({entree: feed})
                # la sortie la moins conforme de l'image, avec son nom et l'amplitude de la reference : un cosinus de
                # valeurs presque nulles (les scores d'une photo sans visage) ne dit rien
                pires = sorted((compare(sorties[key], attendu[key])[0], key, float(np.abs(attendu[key]).max())) for key in attendu)
                cosinus.append("%s %.4f (max %.3f)" % (pires[0][1], pires[0][0], pires[0][2]))
                trouves, references = detector.decode(sorties, geometry), detector.decode(attendu, geometry)
                comptes.append(len(trouves))
                if len(trouves) != len(references):
                    memes = False
                ecart = max(ecart, max((float(np.abs(a - b).max()) for a, b in zip(trouves, references)), default=0.0))
            result = loaded.bench(runs=30, warmup=5)
        finally:
            loaded.unload()
        latency = result["latency_ms"]["mean"]
        rows.append((cible, latency))
        print("%-14s %s" % (("YuNet %dx%d" % cible) if visages else ("YOLOv8n %d" % cible), " | ".join(cosinus)), flush=True)
        print("%-14s %s ; %.1f ms par inference, %.1f img/s" % (
            "", ("%s detections%s" % ("/".join(map(str, comptes)), ", memes cadres" if memes else ", cadres differents"))
            + (", ecart %.2f px" % ecart if ecart else ""), latency, 1000 / latency), flush=True)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="MYRIAD", choices=("MYRIAD", "CPU", "MOCK"))
    parser.add_argument("--images", default=str(HERE / "results" / "2026-11-30" / "images"), help="ou sont les photos d'essai")
    parser.add_argument("--skip", default="", help="classification, visages, objets : a separes par des virgules")
    args = parser.parse_args(argv)
    images = sorted(pathlib.Path(args.images).glob("*.jpg")) + sorted(pathlib.Path(args.images).glob("*.png"))
    if not images:
        raise SystemExit("aucune image dans %s" % args.images)
    folder = tempfile.mkdtemp(prefix="ncs1-catalog-")
    try:
        with Engine(device=args.device) as engine:
            print("Modeles de vision sur %s ; moteur %s ; %d image(s) d'essai : %s" % (
                args.device, engine.build, len(images), ", ".join(p.name for p in images)))
            skip = set(args.skip.split(","))
            if "classification" not in skip:
                classification(engine, folder, images)
            for kind in ("visages", "objets"):
                if kind not in skip:
                    detection(engine, folder, images, kind)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    main()
