"""Ligne de commande du paquet :  python -m ncs1 COMMANDE ...

  status                      les cles branchees et leur etat
  devices                     ce que le moteur voit (lance Docker)
  build                       construit l'image Docker du moteur (une fois)
  inspect   MODELE.onnx       operations du modele, et celles que la cle refuse
  convert   MODELE.onnx       traduit le modele pour la cle
  check     MODELE.onnx       traduit, puis compare le moteur a onnxruntime
  bench     CIBLE             latence et debit (CIBLE : modele .onnx ou dossier traduit)
  run       CIBLE --input F   une entree (.npy), sorties dans des fichiers .npy
  classify  IMAGE [--model M]   demonstration : classe une photo avec un modele ImageNet
  detect    [IMAGE...]          demonstration : detecte des objets (YOLOv8n), sur des images ou un flux
  faces     [IMAGE...]          demonstration : detecte des visages (YuNet), sur des images ou un flux
  llm       [MODELE] [DEBUT]    demonstration : un modele de langage (llama2.c) ecrit la suite d'un texte

La conversion et la verification demandent le paquet onnx (et onnxruntime pour la
comparaison) ; le reste n'a besoin que de numpy et de Docker Desktop.
"""

import argparse
import logging
import os
import subprocess
import sys
import tempfile

import numpy as np

from . import device
from .client import ENGINE_IMAGE, Engine, EngineClosed

PACKAGE = os.path.dirname(os.path.abspath(__file__))
LABELS = os.path.join(PACKAGE, "data", "imagenet_classes.txt")
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def _prepare(args):
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(levelname)-7s %(name)s %(message)s")


def _start(args):
    try:
        return Engine(device=args.device, verbose=args.verbose)
    except EngineClosed as error:
        raise SystemExit("%s\nLe moteur se prepare une fois pour toutes :  python -m ncs1 build" % error)


def _shapes(args):
    """Formes d'entree demandees : {nom : forme}, une forme seule, ou rien."""
    wanted = getattr(args, "input_shape", None) or []
    if len(wanted) == 1 and "=" not in wanted[0]:
        return tuple(int(d) for d in wanted[0].lower().split("x"))
    return dict((item.split("=", 1)[0], tuple(int(d) for d in item.split("=", 1)[1].lower().split("x")))
                for item in wanted)


def _target(args, target):
    """Dossier du reseau IR : le dossier donne, ou la traduction du modele .onnx."""
    if target.lower().endswith(".onnx"):
        from . import convert
        converted = convert(target, args.output or os.path.splitext(target)[0], input_shapes=_shapes(args))
        print(converted)
        for warning in converted.warnings:
            print("AVERTISSEMENT : %s" % warning)
        return converted.directory
    return target


def command_status(args):
    _prepare(args)
    found = device.list()
    if not found:
        print("Aucune cle branchee.")
        return 1
    for item in found:
        info = device.describe(item["instance"])
        print("Cle en etat %s : %s (%s), USB %s, %s, %d mA sur le bus" % (
            info["state"], info["product"], info["vendor"], info["usb"], info["speed"], info["power_mA"]))
        print("  numero de serie %s ; %d endpoint(s) : %s" % (info["serial"], len(info["endpoints"]),
                                                             ", ".join(info["endpoints"])))
        if info["state"] == "firmware":
            print("  firmware en cours (un programme vient de la laisser ainsi) : la prochaine session du moteur "
                  "le remet d'elle-meme au bootloader, sinon python -m ncs1 reset.")
        if info["product"] is None:
            print("  la cle ne repond plus aux requetes de controle : debrancher et rebrancher.")
    return 0


def command_reset(args):
    _prepare(args)
    if not device.reset_to_bootloader():
        print("La cle n'est pas revenue en etat bootloader : debrancher et rebrancher.")
        return 1
    print("Cle en etat bootloader. Si le moteur echoue ensuite a la demarrer, debrancher et rebrancher la cle.")
    return 0


def command_devices(args):
    _prepare(args)
    with _start(args) as engine:
        info = engine.devices()
        print("Moteur %s ; peripheriques : %s" % (engine.build, ", ".join(info["devices"]) or "aucun"))
        for name, details in info["info"].items():
            print("  %s : %s" % (name, details.get("full_device_name") or details.get("build")))
            for key, value in sorted((details.get("config") or {}).items()):  # avec -v : les reglages du greffon
                if args.verbose:
                    print("      %s = %s" % (key, value))
    return 0 if "MYRIAD" in info["devices"] else 1


def command_build(args):
    print("Construction de l'image %s : le moteur OpenVINO 2020.3.2 est telecharge une fois." % ENGINE_IMAGE)
    if subprocess.call(["docker", "build", "-f", os.path.join(PACKAGE, "docker", "Dockerfile"), "-t", ENGINE_IMAGE,
                        PACKAGE]) != 0:
        raise SystemExit("La construction a echoue : Docker Desktop est-il lance, l'hote est-il joignable ?")
    try:
        print("Image construite. Firmware de la cle en place : %s." % device.ensure_firmware())
    except (OSError, subprocess.CalledProcessError) as error:
        # Rien de grave : seul le demarrage direct de la cle (ncs1.device.boot) lit ce fichier.
        print("Image construite, mais le firmware de la cle n'a pu etre extrait (%s).\n"
              "Le moteur utilise celui de son image ; seul ncs1.device.boot lit ce fichier." % error)
    return 0


def command_inspect(args):
    from . import inspect
    operations, unsupported = inspect(args.model)
    print("%d operations : %s" % (sum(operations.values()), ", ".join("%s x%d" % item for item in operations.items())))
    if unsupported:
        print("REFUSEES PAR LA CLE : %s (acceptees en fin de reseau, en post-traitement sur l'ordinateur)"
              % ", ".join(unsupported))
        return 1
    print("Tout est pris en charge.")
    return 0


def command_convert(args):
    from . import convert
    converted = convert(args.model, args.output or os.path.splitext(args.model)[0], input_shapes=_shapes(args))
    print(converted)
    print("Ecrit dans %s" % converted.directory)
    for warning in converted.warnings:
        print("AVERTISSEMENT : %s" % warning)
    return 0


def command_check(args):
    """Traduit le modele, puis compare une entree aleatoire entre le moteur et onnxruntime."""
    _prepare(args)
    try:
        import onnx
        import onnxruntime
    except ImportError:
        raise SystemExit("la verification demande les paquets onnx et onnxruntime.")
    if not args.model.lower().endswith(".onnx"):
        raise SystemExit("check attend un modele .onnx.")
    folder = _target(args, args.model)
    model = onnx.load(args.model)
    rng = np.random.default_rng(0)
    feeds = dict((item.name, rng.uniform(-2, 2, [d.dim_value for d in item.type.tensor_type.shape.dim]).astype(np.float32))
                 for item in model.graph.input)
    reference = onnxruntime.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, feeds)
    with _start(args) as engine:
        loaded = engine.load(folder)
        outputs, ms = loaded.infer(feeds)
    worst = 0.0
    print("Charge en %.0f ms ; inference en %.1f ms sur %s" % (loaded.load_ms, ms, args.device))
    for name, expected in zip([output.name for output in model.graph.output], reference):
        got = np.asarray(outputs[name], np.float64).ravel()
        expected_array = np.asarray(expected, np.float64).ravel()
        error = float(np.abs(got - expected_array).max()) / (float(np.abs(expected_array).max()) + 1e-9)
        cosine = float(got @ expected_array / (np.linalg.norm(got) * np.linalg.norm(expected_array) + 1e-12))
        worst = max(worst, error)
        print("%s : ecart max %.2f %% du maximum, cosinus %.5f" % (name, 100 * error, cosine))
    print("%s : ecart maximal de %.2f %%%s" % ("CONFORME" if worst < 0.05 else "ECART", 100 * worst,
          " (la cle calcule en FP16)" if args.device.upper().startswith("MYRIAD") else ""))
    return 0 if worst < 0.05 else 1


def command_bench(args):
    _prepare(args)
    folder = _target(args, args.target)
    with _start(args) as engine:
        loaded = engine.load(folder, requests=args.pipeline)
        result = loaded.bench(runs=args.runs, warmup=args.warmup, pipeline=args.pipeline)
    latency = result["latency_ms"]
    print("Charge en %.0f ms." % loaded.load_ms)
    print("%d inferences, pipeline de profondeur %d : latence moyenne %.2f ms (min %.2f, mediane %.2f, max %.2f), "
          "%.1f images par seconde." % (result["runs"], result["pipeline"], latency["mean"], latency["min"],
                                        latency["p50"], latency["max"], result["fps"]))
    return 0


def command_run(args):
    _prepare(args)
    folder = _target(args, args.target)
    with _start(args) as engine:
        loaded = engine.load(folder)
        feeds = {}
        for name in loaded.inputs:
            path = args.input if len(loaded.inputs) == 1 else "%s/%s.npy" % (args.input.rstrip("/\\"), name)
            feeds[name] = np.load(path)
        outputs, ms = loaded.infer(feeds)
    print("Inference en %.1f ms sur %s" % (ms, args.device))
    os.makedirs(args.out_dir, exist_ok=True)
    for name, array in outputs.items():
        path = os.path.join(args.out_dir, name.replace("/", "_") + ".npy")
        np.save(path, array)
        print("  %s %s -> %s" % (name, list(array.shape), path))
    return 0


def _imagenet_input(path, size):
    """Photo -> tenseur NCHW, prepare comme les modeles ImageNet de torchvision."""
    import cv2
    image = cv2.imread(path)
    if image is None:
        raise SystemExit("image illisible : %s" % path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    height, width = image.shape[:2]
    scale = size * 256 / 224 / min(height, width)  # cote court ramene a 256/224 de l'entree, puis recadrage centre
    image = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_LINEAR)
    top, left = (image.shape[0] - size) // 2, (image.shape[1] - size) // 2
    image = image[top:top + size, left:left + size]
    return ((image - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None].astype(np.float32)


def command_classify(args):
    _prepare(args)
    from . import convert
    model = _demo_model(args.model)
    converted = convert(model, args.output or os.path.splitext(model)[0])
    for warning in converted.warnings:
        print("AVERTISSEMENT : %s" % warning)
    ((name, shape),) = converted.inputs.items()
    with open(args.labels, encoding="utf-8") as handle:
        labels = [line.strip() for line in handle if line.strip()]
    with _start(args) as engine:
        loaded = engine.load(converted.directory)
        outputs, ms = loaded.infer({name: _imagenet_input(args.image, shape[2])})
    scores = np.asarray(next(iter(outputs.values())), np.float32).ravel()
    probabilities = np.exp(scores - scores.max())
    probabilities /= probabilities.sum()
    print("Inference en %.1f ms sur %s (%s, %d couches chargees en %.0f ms)" % (
        ms, args.device, os.path.basename(model), converted.layers, loaded.load_ms))
    for rank, index in enumerate(scores.argsort()[::-1][:5], 1):
        print("%d. %-28s %5.1f %%" % (rank, labels[index] if index < len(labels) else "classe %d" % index, 100 * probabilities[index]))
    return 0


DEMO_MODEL = "mobilenet_v3_small"
CACHE = os.path.join(os.path.expanduser("~"), ".ncs1", "models")


def _demo_model(name):
    """Modele ImageNet en ONNX. « auto » exporte MobileNet v3 small de torchvision (une fois)."""
    if name != "auto":
        return name
    try:
        import torch
        import torchvision
    except ImportError:
        raise SystemExit("sans --model, la demonstration exporte un modele de torchvision : "
                         "installer torch et torchvision, ou donner un modele .onnx.")
    path = os.path.join(CACHE, DEMO_MODEL + ".onnx")
    if not os.path.isfile(path):
        os.makedirs(CACHE, exist_ok=True)
        torch.hub.set_dir(os.path.join(CACHE, "torch"))
        network = getattr(torchvision.models, DEMO_MODEL)(weights="IMAGENET1K_V1").eval()
        torch.onnx.export(network, torch.zeros(1, 3, 224, 224), path + ".tmp", opset_version=13,
                          input_names=["input"], output_names=["logits"], do_constant_folding=True, dynamo=False)
        os.replace(path + ".tmp", path)
    return path


def command_selftest(args):
    _prepare(args)
    from .selftest import run
    return 1 if run(args.device, args.filter, args.verbose) else 0


def command_detect(args):
    _prepare(args)
    from . import apps, convert
    args.size = int(args.size)
    converted = convert(args.model or apps.detector(args.size), os.path.join(tempfile.mkdtemp(prefix="ncs1-detect-"), "net"))
    print(converted)
    with _start(args) as engine:
        loaded = engine.load(converted.directory)
        return apps.run(loaded, apps.Detector("objets", next(iter(converted.inputs.values()))[2]), args)


def command_faces(args):
    _prepare(args)
    from . import apps, convert
    width, height = (int(d) for d in args.size.lower().split("x"))
    converted = convert(args.model or apps.faces_model(), os.path.join(tempfile.mkdtemp(prefix="ncs1-faces-"), "net"),
                        input_shapes=(1, 3, height, width))
    print(converted)
    with _start(args) as engine:
        return apps.run(engine.load(converted.directory), apps.Detector("visages", (width, height)), args)


def _bilan_langage(modele):
    dernier = modele.last
    print("\n  [%d jetons en %.1f s : %.1f jetons/s, %.0f ms par pas cote moteur%s]" % (
        dernier["tokens"], dernier["seconds"], dernier["tok_s"], dernier["ms"],
        ", termine par le modele" if dernier["finished"] else ""), flush=True)


def command_llm(args):
    _prepare(args)
    from . import llm
    for flux in (sys.stdout, sys.stderr):
        flux.reconfigure(encoding="utf-8", errors="replace")     # le texte du modele peut avoir des accents
    cible = args.model
    if args.output:
        dossier = llm.export(cible, args.output, args.context)
    elif os.path.isdir(cible) and os.path.isfile(os.path.join(cible, "llm.json")):
        dossier = cible                                      # deja traduit : son llm.json dit le point de controle
    else:
        if cible == "tinystories15m":
            cible = llm.fetch(*llm.TINYSTORIES, os.path.join(CACHE, "stories15M.bin"))
        dossier = os.path.join(CACHE, "langage", "%s-%d" % (os.path.splitext(os.path.basename(cible))[0], args.context))
        if not os.path.isfile(os.path.join(dossier, "llm.json")):
            llm.export(cible, dossier, args.context)
    tokenizer = args.tokenizer or llm.fetch(*llm.TOKENIZER, os.path.join(CACHE, "tokenizer.bin"))

    def afficher(piece):
        print(piece, end="", flush=True)

    with _start(args) as engine:
        modele = llm.LLM(engine, dossier, tokenizer=tokenizer)
        print("# %s : %d couches, contexte de %d jetons, charge en %.1f s" % (
            os.path.basename(dossier), modele.cfg["n_layers"], modele.context, modele.model.load_ms / 1000), flush=True)
        if args.prompt:
            debut = " ".join(args.prompt).replace("\\n", "\n")         # \n dans un argument : un saut de ligne
            print(debut, end="", flush=True)
            modele.generate(debut, args.tokens, args.temperature, args.seed, stream=afficher)
            _bilan_langage(modele)
            return 0
        print("# tapez le debut d'un texte (une ligne vide sort ; \\n fait un saut de ligne) ; temperature %g, %d jetons au plus"
              % (args.temperature, args.tokens))
        while True:
            try:
                ligne = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not ligne:
                break
            ligne = ligne.replace("\\n", "\n")
            print(ligne, end="", flush=True)
            modele.generate(ligne, args.tokens, args.temperature, None if args.temperature > 0 else args.seed, stream=afficher)
            _bilan_langage(modele)
        return 0


COMMANDS = {"status": command_status, "reset": command_reset, "devices": command_devices, "build": command_build,
            "inspect": command_inspect, "convert": command_convert, "check": command_check, "bench": command_bench,
            "run": command_run, "classify": command_classify, "selftest": command_selftest,
            "detect": command_detect, "faces": command_faces, "llm": command_llm}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ncs1", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="cles branchees")
    sub.add_parser("reset", help="ramene la cle au bootloader")
    sub.add_parser("devices", help="peripheriques vus par le moteur")
    sub.add_parser("build", help="construit l'image Docker du moteur")
    for name, positional in (("inspect", "model"), ("convert", "model")):
        sub.add_parser(name, help="operations d'un modele" if name == "inspect" else "traduit un modele").add_argument(positional)
    sub.choices["convert"].add_argument("output", nargs="?", help="dossier du reseau traduit")
    sub.choices["convert"].add_argument("--input-shape", action="append", metavar="[NOM=]NxCxHxW",
                                        help="forme d'une entree a axes dynamiques (a repeter par entree)")
    for name, positional, help_text in (("check", "model", "traduit et compare a onnxruntime"),
                                        ("bench", "target", "latence et debit"), ("run", "target", "une inference")):
        command = sub.add_parser(name, help=help_text)
        command.add_argument(positional)
        command.add_argument("--output", help="dossier du reseau traduit (pour un modele .onnx)")
        command.add_argument("--input-shape", action="append", metavar="[NOM=]NxCxHxW",
                             help="forme d'une entree a axes dynamiques (a repeter par entree)")
    for option, default, help_text in (("--runs", 50, "nombre d'inferences mesurees"), ("--warmup", 10, "inferences d'echauffement"),
                                       ("--pipeline", 1, "inferences simultanees")):
        sub.choices["bench"].add_argument(option, type=int, default=default, help=help_text)
    sub.choices["run"].add_argument("--input", required=True, help="fichier .npy (ou dossier, une entree par fichier)")
    sub.choices["run"].add_argument("--out-dir", default="out", help="ou ecrire les sorties")
    classify = sub.add_parser("classify", help="classe une photo (demonstration)")
    classify.add_argument("image")
    classify.add_argument("--model", default="auto", help="modele .onnx de classification ImageNet "
                        "(defaut : MobileNet v3 small de torchvision, exporte une fois)")
    classify.add_argument("--output", help="dossier du reseau traduit")
    classify.add_argument("--labels", default=LABELS, help="noms des classes, un par ligne")
    for name, help_text, size, size_help in (
            ("detect", "detecte des objets (YOLOv8n, 80 classes) dans des images ou un flux", "224",
             "cote de l'entree du modele (defaut : 224 ; 320 est plus precis, plus lent)"),
            ("faces", "detecte des visages et leurs points (YuNet) dans des images ou un flux", "320x256",
             "largeurxhauteur de l'entree du modele (defaut : 320x256 ; 640x640 est le format d'origine)")):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("images", nargs="*", help="images a annoter ; sans elles, la camera")
        command.add_argument("--model", help="modele .onnx (YOLO exporte avec nms=True, ou YuNet)")
        command.add_argument("--source", help="numero de camera (0) ou fichier video, a la place de la camera")
        command.add_argument("--size", default=size, help=size_help)
        command.add_argument("--frames", type=int, help="nombre d'images du flux a traiter")
        command.add_argument("--save", help="ecrire les images annotees dans ce fichier video")
        command.add_argument("--out", help="dossier des images annotees (a cote des originales par defaut)")
        command.add_argument("--show", action="store_true", help="afficher les images dans une fenetre (Echap ferme)")
    sub.add_parser("selftest", help="batterie d'operations, onnxruntime contre le moteur").add_argument(
        "--filter", default="", help="ne lancer que les cas dont le nom contient ce texte")
    langage = sub.add_parser("llm", help="fait ecrire un modele de langage (point de controle llama2.c) sur la cle")
    langage.add_argument("model", nargs="?", default="tinystories15m",
                         help="point de controle llama2.c (stories15M.bin) ou dossier deja traduit ; par defaut, "
                              "TinyStories-15M, rapports une fois")
    langage.add_argument("prompt", nargs="*", help="le debut du texte ; rien pour une session")
    langage.add_argument("--tokenizer", help="tokenizer.bin de llama2.c (par defaut : rapports une fois)")
    langage.add_argument("--context", type=int, default=64, help="jetons de contexte du reseau traduit (defaut : 64 ; 256 au plus)")
    langage.add_argument("--tokens", type=int, default=80, help="le plus de jetons ecrits apres le debut")
    langage.add_argument("--temperature", type=float, default=0.0, help="0 : toujours la meme suite ; essayer 0.8")
    langage.add_argument("--seed", type=int, default=0, help="grain du tirage a temperature superieure a 0")
    langage.add_argument("--output", help="dossier du reseau traduit (traduit de nouveau)")
    for command in sub.choices.values():
        command.add_argument("-v", "--verbose", action="store_true", help="journal detaille")
        command.add_argument("--device", default="MYRIAD", choices=["MYRIAD", "CPU"], help="peripherique du moteur (defaut : la cle)")
    args = parser.parse_args(argv)
    return COMMANDS[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
