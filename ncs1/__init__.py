"""ncs1 : utilisation de l'Intel Neural Compute Stick 1 (Myriad 2) sur Windows, en 2026.

La cle n'est plus supportee par Intel : le dernier moteur capable de la piloter est
OpenVINO 2020.3, qui n'existe plus que pour Linux. Ce paquet la remet en service avec ce
qui est encore disponible, et sans privilege administrateur :

  * winusb   : acces direct a la cle depuis Windows (elle s'annonce comme peripherique
               WinUSB, donc aucun pilote a installer) ;
  * relay    : expose la cle sur la boucle locale pour le moteur d'inference ;
  * client   : pilote le moteur dans un conteneur Docker et recupere les resultats ;
  * xlink    : dialogue direct avec le firmware (sonde, redemarrage) ;
  * device   : etat et caracteristiques de la cle, demarrage du firmware ;
  * convert  : traduit un modele ONNX actuel au format compris par cette generation de moteur ;
  * llm      : un modele de langage (point de controle llama2.c) ecrit du texte sur la cle,
               seul ou par lots, sous un guide de decodage ;
  * mock     : la cle simulee (onnxruntime), pour tout essayer sans la cle ni Docker ;
  * server   : un serveur au format OpenAI ;  web : une page dans le navigateur.

    from ncs1 import Engine, convert

    convert("resnet50.onnx", "resnet50")            # une fois par modele
    with Engine() as engine:                        # cle branchee, Docker Desktop lance
        model = engine.load("resnet50")
        outputs, ms = model.infer({"input": image})  # tableaux numpy en entree et en sortie

En ligne de commande :  python -m ncs1 --help      python -m ncs1 llm "Once upon a time"
                         python -m ncs1 serve      python -m ncs1 web

Sous Windows seulement : la cle elle-meme (ncs1.device, ncs1.xlink, le relais). Ailleurs, et sans la cle,
le paquet s'importe quand meme : Engine(device="MOCK") y simule la cle.
"""

import sys

if sys.platform == "win32":  # la cle se pilote par WinUSB : ses modules ne se chargent qu'ou elle existe
    from . import device, xlink  # noqa: F401  (imports explicites : interface publique)
from .client import Engine, EngineClosed, EngineError, Model  # noqa: F401

__version__ = "0.3.0"

__all__ = ["Engine", "EngineClosed", "EngineError", "Model", "device", "xlink", "convert", "inspect",
           "__version__"]

if sys.platform != "win32":
    def __getattr__(name):
        """Sous un autre système que Windows, ncs1.device s'importe quand meme (ensure_firmware y sert, et ses
        fonctions de la cle refusent nettement), ncs1.xlink non : le dire, plutot qu'echouer plus loin."""
        if name in ("device", "xlink"):
            import importlib
            try:
                return importlib.import_module("." + name, __name__)
            except (ImportError, OSError, ValueError) as error:
                raise ImportError("ncs1.%s n'existe que sous Windows (la cle s'y pilote par WinUSB) ; ailleurs, "
                                  "Engine(device=\"MOCK\") simule la cle (%s)" % (name, error)) from None
        raise AttributeError("le module 'ncs1' n'a pas d'attribut %r" % name)


def convert(model, directory=None, input_shapes=None, device_onnx="device.onnx"):
    """Traduit un modele ONNX (chemin, octets ou ModelProto) en reseau IR pour la cle.

    Ecrit net.xml et net.bin dans le dossier (par defaut : nom du modele) et renvoie
    la description du reseau obtenu. Demande le paquet onnx.

    input_shapes fixe la forme des entrees a axes dynamiques : {nom : forme}, ou la forme de
    la seule entree. Ce que la cle refuse en fin de reseau (recherche de maxima, suppression de
    doublons...) est ecrit a part, pour l'ordinateur (voir ncs1.onnx_to_ir). Le graphe de ce que
    la cle calcule est aussi ecrit (device.onnx par defaut) : c'est ce que la cle simulee execute.
    """
    from .onnx_to_ir import Converter, load
    return Converter(load(model), directory, input_shapes=input_shapes, device_onnx=device_onnx).run()


def inspect(model):
    """Operations d'un modele ONNX et, parmi elles, celles que la conversion refusera a premiere vue."""
    from .onnx_to_ir import inspect as _inspect
    return _inspect(model)
