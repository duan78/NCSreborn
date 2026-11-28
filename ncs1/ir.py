"""Ecriture d'un reseau au format IR v10 d'OpenVINO, dans le dialecte lu par le moteur 2020.3.

C'est le dialecte « nGraph » : chaque couche porte une version d'ensemble d'operations, les
poids sont des couches Const (et non des blocs de donnees dans la couche), les noms de
couches doivent etre uniques et le lecteur ignore les attributs qu'il ne connait pas.
"""

import os

import numpy as np

FLOAT16_MAX = "3.4028234663852886e+38"
OPSET = "opset1"  # le moteur ne connait que les ensembles 1 et 2
PRECISIONS = {"float16": "FP16", "int64": "I64", "int32": "I32", "uint8": "U8", "int8": "I8", "bool": "BOOL"}


def precision_of(array):
    """Precision IR d'un tableau numpy (les reels partent en FP16 : c'est celle de la cle)."""
    dtype = array.dtype
    if dtype.kind == "f":
        return "FP16"
    if dtype.kind == "b":
        return "BOOL"
    return PRECISIONS["%s%d" % ("int" if dtype.kind == "i" else "uint", dtype.itemsize * 8)]


def as_stored(array):
    """Tableau tel qu'il sera range dans le fichier de poids."""
    array = np.asarray(array)  # un scalaire reste de rang nul (ascontiguousarray le mettrait a 1)
    if array.dtype.kind == "f":
        array = array.astype(np.float16)
    return np.ascontiguousarray(array) if array.ndim else array


def clean(name):
    return "".join(ch if (ch.isalnum() or ch in "._-") and ch.isascii() else "_" for ch in str(name))[:180] or "x"


def csv(values):
    """Valeurs entieres en attribut IR : separees par des virgules."""
    return ",".join(str(int(v)) for v in values)


def _port(port_id, dims, precision, names=None):
    attributes = ' precision="%s"' % precision + (' names="%s"' % names if names else "")
    return '<port id="%d"%s>%s</port>' % (port_id, attributes, "".join("<dim>%d</dim>" % int(d) for d in dims))


class Network:
    """Un reseau IR en construction : couches, arcs et fichier de poids.

    Dans tout le module, une valeur est designee par le couple (couche, port de sortie).
    """

    def __init__(self, name="ncs1"):
        self.name = name
        self.layers, self.edges, self.blob, self.names = [], [], bytearray(), []  # noms des couches, par identifiant
        self.inputs, self.outputs = [], []  # [{"name", "shape", "precision"}]
        self._names = set()

    def unique(self, base):
        base = clean(base)
        name, suffix = base, 1
        while name in self._names:
            suffix += 1
            name = "%s_%d" % (base, suffix)
        self._names.add(name)
        return name

    def parameter(self, name, shape, precision="FP16"):
        """Entree du reseau ; renvoie (couche, port)."""
        shape = [int(d) for d in shape]
        self.inputs.append({"name": name, "shape": shape, "precision": precision})
        identifier = self.layer("Parameter", name, [], [(0, shape, precision)],
                                data={"element_type": "f16" if precision == "FP16" else precision.lower(),
                                      "shape": csv(shape)})
        return identifier, 0

    def constant(self, name, array):
        """Couche de constante ; renvoie (couche, port)."""
        array = as_stored(array)
        self.blob += b"\0" * (-len(self.blob) % 64)
        offset = len(self.blob)
        self.blob += array.tobytes()
        identifier = self.layer("Const", name, [], [(1, array.shape, precision_of(array))],
                                data={"offset": offset, "size": array.nbytes})
        return identifier, 1

    def layer(self, kind, name, inputs, outputs, data=None, version=OPSET):
        """Ajoute une couche et renvoie son identifiant.

        inputs : liste de (couche, port) ; outputs : liste de (port, forme, precision[, nom]).
        version : ensemble d'operations de la couche (opset1 ou opset2, les deux seuls lus ici).
        """
        identifier = len(self.layers)
        # Les ports d'entree sont numeros de 0 a n ; un arc porte l'identifiant du port de sortie
        # de sa source et le numero du port d'entree de sa destination.
        xml_inputs = "".join('<port id="%d"/>' % index for index in range(len(inputs)))
        xml_outputs = "".join(_port(output[0], output[1], output[2], output[3] if len(output) > 3 else None)
                              for output in outputs)
        attributes = "<data%s/>" % "".join(' %s="%s"' % item for item in sorted(data.items())) if data else ""
        label = self.unique(name)
        self.layers.append('<layer id="%d" name="%s" type="%s" version="%s">%s<input>%s</input><output>%s</output></layer>'
                           % (identifier, label, kind, version, attributes, xml_inputs, xml_outputs))
        self.names.append(label)
        self.edges.extend((source, port, identifier, index) for index, (source, port) in enumerate(inputs))
        return identifier

    def result(self, source, shape, name, precision="FP16"):
        """Sortie du reseau, alimentee par le couple (couche, port) `source`.

        Le moteur nomme cette sortie d'apres la couche qui l'alimente (son nom, nettoye des
        caracteres qu'il n'admet pas), jamais d'apres le tenseur : la sortie retient ce nom
        d'engine dans « engine ».
        """
        shape = [int(d) for d in shape]
        self.outputs.append({"name": name, "shape": shape, "precision": precision, "engine": self.names[source[0]]})
        identifier = len(self.layers)
        label = self.unique(name + "/result")
        self.layers.append('<layer id="%d" name="%s" type="Result" version="%s"><input>%s</input></layer>' % (
            identifier, label, OPSET, _port(0, shape, precision)))
        self.names.append(label)
        self.edges.append((source[0], source[1], identifier, 0))
        return identifier

    def xml(self):
        return ('<?xml version="1.0" ?>\n<net name="%s" version="10">\n\t<layers>\n\t\t%s\n\t</layers>\n\t<edges>\n'
                '\t\t%s\n\t</edges>\n</net>\n' % (
                    clean(self.name), "\n\t\t".join(self.layers),
                    "\n\t\t".join('<edge from-layer="%d" from-port="%d" to-layer="%d" to-port="%d"/>' % edge
                                 for edge in self.edges)))

    def save(self, directory):
        """Ecrit net.xml et net.bin dans le dossier ; renvoie son chemin."""
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, "net.xml"), "w", encoding="utf-8") as handle:
            handle.write(self.xml())
        with open(os.path.join(directory, "net.bin"), "wb") as handle:
            handle.write(bytes(self.blob))
        return directory
