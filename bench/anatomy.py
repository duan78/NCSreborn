# -*- coding: utf-8 -*-
"""Ce que la cle depense, couche par couche : un reseau presque vide, puis d'autres ou la meme operation revient
50 fois de suite. Ce que cinquante repetitions ajoutent au presque vide, divise par 49, est le prix d'une couche.

    python bench/anatomy.py [--device MYRIAD|CPU|MOCK] [--repetitions 50] [--runs 30]

Le reseau presque vide dit le prix fixe d'une inference : le protocole XLink (une vingtaine d'allers-retours USB,
chacun par le relais sur Windows) et les octets. Les operations sont celles du pas de decodage d'un modele de
langage (ncs1.llm.step_model), a leurs vraies tailles : c'est ce qui decide de l'allègement d'un reseau.
"""
import argparse
import itertools
import os
import pathlib
import shutil
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import onnx  # noqa: E402
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from ncs1 import Engine  # noqa: E402
from ncs1.onnx_to_ir import convert  # noqa: E402


def chain(kind, repeat, **params):
    """Un modele ou `kind` se repete `repeat` fois en chaine (chaque sortie alimente la suivante), a valeurs bornees."""
    nodes, initializers, counter = [], [], itertools.count()

    def const(array, name=None):
        name = name or "c%d" % next(counter)
        initializers.append(numpy_helper.from_array(np.ascontiguousarray(array), name))
        return name

    def op(type_, inputs, output=None, **attrs):
        name = output or "%s_%d" % (type_.lower(), next(counter))
        nodes.append(helper.make_node(type_, inputs, [name], name=name, **attrs))
        return name

    shape = (1, 288)
    if kind == "ajout":
        block = lambda x, _: op("Add", [x, const(np.full((1, 288), 0.001, np.float32))])
    elif kind == "multiplication":
        block = lambda x, _: op("Mul", [x, const(np.full((1, 288), 0.999, np.float32))])
    elif kind == "division":
        block = lambda x, _: op("Div", [x, const(np.full((1, 288), 1.001, np.float32))])
    elif kind == "racine":
        block = lambda x, _: op("Sqrt", [x])
    elif kind == "sigmoid":
        block = lambda x, _: op("Sigmoid", [x])
    elif kind == "matmul 288x288":
        block = lambda x, _: op("MatMul", [x, const(np.eye(288, dtype=np.float32) * 0.999)])
    elif kind == "matmul 288x768 et retour (2 couches)":
        def block(x, _):  # une couche cachee et son retour : 288 -> 768 -> 288, de poids les deux moities de l'identite
            forward = np.zeros((288, 768), np.float32)
            forward[np.arange(288), np.arange(288)] = 0.999
            back = np.zeros((768, 288), np.float32)
            back[np.arange(288), np.arange(288)] = 1.0
            return op("MatMul", [op("MatMul", [x, const(forward)]), const(back)])
    elif kind == "remodelage 1x1x288 -> 6x1x48 -> 1x1x288, puis ajout (4 couches)":
        shape = (1, 1, 288)  # comme l'entree du pas de decodage : une entree de rang 2 remodelee en rang 3 est refusee par le greffon

        def block(x, _):  # deux remodelages et un ajout de zero par bloc : un reseau de purs remodelages est refuse par le greffon
            back = op("Reshape", [op("Reshape", [x, const(np.array([6, 1, 48], np.int64))]), const(np.array([1, 1, 288], np.int64))])
            return op("Add", [back, const(np.zeros((1, 1, 288), np.float32))])
    elif kind == "attention : concat, transpose, produit, softmax, concat, produit":
        shape = (6, 1, 48)
        keys, values = const(np.zeros((6, 64, 48), np.float32), "K"), const(np.zeros((6, 64, 48), np.float32), "V")

        def block(x, i):  # six couches : le coeur de l'attention d'une couche, sans echelle ni masque
            scores = op("MatMul", [x, op("Transpose", [op("Concat", [keys, x], axis=1)], perm=[0, 2, 1])])
            return op("MatMul", [op("Softmax", [scores], axis=-1), op("Concat", [values, x], axis=1)])
    elif kind == "produit par lots 6x[1,48]x[48,48] (rotation d'une position, 2 remodelages compris)":
        shape = (6, 1, 48)
        block = lambda x, _: op("MatMul", [x, const(np.eye(48, dtype=np.float32) * 0.999)])
    elif kind == "norme rms (6 couches)":
        def block(x, _):
            carre = op("Mul", [x, x])
            moyenne = op("ReduceMean", [carre], axes=[-1], keepdims=1)
            racine = op("Sqrt", [op("Add", [moyenne, const(np.float32(1e-5))])])
            return op("Mul", [op("Div", [x, racine]), const(np.ones((1, 288), np.float32))])
    elif kind == "convolution 3x3, 8 canaux, 32x32":
        shape = (1, 8, 32, 32)
        weights = np.zeros((8, 8, 3, 3), np.float32)
        weights[np.arange(8), np.arange(8), 1, 1] = 0.99
        block = lambda x, _: op("Conv", [x, const(weights, "w")], kernel_shape=[3, 3], pads=[1, 1, 1, 1])
    elif kind == "convolution depthwise 3x3, 8 canaux, 32x32":
        shape = (1, 8, 32, 32)
        weights = np.zeros((8, 1, 3, 3), np.float32)
        weights[np.arange(8), 0, 1, 1] = 0.99
        block = lambda x, _: op("Conv", [x, const(weights, "w")], kernel_shape=[3, 3], pads=[1, 1, 1, 1], group=8)
    elif kind == "convolution 1x1, 8 canaux, 32x32":
        shape = (1, 8, 32, 32)
        block = lambda x, _: op("Conv", [x, const(np.eye(8, dtype=np.float32).reshape(8, 8, 1, 1) * 0.999, "w")], kernel_shape=[1, 1])
    else:
        raise ValueError(kind)
    x = "x"
    for i in range(max(repeat, 1)):
        x = block(x, i)
    graph = helper.make_graph(nodes, "anatomie_%s_%d" % (kind.replace(" ", "_").replace(":", ""), repeat),
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, list(shape))],
                              [helper.make_tensor_value_info(x, TensorProto.FLOAT, None)], initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="ncs1-anatomy")
    model.ir_version = 8
    return model, np.random.default_rng(0).uniform(0.5, 1.0, shape).astype(np.float32)


KINDS = ["ajout", "multiplication", "division", "racine", "sigmoid", "matmul 288x288", "matmul 288x768 et retour (2 couches)",
         "remodelage 1x1x288 -> 6x1x48 -> 1x1x288, puis ajout (4 couches)", "norme rms (6 couches)",
         "attention : concat, transpose, produit, softmax, concat, produit",
         "produit par lots 6x[1,48]x[48,48] (rotation d'une position, 2 remodelages compris)",
         "convolution 1x1, 8 canaux, 32x32", "convolution depthwise 3x3, 8 canaux, 32x32", "convolution 3x3, 8 canaux, 32x32"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="MYRIAD", choices=("MYRIAD", "CPU", "MOCK"))
    parser.add_argument("--repetitions", type=int, default=50)
    parser.add_argument("--runs", type=int, default=60)
    args = parser.parse_args(argv)
    folder = tempfile.mkdtemp(prefix="ncs1-anatomy-")
    try:
        with Engine(device=args.device) as engine:
            print("Moteur %s ; %d repetitions ; %d inferences mesurees par reseau" % (engine.build, args.repetitions, args.runs))
            print("%-70s %11s %9s %9s %11s" % ("operation (en chaine, a valeurs bornees)", "couches IR", "1 fois", "N fois", "par bloc"))
            rows = []
            for kind in KINDS:
                mesures = []
                for repeat in (1, args.repetitions):
                    model, feeds = chain(kind, repeat)
                    converted = convert(model, os.path.join(folder, "%s-%d" % (KINDS.index(kind), repeat)))
                    loaded = engine.load(converted.directory, key="a%d-%d" % (KINDS.index(kind), repeat))
                    result = loaded.bench(runs=args.runs, warmup=5)
                    loaded.unload()
                    mesures.append((result["latency_ms"]["mean"], converted.layers))
                (one, layers_one), (many, layers_many) = mesures
                per_block = (many - one) / (args.repetitions - 1)
                rows.append((kind, layers_many - layers_one + 1, one, many, per_block))
                print("%-70s %11d %7.1f ms %7.1f ms %8.3f ms" % (kind, layers_many - layers_one + 1, one, many, per_block), flush=True)
            print("\nLe premier reseau, une seule fois : %.1f ms, dont un bloc %.3f ms. Le reste, environ %.1f ms, est le prix fixe "
                  "d'une inference : le protocole (une vingtaine d'allers-retours USB, par le relais) et les octets." % (
                      rows[0][2], rows[0][4], rows[0][2] - rows[0][4]))
    finally:
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    main()
