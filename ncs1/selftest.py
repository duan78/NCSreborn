"""Autotest du convertisseur et du moteur : petits modeles ONNX d'une operation chacun,
onnxruntime contre le moteur, puis le reseau d'un pas de decodage contre une reference numpy.
Demandent les paquets onnx et onnxruntime.

    python -m ncs1 selftest --device MYRIAD     (la verite : sur la cle elle-même)
    python -m ncs1 selftest --device CPU        (le processeur du moteur, sans la cle : Docker)
    python -m ncs1 selftest --device MOCK       (la cle simulee : ni cle ni Docker)
    python -m ncs1 selftest conv                (restreint aux cas contenant « conv »)

Chaque cas est annonce exact (accord avec onnxruntime au FP16 pres) ou « non pris en charge »
(refus attendu).
"""

import collections
import shutil
import sys
import tempfile
import traceback

import numpy as np
import onnx
import onnxruntime
from onnx import TensorProto, helper, numpy_helper

from . import Engine
from .onnx_to_ir import Unsupported, convert as convert_model

OPSET = 15  # HardSwish (14), Resize par tailles (13), Split sans attribut num_outputs (18)
OPSET_ANTIALIAS = 18  # attribut antialias de Resize
APPROXIMATE = set()  # repères des cas d'écart attendu, signalé à la conversion (aucun aujourd'hui)
REFUSED = {"lrn", "resize_antialias", "erf_middle", "split_inegal"}  # opérations déclarées non prises en charge
CASES = []
OUTPUT_TYPES = {"classe": TensorProto.INT64, "rangs": TensorProto.INT64}  # sorties entieres des cas de post-traitement


def case(name, opset=OPSET):
    def register(builder):
        builder.opset = opset
        CASES.append((name, builder))
        return builder
    return register


def tensor(name, array):
    data = np.ascontiguousarray(array)
    return numpy_helper.from_array(data.astype(np.float32) if data.dtype.kind == "f" else data, name)


def node(op, inputs, outputs, **attrs):
    return helper.make_node(op, inputs, outputs if isinstance(outputs, list) else [outputs], **attrs)


def image(shape=(1, 3, 8, 8)):
    return np.random.default_rng(1).uniform(-1, 1, shape).astype(np.float32)


@case("conv_same")
def _():
    return [node("Conv", ["x", "w", "b"], ["y"], kernel_shape=[3, 3], auto_pad="SAME_UPPER")], \
        [tensor("w", image((4, 3, 3, 3))), tensor("b", image((4,)))], {"x": image()}


@case("conv_same_lower_even")
def _():
    return [node("Conv", ["x", "w"], ["y"], kernel_shape=[4, 4], strides=[2, 2], auto_pad="SAME_LOWER")], \
        [tensor("w", image((4, 3, 4, 4)))], {"x": image()}


@case("conv_stride_pad")
def _():
    return [node("Conv", ["x", "w"], ["y"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1])], \
        [tensor("w", image((4, 3, 3, 3)))], {"x": image()}


@case("conv_dilated")
def _():
    return [node("Conv", ["x", "w", "b"], ["y"], kernel_shape=[3, 3], dilations=[2, 2], pads=[2, 2, 2, 2])], \
        [tensor("w", image((4, 3, 3, 3))), tensor("b", image((4,)))], {"x": image()}


@case("conv_depthwise")
def _():
    return [node("Conv", ["x", "w"], ["y"], kernel_shape=[5, 5], pads=[2, 2, 2, 2], group=3)], \
        [tensor("w", image((3, 1, 5, 5)))], {"x": image()}


@case("conv_groups")
def _():
    return [node("Conv", ["x", "w"], ["y"], kernel_shape=[3, 3], group=2)], \
        [tensor("w", image((4, 2, 3, 3)))], {"x": image((1, 4, 8, 8))}


@case("conv_batchnorm")
def _():
    return [node("Conv", ["x", "w"], ["c"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
            node("BatchNormalization", ["c", "s", "b", "m", "v"], ["y"], epsilon=1e-5)], \
        [tensor("w", image((4, 3, 3, 3))), tensor("s", image((4,))), tensor("b", image((4,))),
         tensor("m", image((4,))), tensor("v", np.random.default_rng(2).uniform(0.5, 1.5, 4))], {"x": image()}


@case("conv_after_pad")
def _():
    return [node("Pad", ["x", "p"], ["padded"]), node("Conv", ["padded", "w"], ["y"], kernel_shape=[3, 3])], \
        [tensor("p", np.array([0, 0, 1, 1, 0, 0, 1, 1], np.int64)), tensor("w", image((4, 3, 3, 3)))], {"x": image()}


@case("maxpool")
def _():
    return [node("MaxPool", ["x"], ["y"], kernel_shape=[2, 2], strides=[2, 2])], [], {"x": image()}


@case("maxpool_ceil")
def _():
    return [node("MaxPool", ["x"], ["y"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1], ceil_mode=1)], [], \
        {"x": image((1, 3, 7, 7))}


@case("avgpool")
def _():
    return [node("AveragePool", ["x"], ["y"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1])], [], {"x": image()}


@case("avgpool_count")
def _():
    return [node("AveragePool", ["x"], ["y"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1], count_include_pad=1)], [], \
        {"x": image()}


@case("avgpool_ceil")
def _():
    return [node("AveragePool", ["x"], ["y"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1], ceil_mode=1)], [], \
        {"x": image()}


@case("avgpool_ceil_count")
def _():
    return [node("AveragePool", ["x"], ["y"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1], ceil_mode=1,
                 count_include_pad=1)], [], {"x": image()}


@case("global_average_pool")
def _():
    return [node("GlobalAveragePool", ["x"], ["y"])], [], {"x": image()}


@case("global_max_pool")
def _():
    return [node("GlobalMaxPool", ["x"], ["y"])], [], {"x": image()}


@case("relu")
def _():
    return [node("Relu", ["x"], ["y"])], [], {"x": image()}


@case("leakyrelu")
def _():
    return [node("LeakyRelu", ["x"], ["y"], alpha=0.1)], [], {"x": image()}


@case("clip")
def _():
    return [node("Clip", ["x", "lo", "hi"], ["y"])], [tensor("lo", np.float32(0)), tensor("hi", np.float32(0.5))], {"x": image()}


@case("hardsigmoid")
def _():
    return [node("HardSigmoid", ["x"], ["y"], alpha=0.2, beta=0.5)], [], {"x": image() * 3}


@case("hardswish")
def _():
    return [node("HardSwish", ["x"], ["y"])], [], {"x": image() * 3}


@case("sigmoid")
def _():
    return [node("Sigmoid", ["x"], ["y"])], [], {"x": image()}


@case("tanh")
def _():
    return [node("Tanh", ["x"], ["y"])], [], {"x": image()}


@case("elu")
def _():
    return [node("Elu", ["x"], ["y"], alpha=1.3)], [], {"x": image()}


@case("add_const")
def _():
    return [node("Add", ["x", "c"], ["y"])], [tensor("c", image((1, 3, 1, 1)))], {"x": image()}


@case("add_scalar")
def _():
    return [node("Add", ["x", "c"], ["y"])], [tensor("c", np.float32(0.25))], {"x": image()}


@case("add_two")
def _():
    return [node("Add", ["x", "z"], ["y"])], [], {"x": image(), "z": image((1, 3, 1, 1))}


@case("sub_mul_div")
def _():
    return [node("Mul", ["x", "c"], ["m"]), node("Sub", ["m", "x"], ["s"]), node("Div", ["s", "d"], ["y"])], \
        [tensor("c", np.random.default_rng(3).uniform(0.5, 2, (1, 3, 1, 1))),
         tensor("d", np.random.default_rng(4).uniform(0.5, 2, (1, 3, 1, 1)))], {"x": image()}


@case("gemm")
def _():
    return [node("Gemm", ["x", "w", "b"], ["y"])], [tensor("w", image((8, 4))), tensor("b", image((4,)))], {"x": image((1, 8))}


@case("gemm_transposed")
def _():
    return [node("Gemm", ["x", "w", "b"], ["y"], transB=1, alpha=1.5, beta=2.0)], \
        [tensor("w", image((4, 8))), tensor("b", image((1, 4)))], {"x": image((2, 8))}


@case("flatten_gemm")
def _():
    return [node("Flatten", ["x"], ["f"]), node("Gemm", ["f", "w", "b"], ["y"])], \
        [tensor("w", image((48, 5))), tensor("b", image((5,)))], {"x": image((1, 3, 4, 4))}


@case("matmul")
def _():
    return [node("MatMul", ["x", "w"], ["y"])], [tensor("w", image((8, 4)))], {"x": image((3, 8))}


@case("matmul_batch_computed")
def _():
    # l'attention d'un transformeur : deux tenseurs calcules, par lots [B, N, K] par [B, K, M]
    return [node("MatMul", ["q", "k"], ["s"])], [], {"q": image((6, 16, 48)), "k": image((6, 48, 16))}


@case("matmul_attention")
def _():
    # scores d'attention : la transposition d'un tenseur calcule, puis le produit
    return [node("Transpose", ["k"], ["kt"], perm=[0, 2, 1]), node("MatMul", ["q", "kt"], ["s"])], [], \
        {"q": image((6, 16, 48)), "k": image((6, 16, 48))}


@case("softmax_rang3")
def _():
    return [node("Softmax", ["s"], ["p"], axis=-1)], [], {"s": image((6, 16, 16))}


@case("reshape_dynamic")
def _():
    return [node("Shape", ["x"], ["s"]), node("Gather", ["s", "i0"], ["n"], axis=0), node("Gather", ["s", "i1"], ["c"], axis=0),
            node("Concat", ["n", "c", "minus", "k"], ["shape"], axis=0), node("Reshape", ["x", "shape"], ["y"])], \
        [tensor("i0", np.array([0], np.int64)), tensor("i1", np.array([1], np.int64)),
         tensor("minus", np.array([-1], np.int64)), tensor("k", np.array([16], np.int64))], {"x": image((1, 3, 4, 4))}


@case("transpose")
def _():
    return [node("Transpose", ["x"], ["y"], perm=[0, 2, 3, 1])], [], {"x": image()}


@case("concat")
def _():
    return [node("Concat", ["x", "z"], ["y"], axis=1)], [], {"x": image(), "z": image((1, 2, 8, 8))}


@case("softmax")
def _():
    return [node("Softmax", ["x"], ["y"], axis=-1)], [], {"x": image((2, 10))}


@case("upsample")
def _():
    return [node("Resize", ["x", "", "s"], ["y"], mode="nearest")], [tensor("s", np.array([1, 1, 2, 2], np.float32))], \
        {"x": image((1, 3, 5, 4))}


@case("resize_linear")
def _():
    return [node("Resize", ["x", "", "s"], ["y"], mode="linear", coordinate_transformation_mode="half_pixel")], \
        [tensor("s", np.array([1, 1, 2, 2], np.float32))], {"x": image((1, 3, 5, 4))}


@case("resize_linear_down")
def _():
    return [node("Resize", ["x", "roi", "", "sizes"], ["y"], mode="linear", coordinate_transformation_mode="half_pixel")], \
        [tensor("roi", np.array([0, 0, 0, 0, 1, 1, 1, 1], np.float32)), tensor("sizes", np.array([1, 3, 3, 5], np.int64))], {"x": image((1, 3, 5, 7))}


@case("resize_align_corners")
def _():
    return [node("Resize", ["x", "", "s"], ["y"], mode="linear", coordinate_transformation_mode="align_corners")], \
        [tensor("s", np.array([1, 1, 1.5, 0.75], np.float32))], {"x": image()}


@case("resize_pytorch_half_pixel")
def _():
    return [node("Resize", ["x", "", "s"], ["y"], mode="linear", coordinate_transformation_mode="pytorch_half_pixel")], \
        [tensor("s", np.array([1, 1, 1.5, 0.5], np.float32))], {"x": image()}


@case("resize_asymmetric")
def _():
    return [node("Resize", ["x", "", "s"], ["y"], mode="linear", coordinate_transformation_mode="asymmetric")], \
        [tensor("s", np.array([1, 1, 2, 0.75], np.float32))], {"x": image()}


@case("resize_nearest_fraction")
def _():
    return [node("Resize", ["x", "roi", "", "sizes"], ["y"], mode="nearest", coordinate_transformation_mode="half_pixel")], \
        [tensor("roi", np.array([0, 0, 0, 0, 1, 1, 1, 1], np.float32)), tensor("sizes", np.array([1, 3, 5, 13], np.int64))], {"x": image()}


@case("resize_nearest_tie")
def _():
    return [node("Resize", ["x", "", "s"], ["y"], mode="nearest", coordinate_transformation_mode="asymmetric",
                 nearest_mode="round_prefer_ceil")], [tensor("s", np.array([1, 1, 2, 2], np.float32))], {"x": image()}


@case("resize_nearest_floor")
def _():
    return [node("Resize", ["x", "roi", "", "sizes"], ["y"], mode="nearest", coordinate_transformation_mode="half_pixel",
                 nearest_mode="floor")], \
        [tensor("roi", np.array([0, 0, 0, 0, 1, 1, 1, 1], np.float32)), tensor("sizes", np.array([1, 3, 4, 4], np.int64))], \
        {"x": image()}


@case("resize_antialias", OPSET_ANTIALIAS)
def _():
    return [node("Resize", ["x", "roi", "", "sizes"], ["y"], mode="linear", coordinate_transformation_mode="half_pixel",
                 antialias=1)], \
        [tensor("roi", np.array([0, 0, 0, 0, 1, 1, 1, 1], np.float32)), tensor("sizes", np.array([1, 3, 4, 4], np.int64))], {"x": image()}


@case("host_argmax")
def _():
    return [node("Conv", ["x", "w", "b"], ["c"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]), node("Relu", ["c"], ["r"]),
            node("GlobalAveragePool", ["r"], ["p"]), node("Flatten", ["p"], ["f"], axis=1), node("Gemm", ["f", "w2"], ["s"]),
            node("ArgMax", ["s"], ["classe"], axis=1)],         [tensor("w", image((8, 3, 3, 3))), tensor("b", image((8,))), tensor("w2", image((8, 5)))], {"x": image()}


@case("host_two_outputs")
def _():
    return [node("Conv", ["x", "w", "b"], ["c"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]), node("Relu", ["c"], ["r"]),
            node("GlobalAveragePool", ["r"], ["p"]), node("Flatten", ["p"], ["f"], axis=1), node("Gemm", ["f", "w2"], ["s"]),
            node("TopK", ["s", "k"], ["valeurs", "rangs"], axis=1)],         [tensor("w", image((8, 3, 3, 3))), tensor("b", image((8,))), tensor("w2", image((8, 5))), tensor("k", np.array([2], np.int64))],         {"x": image()}


@case("erf_middle")
def _():
    return [node("Conv", ["x", "w", "b"], ["c"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]), node("Erf", ["c"], ["e"]),
            node("Conv", ["e", "w3", "b"], ["y"])],         [tensor("w", image((8, 3, 3, 3))), tensor("b", image((8,))), tensor("w3", image((8, 8, 1, 1)))], {"x": image()}


@case("reduce_mean")
def _():
    return [node("ReduceMean", ["x"], ["y"], axes=[2, 3], keepdims=0)], [], {"x": image()}


@case("reduce_max_kept")
def _():
    return [node("ReduceMax", ["x"], ["y"], axes=[1], keepdims=1)], [], {"x": image()}


@case("pad")
def _():
    return [node("Pad", ["x", "p"], ["y"])], [tensor("p", np.array([0, 0, 1, 1, 0, 0, 2, 2], np.int64))], {"x": image((1, 3, 5, 4))}


@case("split", 12)
def _():
    # ensemble 12 : l'axe et les tailles des parts sont des attributs
    return [node("Split", ["x"], ["a", "b"], axis=1)], [], {"x": image((1, 4, 6, 6))}


@case("split_tailles_entree", 13)
def _():
    # ensemble 13 et plus : les tailles des parts sont une entree (l'export de PyTorch la donne meme quand elles sont egales)
    return [node("Split", ["x", "s"], ["a", "b"], axis=1)], [tensor("s", np.array([2, 2], np.int64))], {"x": image((1, 4, 6, 6))}


@case("split_sans_tailles_18", 18)
def _():
    # ensemble 18 : sans les tailles, num_outputs dit le nombre de parts egales
    return [node("Split", ["x"], ["u", "v"], axis=1, num_outputs=2)], [], {"x": image((1, 4, 6, 6))}


@case("split_inegal", 13)
def _():
    # des parts inegales : refuse, plutot que de partager en parts egales
    return [node("Split", ["x", "s"], ["a", "b"], axis=1)], [tensor("s", np.array([1, 3], np.int64))], {"x": image((1, 4, 6, 6))}


@case("pad_valeur")
def _():
    # un bourrage d'une valeur non nulle, donnee par une constante : un scalaire sous forme de tableau d'un element
    return [node("Pad", ["x", "p", "v"], ["y"])], \
        [tensor("p", np.array([0, 0, 1, 1, 0, 0, 0, 0], np.int64)), tensor("v", np.array([2.5], np.float32))], {"x": image((1, 3, 5, 4))}


@case("pad_constante_plie")
def _():
    # un bourrage dont l'entree est une constante : evalue a la conversion (onnx_fold), valeur non nulle comprise
    return [node("Pad", ["c", "p", "v"], ["padded"]), node("Add", ["x", "padded"], ["y"])], \
        [tensor("c", image((1, 3, 6, 4))), tensor("p", np.array([0, 0, 0, 0, 0, 0, 0, 1], np.int64)),
         tensor("v", np.array([1.5], np.float32))], {"x": image((1, 3, 6, 5))}


@case("slice_channels")
def _():
    return [node("Slice", ["x", "start", "end", "axis"], ["y"])], \
        [tensor("start", np.array([1], np.int64)), tensor("end", np.array([3], np.int64)), tensor("axis", np.array([1], np.int64))], \
        {"x": image((1, 4, 6, 6))}


@case("slice_halves")
def _():
    return [node("Slice", ["x", "s0", "e0", "ax"], ["a"]), node("Slice", ["x", "s1", "e1", "ax"], ["b"]),
            node("Concat", ["a", "b"], ["y"], axis=2)], \
        [tensor("s0", np.array([0], np.int64)), tensor("e0", np.array([4], np.int64)), tensor("s1", np.array([4], np.int64)),
         tensor("e1", np.array([8], np.int64)), tensor("ax", np.array([2], np.int64))], {"x": image()}


@case("gather_channels")
def _():
    return [node("Gather", ["x", "index"], ["y"], axis=1)], [tensor("index", np.array([2, 0], np.int64))], {"x": image()}


@case("sum_mean")
def _():
    return [node("Sum", ["x", "z", "x"], ["s"]), node("Mean", ["x", "z"], ["y"])], [], {"x": image(), "z": image()}


@case("squeeze_unsqueeze")
def _():
    return [node("Squeeze", ["x", "ax"], ["s"]), node("Unsqueeze", ["s", "ax"], ["y"])], \
        [tensor("ax", np.array([3], np.int64))], {"x": image((1, 3, 6, 1))}


@case("lrn")
def _():
    return [node("LRN", ["x"], ["y"], size=5, alpha=1e-4, beta=0.75, bias=1e-4)], [], {"x": image()}


# *** le reseau d'un pas de decodage (ncs1.llm), contre une reference ecrite en numpy ***

STEPS = [("pas_un_texte", 1, 4), ("pas_tetes_groupees", 1, 2), ("pas_huit_textes", 8, 2)]
# (nom, textes par pas, tetes de memoire pour 4 de question) : ce que l'attention demande au greffon, en situation


def _rms(x, weight):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5) * weight


def _softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def reference_step(cfg, w, context, batch, feeds):
    """Un pas de decodage en numpy, en double : ce que llama2.c calcule (run.c) pour un jeton par texte, la
    memoire de chaque couche etant donnee. Ecrit a part du reseau ONNX (ncs1.llm.step_model), pour le verifier."""
    dim, heads, memory = cfg["dim"], cfg["n_heads"], cfg["n_kv_heads"]
    hd, repeat = dim // heads, heads // memory
    x = feeds["x"][0].astype(np.float64)                    # [B, dim]
    cos, sin = feeds["cos"][0, 0].astype(np.float64), feeds["sin"][0, 0].astype(np.float64)
    mask = feeds["masque"][0, 0].astype(np.float64)         # [T+1]

    def rope(v):                                            # v [N, hd] : les paires (2j, 2j+1), comme llama2.c
        tourne = np.stack([-v[:, 1::2], v[:, 0::2]], axis=-1).reshape(v.shape)
        return v * cos + tourne * sin

    out = {}
    for layer in range(cfg["n_layers"]):
        p = "layers.%d." % layer
        att, ffn = p + "attention.", p + "feed_forward."
        h = _rms(x, w[p + "attention_norm.weight"])
        q = rope((h @ w[att + "wq.weight"].T).reshape(batch * heads, hd)).reshape(batch * memory, repeat, hd)
        k = rope((h @ w[att + "wk.weight"].T).reshape(batch * memory, hd))
        v = (h @ w[att + "wv.weight"].T).reshape(batch * memory, hd)
        K = np.concatenate([feeds["K%d" % layer].astype(np.float64), k[:, None]], axis=1)  # [B*Hm, T+1, hd]
        V = np.concatenate([feeds["V%d" % layer].astype(np.float64), v[:, None]], axis=1)
        scores = q @ K.transpose(0, 2, 1) / np.sqrt(hd) + mask                  # [B*Hm, r, T+1]
        a = (_softmax(scores) @ V).reshape(batch, dim)
        x = x + a @ w[att + "wo.weight"].T
        h = _rms(x, w[p + "ffn_norm.weight"])
        porte = h @ w[ffn + "w1.weight"].T
        x = x + (porte / (1.0 + np.exp(-porte)) * (h @ w[ffn + "w3.weight"].T)) @ w[ffn + "w2.weight"].T
        out["k%d" % layer], out["v%d" % layer] = k[:, None], v[:, None]
    out["h"] = x[None]
    return out


def step_network(memory):
    """Un petit transformeur aleatoire, a `memory` tetes de memoire pour 4 de question : (configuration, poids par
    nom llama2.c, contexte)."""
    cfg = dict(dim=16, hidden_dim=32, n_layers=2, n_heads=4, n_kv_heads=memory, vocab_size=64, max_context=16)
    rng, w = np.random.default_rng(5), {}
    for layer in range(cfg["n_layers"]):
        p = "layers.%d." % layer
        w[p + "attention_norm.weight"], w[p + "ffn_norm.weight"] = np.ones(16, np.float32), np.ones(16, np.float32)
        for name, rows in (("wq", 16), ("wk", memory * 4), ("wv", memory * 4), ("wo", 16)):
            w[p + "attention." + name + ".weight"] = (rng.standard_normal((rows, 16)) / 4).astype(np.float32)
        for name in ("w1", "w3"):
            w[p + "feed_forward." + name + ".weight"] = (rng.standard_normal((32, 16)) / 4).astype(np.float32)
        w[p + "feed_forward.w2.weight"] = (rng.standard_normal((16, 32)) / 6).astype(np.float32)
    return cfg, w, 8


def step_feeds(cfg, context, batch):
    """Les entrees du pas, comme LLM.step les donne : un jeton par texte, la position, la memoire, un masque qui
    ferme la moitie du contexte."""
    hd, rows = cfg["dim"] // cfg["n_heads"], batch * cfg["n_kv_heads"]
    rng = np.random.default_rng(6)
    feeds = dict(x=rng.uniform(-1, 1, (1, batch, cfg["dim"])).astype(np.float32),
                 cos=rng.uniform(-1, 1, (1, 1, hd)).astype(np.float32), sin=rng.uniform(-1, 1, (1, 1, hd)).astype(np.float32))
    feeds["masque"] = np.zeros((1, 1, context + 1), np.float32)
    feeds["masque"][0, 0, context // 2:context] = -1e4
    for layer in range(cfg["n_layers"]):
        for nom in ("K", "V"):
            feeds[nom + str(layer)] = rng.uniform(-1, 1, (rows, context, hd)).astype(np.float32)
    return feeds


def build(name, builder):
    nodes, initializers, feeds = builder()
    inputs = [helper.make_tensor_value_info(key, TensorProto.FLOAT, list(value.shape)) for key, value in feeds.items()]
    consumed = set(name_ for node_ in nodes for name_ in node_.input)
    outputs = [helper.make_tensor_value_info(out, OUTPUT_TYPES.get(out, TensorProto.FLOAT), None)
               for node_ in nodes for out in node_.output if out and out not in consumed]
    graph = helper.make_graph(nodes, name, inputs, outputs, initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", builder.opset)], producer_name="ncs1-selftest")
    model.ir_version = 9 if builder.opset >= 18 else 8
    return model, feeds


def run(device="MYRIAD", wanted="", verbose=False):
    """Renvoie le nombre de cas en echec."""
    folder = tempfile.mkdtemp(prefix="ncs1-selftest-")
    failures = attempted = 0
    try:
        with Engine(device=device, verbose=verbose) as engine:
            print("Moteur %s ; peripheriques : %s" % (engine.build, ", ".join(engine.devices_seen) or "aucun"))
            for name, builder in CASES:
                if wanted and wanted not in name:
                    continue
                model, feeds = build(name, builder)
                attempted += 1
                if name in REFUSED:
                    try:
                        convert_model(model, folder + "/" + name)
                        print("%-24s ECHEC   accepte a tort" % name)
                        failures += 1
                    except Unsupported as error:
                        print("%-24s refuse, comme attendu (%s)" % (name, error))
                elif _compare(engine, model, feeds, folder, name, verbose) != "ok":
                    failures += 1
            for name, batch, memory in STEPS:  # le reseau d'un pas de decodage, contre sa reference numpy
                if wanted and wanted not in name:
                    continue
                attempted += 1
                if _compare_step(engine, name, batch, memory, folder, verbose) != "ok":
                    failures += 1
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    print("%d cas sur %d en echec." % (failures, attempted))
    return failures


def _compare_step(engine, name, batch, memory, folder, verbose):
    """Charge le reseau du pas d'un cas et le compare a sa reference numpy ; renvoie « ok » ou « echec »."""
    from . import llm
    cfg, w, context = step_network(memory)
    model, feeds = llm.step_model(cfg, w, context, batch), step_feeds(cfg, context, batch)
    expected = reference_step(cfg, w, context, batch, feeds)
    try:
        converted = convert_model(model, folder + "/" + name)
        loaded = engine.load(converted.directory, key=name)
        outputs, ms = loaded.infer(feeds)
        loaded.unload()
    except Exception as error:  # noqa: BLE001 - chaque cas est rapporte
        if verbose:
            traceback.print_exc()
        print("%-24s ECHEC   %s: %s" % (name, type(error).__name__, str(error)[:160]))
        return "echec"
    worst, cosine, deviation = 0.0, 1.0, 0.0
    for out, reference in expected.items():
        got = np.asarray(outputs[out], np.float64).ravel()
        reference = reference.ravel()
        deviation = max(deviation, float(np.abs(got - reference).max()))
        worst = max(worst, float(np.abs(got - reference).max()) / (float(np.abs(reference).max()) + 1e-6))
        cosine = min(cosine, float(got @ reference / (np.linalg.norm(got) * np.linalg.norm(reference) + 1e-12)))
    good = worst < 0.02 and cosine > 0.999
    print("%-24s %-11s ecart max %.4f (%.2f %% du maximum), cosinus %.5f, %.1f ms  [%s ; reference numpy, %d texte(s), %d tetes de memoire pour %d de question]" % (
        name, "exact" if good else "ECART", deviation, 100 * worst, cosine, ms, converted, batch, memory, cfg["n_heads"]))
    return "ok" if good else "echec"


def _compare(engine, model, feeds, folder, name, verbose):
    """Compare le moteur a onnxruntime ; renvoie « ok » ou « echec »."""
    session = onnxruntime.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    reference = session.run(None, feeds)
    try:
        converted = convert_model(model, folder + "/" + name)
        loaded = engine.load(converted.directory, key=name)
        outputs, ms = loaded.infer(feeds)
        loaded.unload()
    except Exception as error:  # noqa: BLE001 - chaque cas est rapporte
        if verbose:
            traceback.print_exc()
        print("%-24s ECHEC   %s: %s" % (name, type(error).__name__, str(error)[:160]))
        return "echec"
    worst, cosine, deviation = 0.0, 1.0, 0.0
    for out, expected in zip([o.name for o in model.graph.output], reference):
        got = np.asarray(outputs[out], np.float64).ravel()
        expected = np.asarray(expected, np.float64).ravel()
        deviation = float(np.abs(got - expected).max())
        worst = max(worst, deviation / (float(np.abs(expected).max()) + 1e-6))
        cosine = float(got @ expected / (np.linalg.norm(got) * np.linalg.norm(expected) + 1e-12))
    approximate = name in APPROXIMATE  # ecart attendu, signale par un avertissement a la conversion
    good = approximate or (worst < 0.02 and cosine > 0.999)
    print("%-24s %-11s ecart max %.4f (%.2f %% du maximum), cosinus %.5f, %.1f ms  [%s]" % (
        name, "approximatif" if approximate else "exact" if good else "ECART", deviation, 100 * worst, cosine, ms,
        converted))
    for warning in converted.warnings:
        print("%-24s          avertissement : %s" % ("", warning))
    return "ok" if good else "echec"


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="MYRIAD", choices=["MYRIAD", "CPU", "MOCK"])
    parser.add_argument("--filter", default="", help="ne lancer que les cas dont le nom contient ce texte")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    return 1 if run(args.device, args.filter, args.verbose) else 0


if __name__ == "__main__":
    sys.exit(main())
