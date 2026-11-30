"""Evaluation des calculs constants d'un modele ONNX.

Tout ce qui ne produit que des formes ou des poids (Shape, Gather, Concat, Cast, Range,
transpositions...) est calcule une fois pour toutes a la conversion, au lieu de devenir des
couches que la cle devrait executer. Les operations courantes sont evaluees avec numpy ; les
autres, si onnxruntime est installe, par un passage dans onnxruntime sur le noeud seul.
"""

import math

import numpy as np
import onnx
from onnx import numpy_helper

TYPES = {1: np.float32, 2: np.uint8, 3: np.int8, 4: np.uint16, 5: np.int16, 6: np.int32, 7: np.int64,
         9: np.bool_, 10: np.float16, 11: np.float64}
TENSOR_TYPES = dict((dtype, code) for code, dtype in TYPES.items())
REDUCE = {"ReduceMin": np.min, "ReduceMax": np.max, "ReduceSum": np.sum, "ReduceMean": np.mean, "ReduceProd": np.prod}
UNARY = {"Abs": np.abs, "Neg": np.negative, "Exp": np.exp, "Log": np.log, "Sqrt": np.sqrt, "Floor": np.floor,
         "Ceil": np.ceil, "Relu": lambda v: np.maximum(v, 0), "Sigmoid": lambda v: 1.0 / (1.0 + np.exp(-v)),
         "Tanh": np.tanh, "Erf": lambda v: np.vectorize(math.erf)(v), "Reciprocal": np.reciprocal,
         "Not": np.logical_not}
LOGICAL = {"Equal": np.equal, "Less": np.less, "Greater": np.greater, "And": np.logical_and, "Or": np.logical_or}
ARITHMETIC = {"Add": np.add, "Sub": np.subtract, "Mul": np.multiply, "Div": np.divide, "Min": np.minimum,
              "Max": np.maximum}
FOLDABLE = set(UNARY) | set(LOGICAL) | set(ARITHMETIC) | set(REDUCE) | {
    "Constant", "Shape", "Unsqueeze", "Squeeze", "Cast", "Gather", "Concat", "Slice", "Transpose", "Reshape",
    "Identity", "Dropout", "ConstantOfShape", "Range", "Expand", "Where", "Pad", "Tile", "Flatten"}


class NotEvaluated(Exception):
    """L'operation ne sait pas etre evaluee ici."""


def shape_of(info):
    """Dimensions d'une valeur : entiers, ou noms de parametres si le modele est dynamique."""
    return [int(dim.dim_value) if dim.HasField("dim_value") else str(dim.dim_param)
            for dim in info.type.tensor_type.shape.dim]


def attributes(node):
    return dict((attribute.name, onnx.helper.get_attribute_value(attribute)) for attribute in node.attribute)


def text(value):
    """Un attribut textuel, qui arrive sous forme d'octets."""
    return value.decode() if isinstance(value, bytes) else value


def resolve_shape(shape, target, allowzero=0):
    """Forme apres Reshape : un zero reprend la dimension d'origine, -1 est deduit."""
    resolved = [int(shape[i]) if dim == 0 and not allowzero else int(dim) for i, dim in enumerate(target)]
    if -1 in resolved:
        others = int(np.prod([d for d in resolved if d != -1], dtype=np.int64))
        resolved[resolved.index(-1)] = int(np.prod(shape, dtype=np.int64)) // others
    return resolved


def pool_output(size, kernel, stride, begin, end, ceil_mode=0, dilation=1):
    """Dimension de sortie d'un regroupement ou d'une convolution (regles ONNX)."""
    span = size + begin + end - dilation * (kernel - 1) - 1  # numerateur de la regle ONNX
    if span < 0:
        return 0
    return -(-span // stride) + 1 if ceil_mode else span // stride + 1


def _reduce(name, values, attrs, opset):
    array, axes = values[0], attrs.get("axes")
    if axes is None and opset >= 18 and len(values) > 1:
        axes = values[1]
    if axes is None:
        return REDUCE[name](array, keepdims=bool(attrs.get("keepdims", 1)))
    return REDUCE[name](array, axis=tuple(sorted(int(a) % array.ndim for a in axes)),
                        keepdims=bool(attrs.get("keepdims", 1)))


def _slice(values, attrs, opset):
    data = values[0]
    if opset >= 10:
        starts, ends = values[1], values[2]
        axes = values[3] if len(values) > 3 and len(values[3]) else range(data.ndim)
        steps = values[4] if len(values) > 4 and len(values[4]) else [1] * len(axes)
    else:
        starts, ends, axes = attrs["starts"], attrs["ends"], attrs.get("axes", range(data.ndim))
        steps = attrs.get("steps", [1] * len(starts))
    bounds = [slice(None)] * data.ndim
    for axis, start, end, step in zip(axes, starts, ends, steps):
        axis, end = int(axis), int(end)
        if end >= data.shape[axis]:  # INT64_MAX ou au-dela : jusqu'au bout
            end = None
        bounds[axis] = slice(int(start), end, int(step))
    return data[tuple(bounds)]


def _pad(values, attrs, opset):
    rank = values[0].ndim
    if opset >= 11:
        pads, value = values[1], values[2] if len(values) > 2 else 0.0
    else:
        pads, value = np.array(attrs["pads"]), attrs.get("constant_value", 0.0)
    if attrs.get("mode", "constant") != "constant":
        raise NotEvaluated("Pad de mode %s" % attrs["mode"])
    widths = [(int(before), int(after)) for before, after in zip(pads[:rank], pads[rank:2 * rank])]
    # une constante scalaire : un tableau d'un element, que numpy 2 refuse de convertir par float()
    return np.pad(values[0], widths, constant_values=float(value.item() if isinstance(value, np.ndarray) else value))


def _axes_of(values, attrs):
    return attrs["axes"] if "axes" in attrs else (values[1] if len(values) > 1 else [])


def _with_onnxruntime(node, values, opset):
    """Secours : onnxruntime evalue le noeud seul, ses entrees etant les constantes connues."""
    try:
        import onnxruntime
    except ImportError:
        raise NotEvaluated("onnxruntime absent : %s ne peut pas etre evalue" % node.op_type)
    feeds = dict((name, np.asarray(values[index])) for index, name in enumerate(node.input) if name)
    inputs = [onnx.helper.make_tensor_value_info(name, TENSOR_TYPES.get(array.dtype, onnx.TensorProto.UNDEFINED),
                                                  list(array.shape)) for name, array in feeds.items()]
    outputs = [onnx.helper.make_tensor_value_info(name, onnx.TensorProto.UNDEFINED, None)
               for name in node.output if name]
    graph = onnx.helper.make_graph([node], "pliage", inputs, outputs)
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", opset)])
    session = onnxruntime.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return list(session.run(None, feeds))


def evaluate(node, values, opset):
    """Tableaux produits par un noeud dont toutes les entrees sont constantes."""
    name, attrs = node.op_type, attributes(node)
    if name == "Constant":
        if "value" in attrs:
            return [numpy_helper.to_array(attrs["value"])]
        for key, dtype in (("value_float", np.float32), ("value_int", np.int64)):
            if key in attrs:
                return [np.array(attrs[key], dtype=dtype)]
        for key, dtype in (("value_floats", np.float32), ("value_ints", np.int64)):
            if key in attrs:
                return [np.array(attrs[key], dtype=dtype)]
        raise NotEvaluated("Constant sans valeur")
    if name == "Shape":
        # Les bornes negatives comptent depuis la fin, comme les tranches Python.
        return [np.array(values[0].shape[attrs.get("start", 0):attrs.get("end")], dtype=np.int64)]
    if name in ("Unsqueeze", "Squeeze"):
        data = values[0]
        axes = tuple(sorted(int(a) for a in _axes_of(values, attrs)))
        return [np.expand_dims(data, axes) if name == "Unsqueeze" else np.squeeze(data, axes)]
    if name == "Cast":
        return [values[0].astype(TYPES[int(attrs["to"])])]
    if name == "Gather":
        return [np.take(values[0], values[1], axis=int(attrs.get("axis", 0)))]
    if name == "Concat":
        return [np.concatenate(values, axis=int(attrs["axis"]))]
    if name in ARITHMETIC:
        result = values[0]
        for other in values[1:]:
            result = ARITHMETIC[name](result, other)
        return [result]
    if name == "Slice":
        return [_slice(values, attrs, opset)]
    if name == "Transpose":
        return [values[0].transpose(attrs.get("perm"))]
    if name == "Reshape":
        return [values[0].reshape(resolve_shape(values[0].shape, values[1], attrs.get("allowzero", 0)))]
    if name in ("Identity", "Dropout"):
        return [values[0]]
    if name == "ConstantOfShape":
        value = numpy_helper.to_array(attrs["value"]) if "value" in attrs else np.zeros((), np.float32)
        return [np.full([int(d) for d in values[0]], value.item(), dtype=value.dtype)]
    if name == "Range":
        return [np.arange(values[0], values[1], values[2])]
    if name == "Expand":
        return [np.broadcast_to(values[0], [int(d) for d in values[1]])]
    if name == "Where":
        return [np.where(values[0], values[1], values[2])]
    if name in REDUCE:
        return [_reduce(name, values, attrs, opset)]
    if name == "Pad":
        return [_pad(values, attrs, opset)]
    if name == "Tile":
        return [np.tile(values[0], values[1])]
    if name == "Flatten":
        axis = int(attrs.get("axis", 1))
        shape = values[0].shape
        return [values[0].reshape(int(np.prod(shape[:axis], dtype=np.int64)), int(np.prod(shape[axis:], dtype=np.int64)))]
    if name in UNARY:
        return [UNARY[name](values[0])]
    if name in LOGICAL:
        return [LOGICAL[name](values[0], values[1])]
    return _with_onnxruntime(node, values, opset)
