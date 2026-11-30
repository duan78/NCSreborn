"""Traduction d'un modele ONNX au format IR v10 du moteur 2020.3 (voir ir.py).

    from ncs1 import convert
    convert("resnet50.onnx", "resnet50")        # ecrit net.xml et net.bin dans resnet50/

Sont prises en charge les operations que la cle sait executer (voir SUPPORTED). Tout ce qui
ne depend que de constantes ou de formes est evalue a la conversion (onnx_fold) ; une
normalisation qui suit une convolution est fondue dans ses poids.

Un modele n'est pas refuse pour son post-traitement : les operations que la cle refuse
(recherche de maxima, suppression de doublons...) et tout ce qui en depend sont ecrits a
part, dans host.onnx, pour etre executes sur l'ordinateur par onnxruntime. La coupure n'est
acceptee que si cette part est legere.
"""

import collections
import logging
import os

import numpy as np

from . import ir, onnx_fold

log = logging.getLogger("ncs1.onnx_to_ir")
OPSET = 13  # quand le modele ne dit pas sa version d'operations
LINEAR = ("Conv", "MaxPool", "AveragePool")  # absorbe un bourrage de zeros qui les precede
HEAVY = ("Conv", "ConvTranspose", "MatMul", "Gemm")  # le calcul : jamais laisse a l'hote
HOST_SHARE = 0.02  # part du calcul toleree cote hote...
HOST_MACS = 2e6  # ...et son plafond absolu, en multiplications-accumulations
THIN = 16  # canaux de sortie a partir de lesquels une convolution 1x1 reste une convolution


class Unsupported(RuntimeError):
    """Le modele utilise quelque chose que la cle ne sait pas executer."""


def load(model):
    """Modele ONNX donne par un chemin, des octets ou un objet ModelProto."""
    import onnx
    if isinstance(model, os.PathLike):
        model = os.fspath(model)
    if isinstance(model, str):
        return onnx.load(model)
    if isinstance(model, bytes):
        return onnx.load_model_from_string(model)
    return model


class Converted:
    """Resultat d'une conversion : dossier du reseau IR et description.

    host : liste des operations laissees a l'ordinateur (vide si tout tient sur la cle) ; elles
    sont decrites par host.onnx dans le dossier, et la cle fournit a host.onnx les tenseurs
    `cut` (qui font alors partie des sorties du reseau IR, sans etre celles du modele).
    """

    def __init__(self, converter):
        self.directory = converter.net.save(converter.directory)
        self.name = converter.net.name
        self.inputs = dict((item["name"], item["shape"]) for item in converter.net.inputs)
        self.outputs = dict(converter.final_outputs)  # les sorties du modele, et seulement elles
        self.layers = len(converter.net.layers)
        self.folded = converter.folded
        self.warnings = list(converter.warnings)
        self.operations = dict(converter.operations.most_common())
        self.host = [node.op_type for node in converter.host_nodes]
        self.cut = list(converter.cut)
        # Description lue au chargement : le moteur nomme les sorties d'apres leur couche, pas
        # d'apres leur tenseur, d'ou la correspondance.
        import json
        description = {"outputs": [[name, None if shape is None else [int(d) for d in shape]]
                                   for name, shape in converter.final_outputs],
                       "engine": dict((item["engine"], item["name"]) for item in converter.net.outputs),
                       "host": list(converter.host_inputs) if converter.host_nodes else None,
                       "onnx": converter.device_onnx}
        with open(os.path.join(self.directory, "model.json"), "w", encoding="utf-8") as handle:
            json.dump(description, handle)
        import onnx
        if converter.host_nodes:
            onnx.save_model(converter.host_model, os.path.join(self.directory, "host.onnx"))
        if converter.device_onnx:
            # Le graphe que la cle calcule, pour la cle simulee (ncs1.mock) : le modele lui-meme quand il tient entier
            onnx.save_model(converter.model if not converter.host_nodes else converter.device_graph(),
                            os.path.join(self.directory, converter.device_onnx))

    def __str__(self):
        return "%d couches IR (%s) ; %d noeud(s) evalue(s) a la conversion%s%s" % (
            self.layers, ", ".join("%s x%d" % item for item in self.operations.items()), self.folded,
            " ; %d avertissement(s)" % len(self.warnings) if self.warnings else "",
            " ; post-traitement sur l'ordinateur : %s" % ", ".join(
                "%s x%d" % item for item in collections.Counter(self.host).most_common()) if self.host else "")


def fix_input_shapes(model, shapes):
    """Fixe la forme des entrees d'un modele a axes dynamiques, avant sa conversion.

    shapes : {nom d'entree : forme}, ou la forme de sa seule entree. Les calculs qui dependaient
    de ces dimensions (grilles d'ancres, redimensionnements...) sont ensuite evalues a la
    conversion comme n'importe quelle constante.
    """
    dynamic = [info for info in model.graph.input if info.name not in set(t.name for t in model.graph.initializer)]
    if not isinstance(shapes, dict):
        shapes = {info.name: shapes for info in dynamic}
    for name, shape in shapes.items():
        info = next((item for item in dynamic if item.name == name), None)
        dims = list(info.type.tensor_type.shape.dim) if info is not None else None
        if info is None or dims is None or len(dims) != len(shape) or any(not isinstance(d, int) or d <= 0 for d in shape):
            raise Unsupported("forme %s incompatible avec l'entree « %s »" % (list(shape), name))
        for dim, value in zip(dims, shape):
            dim.ClearField("dim_param")
            dim.dim_value = int(value)
    return model


def numpy_type(kind):
    """Type numpy d'un type de tenseur ONNX."""
    import onnx
    mapping = getattr(onnx, "mapping", None)
    if mapping is not None and hasattr(mapping, "tensor_dtype_to_np_dtype"):
        return mapping.tensor_dtype_to_np_dtype(kind)
    return onnx.helper.tensor_dtype_to_np_dtype(kind)


def scalar(value):
    """La valeur d'une constante scalaire, donnee par un tableau d'un element ou par la valeur seule.

    numpy 2 refuse float() et int() sur un tableau d'un element : toute constante scalaire passe par ici.
    """
    return value.item() if isinstance(value, np.ndarray) else value


def macs(node, shapes, constants):
    """Multiplications-accumulations d'un noeud de calcul (0 pour les autres).

    None si le noeud calcule mais qu'une forme manque : on ne peut alors pas le juger leger.
    """
    if node.op_type not in HEAVY:
        return 0
    out = shapes.get(node.output[0])
    if not out or any(not isinstance(d, int) for d in out):
        return None
    attrs = onnx_fold.attributes(node)
    if node.op_type in ("Conv", "ConvTranspose"):
        weights = constants.get(node.input[1])
        if weights is None:
            return None
        groups = int(attrs.get("group", 1))
        per_group = weights.shape[0] if node.op_type == "Conv" else weights.shape[1]
        kernel = list(attrs.get("kernel_shape", weights.shape[2:]))
        return int(np.prod(out[2:], dtype=np.int64) * per_group * (weights.shape[1] if node.op_type == "Conv" else weights.shape[0])
                   * np.prod(kernel, dtype=np.int64))
    first = shapes.get(node.input[0])
    if not first or any(not isinstance(d, int) for d in first):
        return None
    return int(np.prod(out, dtype=np.int64) * first[-1])


def same_padding(size, kernel, stride, dilation, lower):
    """Bourrage « même » : meme taille de sortie que l'entree ramenee au pas pres."""
    output = -(-size // stride)
    total = max((output - 1) * stride + kernel + (kernel - 1) * (dilation - 1) - size, 0)
    return (total - total // 2, total // 2) if lower else (total // 2, total - total // 2)


COORDINATES = ("half_pixel", "pytorch_half_pixel", "asymmetric", "align_corners", "tf_half_pixel_for_nn")
NEAREST = ("round_prefer_floor", "round_prefer_ceil", "floor", "ceil")


def source_coordinates(size_in, size_out, coordinate):
    """Positions (en echantillons d'entree) ou l'interpolation d'ONNX preleve ses valeurs."""
    ratio, index = size_in / size_out, np.arange(size_out)
    if coordinate == "asymmetric":
        return index * ratio
    if coordinate == "align_corners":
        return index * ((size_in - 1) / (size_out - 1)) if size_out > 1 else np.zeros(size_out)
    if coordinate == "pytorch_half_pixel" and size_out == 1:
        return np.zeros(size_out)
    # half_pixel, pytorch_half_pixel, tf_half_pixel_for_nn
    return (index + 0.5) * ratio - (0.0 if coordinate == "tf_half_pixel_for_nn" else 0.5)


def resize_matrix(size_in, size_out, coordinate):
    """Matrice [sorties, entrees] de l'interpolation lineaire d'ONNX sur un axe.

    Chaque ligne melange deux echantillons voisins de l'entree, a la position que donne la
    transformation `coordinate` d'ONNX. Aux bords, un echantillon hors entree est ecarte et
    l'autre porte tout le poids.
    """
    if size_in == size_out:
        return np.eye(size_out, dtype=np.float32)
    source = source_coordinates(size_in, size_out, coordinate)
    low = np.floor(source)
    matrix = np.zeros((size_out, size_in))
    for row, (first, part) in enumerate(zip(low.astype(np.int64), source - low)):
        for tap, share in ((first, 1.0 - part), (first + 1, part)):
            if 0 <= tap < size_in:
                matrix[row, tap] += share
    total = matrix.sum(axis=1, keepdims=True)
    return np.where(total > 0, matrix / np.maximum(total, 1e-12), matrix).astype(np.float32)


def nearest_matrix(size_in, size_out, coordinate, nearest):
    """Matrice de selection du plus proche voisin d'ONNX sur un axe : une ligne par sortie, avec
    un seul 1, a l'echantillon que designent `coordinate` et `nearest`."""
    if size_in == size_out:
        return np.eye(size_out, dtype=np.float32)
    source = source_coordinates(size_in, size_out, coordinate)
    low, high = np.floor(source), np.ceil(source)
    if nearest not in ("round_prefer_floor", "round_prefer_ceil"):
        chosen = low if nearest == "floor" else high
    elif nearest == "round_prefer_floor":
        chosen = np.where(source - low <= 0.5, low, high)
    else:
        chosen = np.where(source - low < 0.5, low, high)
    # Un echantillon hors entree cede la place a l'autre (ONNX), quand il existe.
    chosen = np.where((chosen < 0) | (chosen >= size_in), np.where(chosen == low, high, low), chosen)
    matrix = np.zeros((size_out, size_in))
    matrix[np.arange(size_out), np.clip(chosen, 0, size_in - 1).astype(np.int64)] = 1.0
    return matrix.astype(np.float32)


def engine_nearest(matrix, size_in):
    """Vrai si la matrice de selection d'un axe designe l'echantillon i // k, avec k entier
    (agrandissement entier, k = sorties / entrees ; l'identite pour k = 1).

    C'est le seul cas ou la couche Interpolate du moteur, en plus proche voisin, a ete verifiee
    conforme a ONNX ; ailleurs sa regle d'arrondi est la sienne. Elle donne alors le resultat
    attendu pour une couche, au lieu de deux produits matriciels.
    """
    size_out = matrix.shape[0]
    if size_out % size_in or size_out < size_in:
        return False
    return bool(np.array_equal(matrix.argmax(axis=1), np.arange(size_out) // (size_out // size_in)))


class Converter:
    """Traduit un graphe ONNX en reseau IR, couche par couche."""

    def __init__(self, model, directory=None, name=None, input_shapes=None, device_onnx="device.onnx"):
        if input_shapes:
            fix_input_shapes(model, input_shapes)
        self.model, self.graph = model, model.graph
        self.opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), OPSET)
        self.directory = directory
        self.name = name or self.graph.name or "ncs1"
        self.device_onnx = device_onnx  # nom du fichier, ou None pour ne pas l'ecrire
        self._shapes, self._types = None, {}  # formes et types de tous les tenseurs, une fois inferees
        self._reset()

    def _reset(self):
        """Remet le convertisseur a neuf : on recommence, avec un noeud de plus a laisser a l'hote."""
        self.net = ir.Network(self.name)
        self.constants, self.shapes, self.ports = {}, {}, {}
        self.aliases, self.pads, self.scales = {}, {}, {}
        self.operations = collections.Counter()
        self.folded = 0
        self.warnings = []  # ecarts annonces entre le modele et ce que la cle calcule
        self.final_names = {}  # sortie d'une convolution -> nom du tenseur produit apres normalisation fondue
        self.slice_groups = {}  # sortie du premier Slice d'un groupe -> (axe, membres) remplaces par un Split
        self.absorbed = set()  # sorties de noeuds deja integres a d'autres
        self._emitted = {}
        self.host_nodes, self.cut, self.final_outputs, self.host_model, self.host_inputs = [], [], [], None, []
        self._failing = None  # noeud dont l'emetteur vient de refuser, a essayer cote hote

    # -- parcours ----------------------------------------------------------------------------------

    def _order(self):
        """Noeuds en ordre topologique."""
        base = set(t.name for t in self.graph.initializer) | set(i.name for i in self.graph.input)
        known = base | set(o for n in self.graph.node for o in n.output)
        produced, waiting, ready, order, missing = set(), collections.defaultdict(list), collections.deque(), [], {}
        for node in self.graph.node:
            for name in node.input:
                if name and name not in known:
                    raise Unsupported("l'entree « %s » du noeud « %s » n'est produite par rien" % (name, node.name))
            missing[id(node)] = set(name for name in node.input if name) - produced - base
            for name in missing[id(node)]:
                waiting[name].append(node)
            if not missing[id(node)]:
                ready.append(node)
            produced.update(o for o in node.output if o)
        while ready:
            node = ready.popleft()  # premier arrive, premier traite : ordre du modele conserve
            order.append(node)
            for name in node.output:
                for consumer in waiting.get(name, ()):
                    missing[id(consumer)].discard(name)
                    if not missing[id(consumer)]:
                        ready.append(consumer)
        if len(order) != len(self.graph.node):
            raise Unsupported("le graphe contient un cycle")
        return order

    def run(self):
        """Traduit le modele ; ce que la cle refuse passe en post-traitement sur l'ordinateur.

        Les operations sans emetteur, et tout ce qui en depend, sont d'emblee laissees a
        l'hote. Une operation emise mais refusee pour ses parametres l'est a son tour : on
        recommence avec un noeud de plus a laisser a l'hote, jusqu'a ce que la conversion passe.
        """
        forced = []  # une liste : les noeuds ne sont pas hachables, on les compare en valeur
        for _ in range(len(self.graph.node) + 1):
            try:
                return self._convert(forced)
            except Unsupported:
                if self._failing is None or self._failing in forced:
                    raise
                forced.append(self._failing)

    def _host_nodes(self, nodes, forced):
        """Noeuds laisses a l'ordinateur : ceux que la cle ne sait pas executer, et leur descendance."""
        host, tensors = set(), set()
        for node in nodes:
            refused = node in forced or (node.op_type not in EMITTERS and node.op_type not in onnx_fold.FOLDABLE)
            if refused or any(name in tensors for name in node.input):
                host.add(id(node))
                tensors.update(name for name in node.output if name)
        return host

    def _inferred_shapes(self):
        """Formes de tous les tenseurs du modele d'apres l'inferencement de formes ; incomplet s'il echoue."""
        if self._shapes is None:
            import onnx
            try:
                model = onnx.shape_inference.infer_shapes(self.model)
            except Exception:  # noqa: BLE001 - modele que l'inferencement ne digere pas
                model = self.model
            shapes, types = {}, {}
            for info in list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output):
                dims = onnx_fold.shape_of(info)
                if all(isinstance(d, int) for d in dims):
                    shapes[info.name] = list(dims)
                types[info.name] = info.type.tensor_type.elem_type
            for tensor in model.graph.initializer:
                shapes[tensor.name] = list(tensor.dims)
                types[tensor.name] = tensor.data_type
            self._shapes, self._types = shapes, types
        return self._shapes

    def _check_host(self, nodes, host):
        """Refuse la coupure si l'ordinateur devrait faire du vrai calcul."""
        if not host:
            return
        shapes, total, left, first = self._inferred_shapes(), 0, 0, None
        for node in nodes:
            work = macs(node, shapes, self.constants) if node.op_type in HEAVY else 0
            if work is None:
                if id(node) in host:
                    raise Unsupported("l'operation %s est refusee au coeur du reseau (noeud « %s »)"
                                      % (node.op_type, node.name))
                continue
            total += work
            if id(node) in host:
                left += work
                first = first or node
        if left > HOST_MACS or left > HOST_SHARE * total:
            raise Unsupported("l'operation %s du noeud « %s » est refusee par la cle et %g multiplications-"
                              "accumulations en dependent : trop pour en faire un post-traitement"
                              % (first.op_type, first.name, left))

    def _convert(self, forced):
        self._reset()
        for tensor in self.graph.initializer:
            array = onnx_fold.numpy_helper.to_array(tensor)
            self.constants[tensor.name], self.shapes[tensor.name] = array, list(array.shape)
        for info in self.graph.input:
            if info.name in self.constants:
                continue
            shape = onnx_fold.shape_of(info)
            if any(not isinstance(d, int) or d <= 0 for d in shape):
                raise Unsupported("forme dynamique pour l'entree « %s » : %s ; fixer sa forme (ncs1 convert M.onnx "
                                  "--input-shape 1x3xHxW, ou convert(M, input_shapes=...))" % (info.name, shape))
            self.ports[info.name] = self.net.parameter(info.name, shape)
            self.shapes[info.name] = shape
        nodes = self._order()
        host = self._host_nodes(nodes, forced)
        self._check_host(nodes, host)
        self.uses = collections.Counter(name for node in nodes for name in node.input if name)
        self.uses.update(info.name for info in self.graph.output)
        self._prepare([node for node in nodes if id(node) not in host])  # rien ne se fond d'un cote a l'autre
        for node in nodes:
            if id(node) in host:
                continue
            if node.output[0] in self.absorbed:
                self.folded += 1  # deja integre a un autre noeud
                continue
            if node.output[0] in self.slice_groups:
                axis, members = self.slice_groups[node.output[0]]
                self._split(node, node.input[0], axis, [member.output[0] for member in members])
                self.folded += len(members) - 1
                continue
            if node.output[0] in self.pads or node.output[0] in self.scales:
                self.folded += 1  # deja integre a ce qui le precede ou le suit
                continue
            if self._fold(node):
                self.folded += 1
                continue
            emit = getattr(self, "on_" + node.op_type, None)
            if emit is None:
                if node not in forced:
                    self._failing = node
                raise Unsupported("l'operation %s n'est pas prise en charge (noeud « %s »)" % (node.op_type, node.name))
            try:
                emit(node)
            except Unsupported:
                if node not in forced:
                    self._failing = node  # ses parametres ne passent pas : a essayer cote hote
                raise
        self._finish(host, nodes)
        return Converted(self)

    def _finish(self, host, nodes):
        """Les sorties du reseau IR, et le graphe ONNX du post-traitement laisse a l'ordinateur."""
        from onnx import helper, numpy_helper
        self.host_nodes = [node for node in nodes if id(node) in host]
        self.device_nodes = [node for node in nodes if id(node) not in host]
        self.device_outputs = []  # ce que la cle rend : les sorties du modele, et les tenseurs de la coupure
        self.final_outputs = []
        if not self.host_nodes:
            self.device_outputs = [info.name for info in self.graph.output]
            for info in self.graph.output:
                name = self.target(info.name)
                if name not in self.ports and name not in self.constants:
                    raise Unsupported("la sortie « %s » n'est pas produite" % info.name)
                self.net.result(self.source(name), self.shapes[name], info.name)
                self.final_outputs.append((info.name, list(self.shapes[name])))
            return
        if not self.operations and not self.folded:
            raise Unsupported("rien ne reste a calculer sur la cle : l'operation %s du noeud « %s » est refusee "
                              "et tout le modele en depend" % (self.host_nodes[0].op_type, self.host_nodes[0].name))
        produced = set(name for node in self.host_nodes for name in node.output if name)
        consumed = set(name for node in self.host_nodes for name in node.input if name)
        # Ce que l'ordinateur attend de la cle : les entrees de son graphe que la cle produit, et
        # les sorties du modele que la cle produit entierement.
        wanted = consumed - produced - set(self.constants)
        wanted.update(info.name for info in self.graph.output if info.name not in produced)
        initializers = [tensor for tensor in self.graph.initializer if tensor.name in consumed]
        known = set(tensor.name for tensor in initializers)
        self._inferred_shapes()
        for name in sorted(consumed & set(self.constants)):
            if name in known:
                continue
            # Une valeur evaluee a la conversion reprend la forme et le type du modele : le pliage
            # range un scalaire en tableau d'un element, et numpy calcule en double.
            array, kind = self.constants[name], self._types.get(name)
            shape = self._shapes.get(name)
            if shape is not None and int(np.prod(shape, dtype=np.int64)) == array.size:
                array = array.reshape(shape)
            if kind:
                try:
                    array = array.astype(numpy_type(kind))
                except (ValueError, TypeError):
                    pass
            initializers.append(numpy_helper.from_array(array, name))  # ascontiguousarray ferait un tableau d'un scalaire
        given = set(info.name for info in self.graph.input)
        inputs = []
        for name in sorted(wanted):
            source = self.target(name)
            if source not in self.ports:
                raise Unsupported("la sortie « %s » n'est pas produite" % name)
            self.net.result(self.source(name), self.shapes[source], name)
            self.device_outputs.append(name)
            if name not in given:  # un tenseur intermediaire, que la cle renvoie desormais
                self.cut.append(name)
                inputs.append(helper.make_tensor_value_info(name, helper.TensorProto.FLOAT, self.shapes[source]))
        inputs.extend(info for info in self.graph.input if info.name in consumed and info.name not in self.constants)
        outputs = [info for info in self.graph.output if info.name in produced]
        # Les indications de formes du modele accompagnent ses noeuds : sans elles, l'inferencement
        # de formes d'onnxruntime s'egare sur les tenseurs de taille variable de ce post-traitement.
        internal = set(name for node in self.host_nodes for name in list(node.input) + list(node.output) if name)
        hints = [info for info in self.graph.value_info if info.name in internal]
        graph = helper.make_graph(self.host_nodes, self.graph.name + "_post", inputs, outputs, initializer=initializers,
                                  value_info=hints)
        self.host_model = helper.make_model(graph, opset_imports=list(self.model.opset_import), producer_name="ncs1")
        self.host_model.ir_version = self.model.ir_version
        self.host_inputs = [info.name for info in inputs]
        shapes = self._inferred_shapes()
        for info in self.graph.output:
            dims = shapes.get(info.name) or onnx_fold.shape_of(info)
            self.final_outputs.append((info.name, list(dims) if all(isinstance(d, int) for d in dims) else None))

    def device_graph(self):
        """Le graphe ONNX de ce que la cle calcule, pour la cle simulee (ncs1.mock).

        Les noeuds laisses a la cle, tels qu'ils etaient dans le modele, pris a leurs sorties
        la ou la coupure les donne a l'ordinateur. Le reseau IR en est une autre ecriture
        (fusions, parades) : celui-ci se lit avec onnxruntime.
        """
        from onnx import TensorProto, helper
        self._inferred_shapes()
        internal = set(name for node in self.device_nodes for name in list(node.input) + list(node.output) if name)
        outputs = []
        for name in self.device_outputs:
            try:
                shape = self.shape(name)
            except Unsupported:
                shape = self._shapes.get(name)
            outputs.append(helper.make_tensor_value_info(name, self._types.get(name) or TensorProto.FLOAT, shape))
        graph = helper.make_graph(self.device_nodes, self.graph.name,
                                  [info for info in self.graph.input if info.name not in self.constants], outputs,
                                  initializer=[tensor for tensor in self.graph.initializer if tensor.name in internal],
                                  value_info=[info for info in self.graph.value_info if info.name in internal])
        model = helper.make_model(graph, opset_imports=list(self.model.opset_import), producer_name="ncs1")
        model.ir_version = self.model.ir_version
        return model

    def _prepare(self, nodes):
        """Repere ce qui sera fondu dans une convolution : les normalisations qui les suivent."""
        self.producers = dict((output, node) for node in nodes for output in node.output if output)
        self._group_slices(nodes)
        for node in nodes:
            if node.op_type == "Pad":
                self._absorb_padding(node, nodes)
                continue
            if node.op_type != "BatchNormalization":
                continue
            x = node.input[0]
            producer = self.producers.get(x)
            if producer is None or producer.op_type != "Conv" or self.uses[x] != 1:
                continue
            attrs = onnx_fold.attributes(node)
            if attrs.get("training_mode", 0):
                raise Unsupported("normalisation en mode apprentissage (noeud « %s »)" % node.name)
            if any(name not in self.constants for name in node.input[1:5]):
                raise Unsupported("normalisation sans parametres constants (noeud « %s »)" % node.name)
            scale, bias, mean, variance = (self.constants[name].astype(np.float64) for name in node.input[1:5])
            gamma = scale / np.sqrt(variance + float(attrs.get("epsilon", 1e-5)))
            self.scales[node.output[0]] = (gamma, bias - mean * gamma)
            self.final_names[x] = node.output[0]

    def _group_slices(self, nodes):
        """Des decoupages d'un meme tenseur en parts egales et contigues deviennent un seul Split."""
        groups = collections.defaultdict(list)
        for node in nodes:
            spec = self._static_slice(node)
            if spec is not None and spec[0] is not None:
                groups[node.input[0]].append((node, spec))
        for items in groups.values():
            if len(items) < 2 or len(set(spec[0] for _, spec in items)) != 1:
                continue
            items.sort(key=lambda item: item[1][1])
            spans = [(spec[1], spec[2]) for _, spec in items]
            if spans[0][0] != 0 or len(set(end - start for start, end in spans)) != 1:
                continue
            if all(spans[i][1] == spans[i + 1][0] for i in range(len(spans) - 1)):
                self.slice_groups[items[0][0].output[0]] = (items[0][1][0], [node for node, _ in items])
                self.absorbed.update(node.output[0] for node, _ in items[1:])

    def _static_slice(self, node):
        """Un decoupage d'un seul axe a parametres constants : (axe, debut, fin), sinon None."""
        if node.op_type != "Slice" or self.opset < 10 or len(node.input) < 3:
            return None  # seule une coupe est une coupe : une convolution a aussi trois entrees
        if any(not name or name not in self.constants for name in node.input[1:3]):
            return None
        starts, ends = self.constants[node.input[1]], self.constants[node.input[2]]
        axes = self.constants[node.input[3]] if len(node.input) > 3 and node.input[3] else None
        steps = self.constants[node.input[4]] if len(node.input) > 4 and node.input[4] else np.array([1])
        if len(starts) != 1 or len(ends) != 1 or len(steps) != 1 or int(steps[0]) != 1:
            return None
        if axes is not None and len(axes) != 1:
            return None
        return int(axes[0]) if axes is not None else 0, int(starts[0]), int(ends[0])

    def on_Gather(self, node):
        """Selection statique de canaux (indices constants) : une convolution 1x1 dont le noyau
        ne garde que les canaux demandes."""
        x_name, x = node.input[0], self.shape(node.input[0])
        if node.input[1] not in self.constants:
            raise Unsupported("Gather a indices calcules (noeud « %s »)" % node.name)
        index = np.asarray(self.constants[node.input[1]])
        axis = int(onnx_fold.attributes(node).get("axis", 0)) % len(x)
        if index.ndim > 1:
            raise Unsupported("Gather a indices de rang %d (noeud « %s »)" % (index.ndim, node.name))
        if x[axis] == 1 and not index.any():  # retire un axe de taille 1
            self.reshape(node, node.input[0], x[:axis] + list(index.shape) + x[axis + 1:])
            return
        if axis != 1 or len(x) != 4:
            raise Unsupported("Gather sur l'axe %d (noeud « %s »)" % (axis, node.name))
        rows = np.zeros((1, index.size, x[1], 1, 1), np.float32)
        rows[0, np.arange(index.size), index.astype(np.int64) % x[1]] = 1.0
        picked = self.emit(node, "GroupConvolution", [x_name, self.constant((node.name or node.output[0]) + "/picked", rows)],
                           x[:1] + [index.size] + x[2:],
                           {"auto_pad": "explicit", "strides": "1,1", "dilations": "1,1", "pads_begin": "0,0",
                            "pads_end": "0,0"})
        if index.ndim == 0:  # un indice scalaire retire l'axe
            self.reshape(node, node.output[0], x[:1] + x[2:])

    def on_Slice(self, node):
        """Decoupage statique d'un seul axe. Une coupe de canaux est une convolution 1x1 a noyau identite,
        reduite aux canaux gardes : seule facon sure d'extraire des canaux sur cette cle."""
        spec = self._static_slice(node)
        if spec is None:
            raise Unsupported("decoupage a parametres non constants ou multi-axes (noeud « %s »)" % node.name)
        x_name, x = node.input[0], self.shape(node.input[0])
        axis, start, end = spec
        size = x[axis % len(x)]
        start = max(size + start, 0) if start < 0 else min(start, size)
        end = min(size + end, size) if end < 0 else min(end, size)
        if start == 0 and end == size:
            self.alias(node)
            return
        if len(x) != 4 or axis % len(x) != 1:
            raise Unsupported("decoupage de l'axe %d (noeud « %s »)" % (axis, node.name))
        kept = np.zeros((1, end - start, size, 1, 1), np.float32)
        kept[0, np.arange(end - start), np.arange(start, end)] = 1.0
        self.emit(node, "GroupConvolution", [x_name, self.constant((node.name or node.output[0]) + "/kept", kept)],
                  x[:1] + [end - start] + x[2:],
                  {"auto_pad": "explicit", "strides": "1,1", "dilations": "1,1", "pads_begin": "0,0", "pads_end": "0,0"})

    def _absorb_padding(self, node, nodes):
        """Un bourrage qui ne sert qu'a une convolution ou un regroupement entre dans le bourrage de celle-ci."""
        name = node.output[0]
        if self.uses[name] != 1 or (self.opset >= 11 and len(node.input) > 3 and node.input[3]):
            return
        consumer = next((other for other in nodes if name in other.input), None)
        if consumer is None or consumer.op_type not in LINEAR:
            return
        pads = self.pads_of(node)
        if pads is not None and len(pads[0]) == 4 and pads[2] == 0.0 and not pads[0][:2].any() and not pads[1][:2].any():
            self.pads[name] = (self.target(node.input[0]), [int(p) for p in pads[0][2:]], [int(p) for p in pads[1][2:]])

    def _fold(self, node):
        """Evalue le noeud a la conversion quand ses entrees sont connues."""
        inputs = [name for name in node.input if name]
        if node.op_type == "Shape" and inputs and inputs[0] not in self.constants:
            if inputs[0] not in self.shapes:
                return False
            attrs = onnx_fold.attributes(node)
            arrays = [np.array(self.shapes[inputs[0]][attrs.get("start", 0):attrs.get("end")], dtype=np.int64)]
        elif node.op_type in onnx_fold.FOLDABLE and all(name in self.constants for name in inputs):
            try:
                arrays = onnx_fold.evaluate(node, [self.constants[name] for name in inputs], self.opset)
            except onnx_fold.NotEvaluated:
                if hasattr(self, "on_" + node.op_type):
                    return False  # il reste a la emettre
                raise Unsupported("le noeud « %s » (%s) ne peut etre ni evalue ni emis" % (node.name, node.op_type))
        else:
            return False
        for name, array in zip(node.output, arrays):
            if name:
                self.constants[name], self.shapes[name] = np.asarray(array), list(np.shape(array))
        log.debug("evalue : %s (%s)", node.name, node.op_type)
        return True

    # -- valeurs -----------------------------------------------------------------------------------

    def target(self, name):
        while name in self.aliases:
            name = self.aliases[name]
        return name

    def shape(self, name):
        name = self.target(name)
        if name not in self.shapes:
            raise Unsupported("forme inconnue pour « %s »" % name)
        return self.shapes[name]

    def constant(self, label, array):
        self.operations["Const"] += 1
        return self.net.constant(label, array)

    def source(self, name):
        """(couche, port) d'une valeur : couche deja emise, ou constante emise a la demande."""
        name = self.target(name)
        if name not in self.ports:
            if name not in self.constants:
                raise Unsupported("la valeur « %s » n'est ni calculee ni constante" % name)
            if name not in self._emitted:
                self._emitted[name] = self.constant(name, self.constants[name])
            return self._emitted[name]
        return self.ports[name]

    def emit(self, node, kind, inputs, shape, data=None, suffix="", port=0, output=None):
        """Ajoute une couche a une sortie, qui produit `output` (par defaut la sortie du noeud).

        `suffix` distingue les couches intermediaires d'un noeud ; la couche finale n'en a pas,
        pour que le moteur nomme la sortie comme le tenseur ONNX.
        """
        output = node.output[0] if output is None else output
        sources = [item if isinstance(item, tuple) else self.source(item) for item in inputs]
        label = output if not suffix else (node.name or node.output[0]) + suffix
        identifier = self.net.layer(kind, label, sources, [(port, shape, "FP16", output)], data)
        self.ports[output], self.shapes[output] = (identifier, port), list(shape)
        self.operations[kind] += 1
        return identifier, port

    def alias(self, node):
        self.ports[node.output[0]] = self.source(node.input[0])
        self.shapes[node.output[0]] = self.shape(node.input[0])

    def pads_of(self, node):
        """Un bourrage : (epaisseurs avant, epaisseurs apres, valeur) par axe.

        None si le bourrage n'est pas de mode constant ou si ses parametres ne sont pas constants.
        """
        attrs = onnx_fold.attributes(node)
        if attrs.get("mode", "constant") != "constant":
            return None
        if self.opset >= 11:
            if not node.input[1] or node.input[1] not in self.constants:
                return None
            pads = self.constants[node.input[1]].astype(np.int64)
            value = float(scalar(self.constants[node.input[2]])) if len(node.input) > 2 and node.input[2] else 0.0
            axes = self.constants[node.input[3]] if len(node.input) > 3 and node.input[3] else None
        else:
            pads = np.array(attrs["pads"], np.int64)
            value = float(attrs.get("constant_value", 0.0))
            axes = attrs.get("axes")
        rank = len(pads) // 2 if axes is None else len(self.shape(node.input[0]))
        used = np.arange(rank) if axes is None else np.asarray(axes, np.int64)
        before, after = np.zeros(rank, np.int64), np.zeros(rank, np.int64)
        for axis, low, high in zip(used, pads[:len(used)], pads[len(used):2 * len(used)]):
            before[int(axis) % rank] += low
            after[int(axis) % rank] += high
        return before, after, value

    def spatial_pads(self, name, begin, end):
        """Bourrage d'une convolution ou d'un regroupement, en ajoutant celui du bourrage de zeros
        absorbe qui le precedait. Renvoie (valeur d'entree, epaisseurs avant, epaisseurs apres)."""
        begin, end = [int(b) for b in begin], [int(e) for e in end]
        if name not in self.pads:
            return name, begin, end
        source, low, high = self.pads[name]
        self.shapes[name] = [d + a + b for d, a, b in zip(self.shape(source), low, high)]
        return source, [b + p for b, p in zip(begin, low)], [e + p for e, p in zip(end, high)]

    def scale(self, node, value, label):
        return self.constant((node.name or node.output[0]) + "/" + label, np.array([value], np.float32))

    # -- convolutions et regroupements ---------------------------------------------------------------

    def on_Conv(self, node):
        attrs = onnx_fold.attributes(node)
        x_name, w_name = node.input[0], node.input[1]
        if w_name not in self.constants:
            raise Unsupported("convolution sans poids constants (noeud « %s »)" % node.name)
        weights = self.constants[w_name].astype(np.float64)
        x = self.shape(self.pads[x_name][0] if x_name in self.pads else x_name)
        if len(x) != 4:
            raise Unsupported("convolution a %d dimensions (noeud « %s »)" % (len(x) - 2, node.name))
        group = int(attrs.get("group", 1))
        outputs, per_group, kh, kw = weights.shape
        stride, dilation = attrs.get("strides", [1, 1]), attrs.get("dilations", [1, 1])
        auto_pad = onnx_fold.text(attrs.get("auto_pad", "NOTSET"))
        if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
            pairs = [same_padding(x[i + 2], k, stride[i], dilation[i], auto_pad == "SAME_LOWER")
                     for i, k in enumerate((kh, kw))]
            begin, end = [p[0] for p in pairs], [p[1] for p in pairs]
        else:
            pads = attrs.get("pads", [0, 0, 0, 0])
            begin, end = pads[:2], pads[2:]
        x_name, begin, end = self.spatial_pads(x_name, begin, end)
        x = self.shape(x_name)
        shape = [x[0], outputs] + [onnx_fold.pool_output(x[i + 2], k, stride[i], begin[i], end[i], 0, dilation[i])
                                   for i, k in enumerate((kh, kw))]
        label = node.name or node.output[0]
        final = self.final_names.get(node.output[0], node.output[0])
        gamma, beta = self.scales.get(final, (None, None))
        bias = np.zeros(outputs)
        if len(node.input) > 2 and node.input[2]:
            if node.input[2] not in self.constants:
                raise Unsupported("convolution sans biais constant (noeud « %s »)" % node.name)
            bias = self.constants[node.input[2]].astype(np.float64).reshape(-1)
        if gamma is not None:  # normalisation suivante, fondue dans les poids
            weights = weights * gamma.reshape(-1, 1, 1, 1)
            bias = bias * gamma + beta
        # Toujours « GroupConvolution » (avec un seul groupe au besoin) : c'est pour ce type que
        # le lecteur du moteur prend en compte le bourrage explicite. Poids : [groupes, sorties
        # par groupe, entrees par groupe, hauteur, largeur].
        weights = weights.reshape(group, outputs // group, per_group, kh, kw)
        data = {"auto_pad": "explicit", "strides": ir.csv(stride), "dilations": ir.csv(dilation),
                "pads_begin": ir.csv(begin), "pads_end": ir.csv(end)}
        biased = gamma is not None or (len(node.input) > 2 and node.input[2])
        if (kh == kw == 1 and stride == [1, 1] and dilation == [1, 1] and group == 1 and outputs <= THIN
                and not any(begin) and not any(end) and x[0] == 1):
            self._thin_conv(node, x_name, weights.reshape(outputs, per_group), bias, shape, label, final, biased)
            return
        conv = self.emit(node, "GroupConvolution", [x_name, self.constant(label + "/weights", weights)], shape,
                         data, suffix="/conv" if biased else "")
        if biased:
            self.emit(node, "Add", [conv, self.constant(label + "/bias", bias.reshape(1, outputs, 1, 1))], shape,
                      output=final)

    def _thin_conv(self, node, x_name, weights, bias, shape, label, final, biased):
        """Convolution 1x1 a tres peu de canaux de sortie, en produit matriciel.

        Sur la cle, la couche de convolution n'ecrit alors qu'une partie de sa sortie : des NaN
        apparaissent et le materiel en reste abime. On aplatit, on multiplie, on remet en forme,
        ce qui calcule la meme chose et passe partout.
        """
        flat, product = node.output[0] + "_plat", node.output[0] + "_produit"
        outputs, cells = weights.shape[0], int(np.prod(shape[2:], dtype=np.int64))
        self.reshape(node, x_name, [weights.shape[1], cells], output=flat)
        self.emit(node, "MatMul", [self.constant(label + "/weights", weights), flat], [outputs, cells],
                  {"transpose_a": "false", "transpose_b": "false"}, output=product)
        self.reshape(node, product, shape, output=node.output[0] + "/conv" if biased else final)
        if biased:
            self.emit(node, "Add", [node.output[0] + "/conv", self.constant(label + "/bias", bias.reshape(1, outputs, 1, 1))],
                      shape, output=final)

    def on_MaxPool(self, node):
        self.pool(node, "MaxPool")

    def on_AveragePool(self, node):
        self.pool(node, "AvgPool")

    def pool(self, node, kind):
        attrs = onnx_fold.attributes(node)
        x_name = node.input[0]
        x = self.shape(self.pads[x_name][0] if x_name in self.pads else x_name)
        if len(x) != 4:
            raise Unsupported("regroupement a %d dimensions (noeud « %s »)" % (len(x) - 2, node.name))
        if any(d != 1 for d in attrs.get("dilations", [1, 1])):
            raise Unsupported("regroupement dilate (noeud « %s »)" % node.name)
        kernel, stride, ceil_mode = attrs["kernel_shape"], attrs.get("strides", [1, 1]), int(attrs.get("ceil_mode", 0))
        auto_pad = onnx_fold.text(attrs.get("auto_pad", "NOTSET"))
        if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
            pairs = [same_padding(x[i + 2], kernel[i], stride[i], 1, auto_pad == "SAME_LOWER") for i in range(2)]
            begin, end = [p[0] for p in pairs], [p[1] for p in pairs]
        else:
            pads = attrs.get("pads", [0, 0, 0, 0])
            begin, end = pads[:2], pads[2:]
        x_name, begin, end = self.spatial_pads(x_name, begin, end)
        x = self.shape(x_name)
        shape = [x[0], x[1]] + [onnx_fold.pool_output(x[i + 2], kernel[i], stride[i], begin[i], end[i], ceil_mode)
                                for i in range(2)]
        data = {"auto_pad": "explicit", "strides": ir.csv(stride), "kernel": ir.csv(kernel),
                "pads_begin": ir.csv(begin), "pads_end": ir.csv(end), "rounding_type": "ceil" if ceil_mode else "floor",
                "exclude-pad": "true"}
        if kind != "AvgPool" or not attrs.get("count_include_pad", 0) or not (any(begin) or any(end)):
            self.emit(node, kind, [x_name], shape, data)
            return
        # ONNX compte ici les cases bourrees au denominateur (pas celles que le mode plafond ajoute
        # au-dela du bourrage declare). Le moteur de la cle se trompe des que le pas depasse 1 (et
        # en sort abime : plus aucun reseau ne se charge ensuite) : on exclut donc le bourrage, puis
        # on corrige par la carte des rapports cases valides / cases comptees de chaque fenetre.
        total = node.output[0] + "_pool"
        self.emit(node, kind, [x_name], shape, data, output=total)
        windows = [np.arange(shape[axis + 2]) * stride[axis] - begin[axis] for axis in range(2)]
        valid = [np.clip(np.minimum(w + k, size) - np.maximum(w, 0), 0, None)
                 for w, k, size in zip(windows, kernel, x[2:])]
        counted = [np.clip(np.minimum(w + k, size + end_) - np.maximum(w, -begin_), 1, None)
                   for w, k, size, begin_, end_ in zip(windows, kernel, x[2:], begin, end)]
        ratios = ((valid[0][:, None] * valid[1][None, :]) / (counted[0][:, None] * counted[1][None, :])).astype(np.float32)
        self.emit(node, "Multiply", [total, self.constant((node.name or node.output[0]) + "/rapport", ratios[None, None])],
                  shape)

    def on_GlobalAveragePool(self, node):
        self.global_pool(node, "AvgPool")

    def on_GlobalMaxPool(self, node):
        self.global_pool(node, "MaxPool")

    def global_pool(self, node, kind):
        x = self.shape(node.input[0])
        self.emit(node, kind, [node.input[0]], x[:2] + [1, 1],
                  {"auto_pad": "explicit", "strides": "1,1", "kernel": ir.csv(x[2:]), "pads_begin": "0,0",
                   "pads_end": "0,0", "rounding_type": "floor", "exclude-pad": "true"})

    # -- operations elementaires et activations ------------------------------------------------------

    def on_Add(self, node):
        self.binary(node, "Add")

    def on_Sub(self, node):
        self.binary(node, "Subtract")

    def on_Mul(self, node):
        self.binary(node, "Multiply")

    def on_Div(self, node):
        self.binary(node, "Divide")

    def binary(self, node, kind):
        left, right = node.input[0], node.input[1]
        shape = np.broadcast_shapes(tuple(self.shape(left)), tuple(self.shape(right)))
        self.emit(node, kind, [self.operand(node, 0, shape), self.operand(node, 1, shape)], shape)

    def operand(self, node, index, shape):
        """Operande d'une operation elementaire ; une constante prend le rang de l'autre, axes diffuses a 1."""
        name = node.input[index]
        if name in self.constants and self.target(name) not in self.ports:
            array = np.asarray(self.constants[name])
            array = array.reshape((1,) * (len(shape) - array.ndim) + array.shape)
            return self.constant((node.name or node.output[0]) + "/c%d" % index, array)
        return self.source(name)

    def on_Sum(self, node):
        self._sum(node)

    def on_Mean(self, node):
        total = node.output[0] + "_sum"
        self._sum(node, total)
        self.emit(node, "Multiply", [total, self.scale(node, 1.0 / len(node.input), "mean")], self.shape(total))

    def _sum(self, node, output=None):
        """Somme par additions deux a deux ; le resultat s'appelle `output` (par defaut la sortie du noeud)."""
        value, shape = self.source(node.input[0]), tuple(self.shape(node.input[0]))
        for index in range(1, len(node.input)):
            shape = np.broadcast_shapes(shape, tuple(self.shape(node.input[index])))
            last = index == len(node.input) - 1
            value = self.emit(node, "Add", [value, self.operand(node, index, shape)], shape,
                              output=output or (None if last else node.output[0] + "_sum%d" % index))

    def unary(self, node, kind, data=None):
        self.emit(node, kind, [node.input[0]], self.shape(node.input[0]), data)

    def on_Relu(self, node):
        self.unary(node, "Clamp", {"min": "0", "max": ir.FLOAT16_MAX})

    def on_Sigmoid(self, node):
        self.unary(node, "Sigmoid")

    def on_Tanh(self, node):
        self.unary(node, "Tanh")

    def on_Elu(self, node):
        self.unary(node, "Elu", {"alpha": float(onnx_fold.attributes(node).get("alpha", 1.0))})

    def on_Sqrt(self, node):
        self.unary(node, "Sqrt")

    def on_Exp(self, node):
        self.unary(node, "Exp")

    def on_Log(self, node):
        self.unary(node, "Log")

    def on_Floor(self, node):
        self.unary(node, "Floor")

    def on_Neg(self, node):
        self.emit(node, "Multiply", [node.input[0], self.scale(node, -1.0, "sign")], self.shape(node.input[0]))

    def on_Reciprocal(self, node):
        self.emit(node, "Divide", [self.scale(node, 1.0, "one"), node.input[0]], self.shape(node.input[0]))

    def on_Clip(self, node):
        attrs = onnx_fold.attributes(node)
        low = self.constants[node.input[1]] if len(node.input) > 1 and node.input[1] else attrs.get("min")
        high = self.constants[node.input[2]] if len(node.input) > 2 and node.input[2] else attrs.get("max")
        data = {}
        if low is not None:
            data["min"] = repr(float(scalar(low)))
        if high is not None:
            data["max"] = repr(float(scalar(high)))
        self.unary(node, "Clamp", data)

    def on_LeakyRelu(self, node):
        self._prelu(node, np.array([onnx_fold.attributes(node).get("alpha", 0.01)]))

    def on_PRelu(self, node):
        if node.input[1] not in self.constants:
            raise Unsupported("PReLU sans pente constante (noeud « %s »)" % node.name)
        self._prelu(node, self.constants[node.input[1]])

    def _prelu(self, node, slope):
        x = self.shape(node.input[0])
        if slope.size > 1:
            slope = slope.reshape((1,) + (slope.size,) + (1,) * (len(x) - 2))  # une pente par canal
        value = self.emit(node, "PRelu", [node.input[0], self.constant((node.name or node.output[0]) + "/slope", slope)], x)
        return value

    def on_HardSigmoid(self, node):
        attrs = onnx_fold.attributes(node)
        x, base = self.shape(node.input[0]), node.output[0]
        scaled = self.emit(node, "Multiply", [node.input[0], self.scale(node, attrs.get("alpha", 0.2), "alpha")], x,
                           output=base + "_hs_scale")
        shifted = self.emit(node, "Add", [scaled, self.scale(node, attrs.get("beta", 0.5), "beta")], x, output=base + "_hs_shift")
        self.emit(node, "Clamp", [shifted], x, {"min": "0", "max": "1"})

    def on_HardSwish(self, node):
        x, base = self.shape(node.input[0]), node.output[0]
        scaled = self.emit(node, "Multiply", [node.input[0], self.scale(node, 1.0 / 6.0, "k")], x, output=base + "_hs_scale")
        shifted = self.emit(node, "Add", [scaled, self.scale(node, 0.5, "b")], x, output=base + "_hs_shift")
        gated = self.emit(node, "Clamp", [shifted], x, {"min": "0", "max": "1"}, output=base + "_hs_gate")
        self.emit(node, "Multiply", [node.input[0], gated], x)

    def on_Swish(self, node):
        x = self.shape(node.input[0])
        gate = self.emit(node, "Sigmoid", [node.input[0]], x, output=node.output[0] + "_swish")
        self.emit(node, "Multiply", [node.input[0], gate], x)

    # -- produits matriciels ------------------------------------------------------------------------

    def on_Gemm(self, node):
        attrs = onnx_fold.attributes(node)
        if node.input[1] not in self.constants:
            raise Unsupported("Gemm sans poids constants (noeud « %s »)" % node.name)
        weights = self.constants[node.input[1]].astype(np.float64)
        if attrs.get("transB", 0):
            weights = weights.T
        weights = weights * float(attrs.get("alpha", 1.0))
        bias = None
        if len(node.input) > 2 and node.input[2]:
            if node.input[2] not in self.constants:
                raise Unsupported("Gemm sans biais constant (noeud « %s »)" % node.name)
            bias = self.constants[node.input[2]].astype(np.float64).reshape(-1) * float(attrs.get("beta", 1.0))
        self.linear(node, node.input[0], weights, bias, bool(attrs.get("transA", 0)))

    def on_MatMul(self, node):
        left, right = node.input
        if right in self.constants and left not in self.constants:
            weights = self.constants[right].astype(np.float64)
            single = weights.ndim == 1  # [K] : un vecteur colonne, resultat sans son dernier axe
            self.linear(node, left, weights.reshape(-1, 1) if single else weights, None)
            if single:
                self.reshape(node, node.output[0], self.shape(left)[:-1])
        elif left not in self.constants and right not in self.constants:
            self.product(node, left, right)
        else:
            raise Unsupported("MatMul dont les poids ne sont pas le second membre (noeud « %s »)" % node.name)

    def product(self, node, left, right):
        """Produit de deux tenseurs calcules, par lots : [B, N, K] par [B, K, M]. C'est l'attention d'un transformeur
        (questions par cles, poids par valeurs), mesure exact sur la cle. Le greffon Myriad refuse qu'un des deux tenseurs
        diffuse une dimension de lot (« Input Y has unexpected layout CHW ») : deux rangs 3, de meme lot."""
        a, b = self.shape(left), self.shape(right)
        if len(a) != 3 or len(b) != 3 or a[0] != b[0] or a[2] != b[1]:
            raise Unsupported("produit de deux tenseurs calcules de formes %s et %s : il faut deux rangs 3 de meme lot "
                              "(noeud « %s »)" % (a, b, node.name))
        self.emit(node, "MatMul", [left, right], [a[0], a[1], b[2]], {"transpose_a": "false", "transpose_b": "false"})

    def linear(self, node, x_name, weights, bias, transpose=False):
        """[.., K] x [K, M], l'eventuel biais ajoute, le resultat remis dans la forme d'entree etendue."""
        x = self.shape(x_name)
        if weights.ndim != 2 or transpose:
            raise Unsupported("produit matriciel de rang %d%s (noeud « %s »)" % (weights.ndim, " transpose" if transpose else "", node.name))
        k, m = weights.shape
        if x[-1] != k:
            raise Unsupported("produit matriciel incoherent : %s par %s (noeud « %s »)" % (x, list(weights.shape), node.name))
        label, base = node.name or node.output[0], node.output[0]
        rows, value, shape = int(np.prod(x[:-1], dtype=np.int64)), self.source(x_name), x[:-1] + [m]
        flat = len(x) > 2  # plusieurs lignes d'entree : on aplatit, puis on remet en forme
        if flat:
            value = self.emit(node, "Reshape", [x_name, self.constant(label + "/rows", np.array([rows, k], np.int64))],
                              [rows, k], {"special_zero": "false"}, output=base + "_rows")
        value = self.emit(node, "MatMul", [value, self.constant(label + "/weights", weights)], [rows, m],
                          {"transpose_a": "false", "transpose_b": "false"},
                          output=base + "_mm" if flat or bias is not None else None)
        if bias is not None:
            value = self.emit(node, "Add", [value, self.constant(label + "/bias", bias.reshape(1, m))], [rows, m],
                              output=base + "_bias" if flat else None)
        if flat:
            self.reshape(node, base + ("_bias" if bias is not None else "_mm"), shape)

    # -- formes --------------------------------------------------------------------------------------

    def reshape(self, node, name, shape, output=None):
        """Remodele une valeur en une forme connue a la conversion."""
        self.emit(node, "Reshape", [name, self.constant((node.name or node.output[0]) + "/shape", np.array(shape, np.int64))],
                  shape, {"special_zero": "false"}, output=output)

    def on_Reshape(self, node):
        if node.input[1] not in self.constants:
            raise Unsupported("Reshape sans forme constante (noeud « %s »)" % node.name)
        attrs = onnx_fold.attributes(node)
        self.reshape(node, node.input[0], onnx_fold.resolve_shape(self.shape(node.input[0]),
                      [int(d) for d in self.constants[node.input[1]]], attrs.get("allowzero", 0)))

    def on_Flatten(self, node):
        shape = self.shape(node.input[0])
        axis = int(onnx_fold.attributes(node).get("axis", 1)) % len(shape)
        self.reshape(node, node.input[0], [int(np.prod(shape[:axis], dtype=np.int64)), int(np.prod(shape[axis:], dtype=np.int64))])

    def on_Squeeze(self, node):
        shape = self.shape(node.input[0])
        axes = [int(a) for a in self._axes(node)]
        self.reshape(node, node.input[0], [d for i, d in enumerate(shape) if i not in axes and i - len(shape) not in axes])

    def on_Unsqueeze(self, node):
        shape, axes = list(self.shape(node.input[0])), sorted(int(a) for a in self._axes(node))
        rank = len(shape) + len(axes)
        axes = sorted(a % rank for a in axes)
        self.reshape(node, node.input[0], [1 if i in axes else shape.pop(0) for i in range(rank)])

    def _axes(self, node):
        attrs = onnx_fold.attributes(node)
        if "axes" in attrs:
            return attrs["axes"]
        if len(node.input) > 1 and node.input[1] in self.constants:
            return self.constants[node.input[1]]
        raise Unsupported("axes non constants (noeud « %s »)" % node.name)

    def on_Transpose(self, node):
        shape = self.shape(node.input[0])
        order = onnx_fold.attributes(node).get("perm") or list(range(len(shape)))[::-1]
        self.emit(node, "Transpose", [node.input[0], self.constant((node.name or node.output[0]) + "/order", np.array(order, np.int64))],
                  [shape[i] for i in order])

    def on_Softmax(self, node):
        x = self.shape(node.input[0])
        axis = int(onnx_fold.attributes(node).get("axis", -1)) % len(x)
        if self.opset >= 13 and len(x) > 1 and axis != len(x) - 1:
            raise Unsupported("Softmax sur un axe intermediaire (noeud « %s »)" % node.name)
        self.unary(node, "Softmax", {"axis": axis})

    def on_Concat(self, node):
        axis = int(onnx_fold.attributes(node)["axis"])
        shapes = [self.shape(name) for name in node.input]
        axis %= len(shapes[0])
        self.emit(node, "Concat", list(node.input), shapes[0][:axis] + [sum(s[axis] for s in shapes)] + shapes[0][axis + 1:], {"axis": axis})

    def on_Split(self, node):
        attrs = onnx_fold.attributes(node)
        shape = self.shape(node.input[0])
        # L'axe est toujours un attribut. Les tailles des parts aussi jusqu'a l'ensemble 12 ; a partir de 13, c'est
        # une entree facultative (l'export de PyTorch la donne meme quand elles sont egales), et 18 ajoute
        # num_outputs quand elles ne sont pas donnees.
        axis = int(attrs.get("axis", 0))
        sizes = list(attrs["split"]) if "split" in attrs else []
        if self.opset >= 13 and len(node.input) > 1 and node.input[1]:
            if node.input[1] not in self.constants:
                raise Unsupported("Split a tailles de parts calculees (noeud « %s »)" % node.name)
            sizes = [int(v) for v in self.constants[node.input[1]]]
        axis %= len(shape)
        if sizes and (len(sizes) != len(node.output) or len(set(sizes)) != 1):
            raise Unsupported("Split en parts inegales (noeud « %s »)" % node.name)
        self._split(node, node.input[0], axis, list(node.output))

    def _split(self, node, name, axis, outputs):
        """Partage `name` en parts egales le long d'un axe ; chaque part prend le nom d'une sortie."""
        shape = self.shape(name)
        axis %= len(shape)
        count = len(outputs)
        part = shape[:axis] + [shape[axis] // count] + shape[axis + 1:]
        label = (node.name or node.output[0]) + "/split"  # distinct des noms des parts
        value = self.net.layer("Split", label, [self.source(name), self.constant(label + "/axis", np.int64(axis))],
                               [(index, part, "FP16") for index in range(count)], {"num_splits": count})
        for index, name_out in enumerate(outputs):
            # Le moteur nomme une sortie d'apres sa couche : chaque part recoit la sienne (un
            # remodelage sans changement de forme, qui ne copie rien).
            piece = name_out + "_part"
            self.ports[piece], self.shapes[piece] = (value, index), list(part)
            self.reshape(node, piece, part, output=name_out)
        self.operations["Split"] += 1

    def on_Expand(self, node):
        if node.input[1] not in self.constants:
            raise Unsupported("Expand sans forme constante (noeud « %s »)" % node.name)
        shape = self.shape(node.input[0])
        if [int(d) for d in self.constants[node.input[1]]] != shape:
            raise Unsupported("Expand d'un tenseur calcule (noeud « %s »)" % node.name)
        self.alias(node)

    def on_Identity(self, node):
        self.alias(node)

    def on_Dropout(self, node):
        self.alias(node)

    def on_Cast(self, node):
        if onnx_fold.TYPES[int(onnx_fold.attributes(node)["to"])] not in (np.float32, np.float16, np.float64):
            raise Unsupported("Cast vers un type non reel (noeud « %s »)" % node.name)
        self.alias(node)

    # -- interpolation, reductions, bourrage ----------------------------------------------------------

    def on_Upsample(self, node):
        attrs = onnx_fold.attributes(node)
        self.interpolate(node, attrs["scales"], onnx_fold.text(attrs.get("mode", "nearest")),
                         onnx_fold.text(attrs.get("coordinate_transformation_mode", "asymmetric")))

    def on_Resize(self, node):
        x = self.shape(node.input[0])
        if len(node.input) > 1 and node.input[1] and node.input[1] in self.constants:
            roi = np.asarray(self.constants[node.input[1]], np.float64)
            if roi.any() and (roi[:4].any() or not np.allclose(roi[4:], 1)):  # tout a zero : pas de rognage
                raise Unsupported("Resize avec rognage (noeud « %s »)" % node.name)
        if len(node.input) > 3 and node.input[3] and node.input[3] in self.constants and len(self.constants[node.input[3]]):
            scales = np.asarray(self.constants[node.input[3]], np.float64) / np.array(x)
        elif node.input[2] in self.constants:
            scales = np.asarray(self.constants[node.input[2]], np.float64)
        else:
            raise Unsupported("Resize sans echelle constante (noeud « %s »)" % node.name)
        attrs = onnx_fold.attributes(node)
        if onnx_fold.text(attrs.get("keep_aspect_ratio_policy", "stretch")) != "stretch":
            raise Unsupported("Resize conservant les proportions (noeud « %s »)" % node.name)
        self.interpolate(node, scales, onnx_fold.text(attrs.get("mode", "nearest")),
                         onnx_fold.text(attrs.get("coordinate_transformation_mode", "half_pixel")),
                         onnx_fold.text(attrs.get("nearest_mode", "round_prefer_floor")),
                         int(onnx_fold.text(attrs.get("antialias", 0))), float(attrs.get("extrapolation_value", 0.0)))

    def interpolate(self, node, scales, mode, coordinate, nearest="round_prefer_floor", antialias=False,
                    extrapolation=0.0):
        if len(scales) != 4 or scales[0] != 1 or scales[1] != 1 or mode not in ("nearest", "linear"):
            raise Unsupported("interpolation « %s » hors cas 2D par canal (noeud « %s »)" % (mode, node.name))
        x = self.shape(node.input[0])
        shape = x[:2] + [int(round(x[i] * scales[i])) for i in (2, 3)]
        if extrapolation != 0:
            raise Unsupported("interpolation avec valeur d'extrapolation (noeud « %s »)" % node.name)
        if coordinate not in COORDINATES:
            raise Unsupported("grille d'interpolation « %s » (noeud « %s »)" % (coordinate, node.name))
        if mode == "linear":
            if antialias and any(scales[i] < 1 for i in (2, 3)):
                # PyTorch et onnxruntime ne donnent pas la meme valeur a ce cas : on ne choisit pas a leur place.
                raise Unsupported("interpolation lineaire anticrenelee en sous-echantillonnage (noeud « %s »)" % node.name)
            self.product_resize(node, x, shape, resize_matrix(x[2], shape[2], coordinate),
                                resize_matrix(x[3], shape[3], coordinate))
            return
        if nearest not in NEAREST:
            raise Unsupported("regle du plus proche voisin « %s » (noeud « %s »)" % (nearest, node.name))
        rows, columns = nearest_matrix(x[2], shape[2], coordinate, nearest), nearest_matrix(x[3], shape[3], coordinate, nearest)
        changed = [axis for axis in (2, 3) if shape[axis] != x[axis]]
        if not changed:
            self.alias(node)
            return
        # La couche native ne convient que d'un agrandissement entier sur ses deux axes a la fois :
        # le moteur refuse un seul axe (« should be converted to Interp »), et la cle se trompe si
        # l'un des deux garde sa taille. Ailleurs, deux produits matriciels exacts.
        if len(changed) == 2 and engine_nearest(rows, x[2]) and engine_nearest(columns, x[3]):
            self.emit(node, "Interpolate",
                      [node.input[0], self.constant((node.name or node.output[0]) + "/size", np.array(shape[2:], np.int64))],
                      shape, {"axes": "2,3", "mode": mode, "align_corners": "0", "antialias": "0",
                              "pads_begin": "0,0", "pads_end": "0,0"})
            return
        self.product_resize(node, x, shape, rows, columns)

    def product_resize(self, node, x, shape, rows, columns):
        """Redimensionnement par deux produits matriciels, un par axe (matrice [sorties, entrees] chacun).

        La couche Interpolate du moteur place ses echantillons sur sa propre grille. Un
        redimensionnement se separe par axe : c'est le produit par une matrice par axe, dont
        les lignes sont les poids d'ONNX (resize_matrix, nearest_matrix).
        """
        label = node.name or node.output[0]
        along = node.output[0] + "_lignes"
        self.emit(node, "MatMul", [self.constant(label + "/lignes", rows), node.input[0]], shape, output=along)
        self.emit(node, "MatMul", [along, self.constant(label + "/colonnes", columns.T)], shape)

    def on_ReduceMean(self, node):
        self.reduce(node, "ReduceMean")

    def on_ReduceMax(self, node):
        self.reduce(node, "ReduceMax")

    def on_ReduceMin(self, node):
        self.reduce(node, "ReduceMin")

    def on_ReduceSum(self, node):
        self.reduce(node, "ReduceSum")

    def reduce(self, node, kind):
        attrs = onnx_fold.attributes(node)
        x = self.shape(node.input[0])
        axes = [int(a) % len(x) for a in attrs["axes"]] if "axes" in attrs else list(range(len(x)))
        kept = bool(attrs.get("keepdims", 1))
        value = self.emit(node, kind, [node.input[0], self.constant((node.name or node.output[0]) + "/axes", np.array(axes, np.int64))],
                          [1 if i in axes else d for i, d in enumerate(x)], {"keep_dims": "true"},
                          output=None if kept else node.output[0] + "_kept")
        if not kept:
            self.reshape(node, node.output[0] + "_kept", [d for i, d in enumerate(x) if i not in axes])

    def on_Pad(self, node):
        x = self.shape(node.input[0])
        pads = self.pads_of(node)
        if pads is None:
            raise Unsupported("bourrage de mode non constant (noeud « %s »)" % node.name)
        before, after, value = pads
        label = node.name or node.output[0]
        self.emit(node, "Pad", [node.input[0], self.constant(label + "/begin", before), self.constant(label + "/end", after),
                                self.constant(label + "/value", np.float32(value))],
                  [d + b + a for d, b, a in zip(x, before, after)], {"pad_mode": "constant"})

    def on_LRN(self, node):
        # La couche dediee du moteur ne donne pas le resultat attendu, et la decomposition par
        # operations courantes demanderait a la cle un lot de la taille de l'image.
        raise Unsupported("normalisation de reponse (noeud « %s »)" % node.name)

    def on_Tile(self, node):
        if node.input[1] not in self.constants:
            raise Unsupported("Tile sans repetitions constantes (noeud « %s »)" % node.name)
        repeats = self.constants[node.input[1]].astype(np.int64)
        self.emit(node, "Tile", [node.input[0], self.constant((node.name or node.output[0]) + "/repeats", repeats)],
                  [d * r for d, r in zip(self.shape(node.input[0]), repeats)])

    def on_BatchNormalization(self, node):
        attrs = onnx_fold.attributes(node)
        if attrs.get("training_mode", 0):
            raise Unsupported("normalisation en mode apprentissage (noeud « %s »)" % node.name)
        if any(name not in self.constants for name in node.input[1:5]):
            raise Unsupported("normalisation sans parametres constants (noeud « %s »)" % node.name)
        scale, bias, mean, variance = (self.constants[name].astype(np.float64) for name in node.input[1:5])
        gamma = scale / np.sqrt(variance + float(attrs.get("epsilon", 1e-5)))
        beta = bias - mean * gamma
        x, base = self.shape(node.input[0]), node.output[0]
        channelwise = lambda values: values.reshape((1,) + (values.size,) + (1,) * (len(x) - 2))
        scaled = self.emit(node, "Multiply", [node.input[0], self.constant((node.name or base) + "/scale", channelwise(gamma))], x, output=base + "_bn_scale")
        self.emit(node, "Add", [scaled, self.constant((node.name or base) + "/shift", channelwise(beta))], x)


EMITTERS = tuple(sorted(name[3:] for name in dir(Converter) if name.startswith("on_")))
SUPPORTED = frozenset(EMITTERS) | onnx_fold.FOLDABLE


def inspect(model):
    """Operations d'un modele et, parmi elles, celles que la conversion refusera a premiere vue."""
    model = load(model)
    counter = collections.Counter(node.op_type for node in model.graph.node)
    return dict(counter.most_common()), sorted(set(counter) - SUPPORTED)


def convert(model, directory=None, input_shapes=None, device_onnx="device_onnx"):
    """Traduit un modele ONNX en reseau IR (net.xml et net.bin) dans le dossier ; renvoie Converted.

    input_shapes fixe la forme des entrees a axes dynamiques (voir fix_input_shapes).
    device_onnx : nom du fichier ou est aussi ecrit le graphe de ce que la cle calcule (pour
    la cle simulee, ncs1.mock) ; None pour ne pas l'ecrire.
    """
    return Converter(load(model), directory, input_shapes=input_shapes, device_onnx=device_onnx).run()
