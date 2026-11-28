"""Modele de langage sur la cle : un point de controle au format llama2.c (TinyStories de karpathy, ou un modele
entraine sur un corpus a soi) ecrit du texte, un jeton a la fois.

La cle calcule un pas de decodage a cout constant. L'encodage des jetons et le classifieur, les deux tables de
32 000 lignes, restent sur l'ordinateur ; la memoire de la conversation aussi : a chaque jeton, le reseau de la
cle recoit les cles K et les valeurs V de chaque couche et rend celles du jeton courant, que l'ordinateur garde.
Sans cela, chaque jeton devrait repasser tout le prefixe : environ 14 ms par jeton de contexte, un peu plus
d'un jeton par seconde. Avec, une cinquantaine de millisecondes par jeton, quel que soit le contexte.

    from ncs1 import Engine
    from ncs1.llm import LLM, export

    export("stories15M.bin", "stories15m")              # une fois : le reseau du pas, traduit pour la cle
    with Engine() as engine:
        lm = LLM(engine, "stories15m", tokenizer="tokenizer.bin")
        print(lm.generate("Once upon a time"))

En ligne de commande :  python -m ncs1 llm "Once upon a time"      (TinyStories-15M, rapports une fois)
"""

import itertools
import json
import math
import os
import pathlib
import struct
import time
import urllib.request

import numpy as np

BOS = 1                                                  # llama2.c : le jeton de debut termine aussi une histoire
CACHE = os.path.join(os.path.expanduser("~"), ".ncs1", "models")
TINYSTORIES = ("https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin", 60816028)
TOKENIZER = ("https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin", 433869)


# *** le point de controle et le vocabulaire ***

def read_checkpoint(path):
    """Un point de controle au format legacy de llama2.c : (configuration, poids par nom llama2.c)."""
    raw = pathlib.Path(path).read_bytes()
    dim, hidden, n_layers, n_heads, n_kv_heads, vocab, seq_len = struct.unpack("7i", raw[:28])
    shared, vocab, hs = vocab > 0, abs(vocab), dim // n_heads
    arr, off = np.frombuffer(raw, np.float32, offset=28), 0

    def take(*shape):
        nonlocal off
        n = int(np.prod(shape))
        out = arr[off:off + n].reshape(shape)
        off += n
        return out

    w = {"tok_embeddings.weight": take(vocab, dim)}
    att_norm, wq, wk, wv, wo = take(n_layers, dim), take(n_layers, dim, dim), take(n_layers, n_kv_heads * hs, dim), \
        take(n_layers, n_kv_heads * hs, dim), take(n_layers, dim, dim)
    ffn_norm, w1, w2, w3 = take(n_layers, dim), take(n_layers, hidden, dim), take(n_layers, dim, hidden), \
        take(n_layers, hidden, dim)
    w["norm.weight"] = take(dim)
    take(seq_len, hs // 2)
    take(seq_len, hs // 2)
    w["output.weight"] = w["tok_embeddings.weight"] if shared else take(vocab, dim)
    for layer in range(n_layers):
        p = "layers.%d." % layer
        w[p + "attention_norm.weight"], w[p + "ffn_norm.weight"] = att_norm[layer], ffn_norm[layer]
        for name, value in zip(("wq", "wk", "wv", "wo"), (wq, wk, wv, wo)):
            w[p + "attention." + name + ".weight"] = value[layer]
        for name, value in zip(("w1", "w2", "w3"), (w1, w2, w3)):
            w[p + "feed_forward." + name + ".weight"] = value[layer]
    cfg = dict(dim=dim, hidden_dim=hidden, n_layers=n_layers, n_heads=n_heads, n_kv_heads=n_kv_heads, vocab_size=vocab,
               max_context=seq_len)
    return cfg, w


class Tokenizer:
    """Le tokenizer.bin de llama2.c. encode() suit l'algorithme de son run.c : un espace en tete, chaque caractere
    en un jeton quand le vocabulaire l'a (accentue compris), sinon ses octets, puis les fusions gloutonnes par score."""

    def __init__(self, path, vocab_size):
        raw, off = pathlib.Path(path).read_bytes(), 4
        self.vocab, self.scores = [], []
        for _ in range(vocab_size):
            score, n = struct.unpack_from("fi", raw, off)
            off += 8
            self.vocab.append(raw[off:off + n])
            self.scores.append(score)
            off += n
        self.lookup = dict((token, i) for i, token in enumerate(self.vocab))
        self.en_attente = b""                             # octets d'un caractere arrive en jetons d'octet

    def encode(self, text):
        toks = [self.lookup[b" "]] if text else []
        for ch in text:
            data = ch.encode("utf-8")
            if data in self.lookup:
                toks.append(self.lookup[data])
            else:
                toks += [self.lookup[("<0x%02X>" % byte).encode()] for byte in data]
        while True:
            best = max(((self.scores[j], i, j) for i in range(len(toks) - 1)
                        if (j := self.lookup.get(self.vocab[toks[i]] + self.vocab[toks[i + 1]])) is not None),
                       default=None)
            if best is None:
                break
            _, i, j = best
            toks[i:i + 2] = [j]
        return [BOS] + toks

    def decode(self, prev, tok):
        piece = self.vocab[tok]
        if prev == BOS and piece.startswith(b" "):
            piece = piece[1:]
        if len(piece) == 6 and piece.startswith(b"<0x") and piece.endswith(b">"):
            self.en_attente += bytes([int(piece[3:5], 16)])
            try:
                text, self.en_attente = self.en_attente.decode(), b""
            except UnicodeDecodeError:
                return ""
            return text
        text = self.en_attente.decode(errors="replace") + piece.decode(errors="replace")
        self.en_attente = b""
        return text


# *** le reseau d'un pas, en ONNX ***

def step_model(cfg, w, context):
    """Le reseau ONNX d'un pas de decodage, ecrit directement (numpy seul, sans PyTorch).

    Entrees : le jeton encode x [1, 1, D] ; cos et sin [1, 1, hd] de sa position ; un masque [1, 1, T+1] (0 sur les
    positions valides, -1e4 ailleurs) ; puis K et V de chaque couche [H, T, hd]. Sorties : l'etat cache h [1, 1, D],
    puis k et v de la couche [H, 1, hd], pour chaque couche. Les cles et valeurs du jeton courant sont concatenees
    en derniere ligne des caches par le reseau lui-meme.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    if cfg["n_kv_heads"] != cfg["n_heads"]:
        raise ValueError("tetes de memoire groupees (n_kv_heads != n_heads) : le pas de decodage ne les prend pas en charge")
    dim, hidden, heads, layers, size = cfg["dim"], cfg["hidden_dim"], cfg["n_heads"], cfg["n_layers"], context
    hd = dim // heads
    nodes, initializers, counter = [], [], itertools.count()

    def constant(array, dtype=np.float32):
        name = "constante_%d" % next(counter)
        initializers.append(numpy_helper.from_array(np.ascontiguousarray(array, dtype), name))
        return name

    def op(kind, inputs, output=None, **attrs):
        name = output or "%s_%d" % (kind.lower(), next(counter))
        nodes.append(helper.make_node(kind, inputs, [name], name=name, **attrs))
        return name

    def matmul(x, weights):
        """[.., E] par [E, S] : les poids d'une couche lineaire, ranges [S, E] dans le point de controle."""
        return op("MatMul", [x, constant(np.asarray(weights).T)])

    def reshape(x, shape, output=None):
        return op("Reshape", [x, constant(shape, np.int64)], output=output)

    def rms(x, weight):
        """x / sqrt(moyenne(x^2) + eps) * weight, sur [1, dim]."""
        carre = op("Mul", [x, x])
        moyenne = op("ReduceMean", [carre], axes=[-1], keepdims=1)       # opset 13 : les axes sont un attribut
        racine = op("Sqrt", [op("Add", [moyenne, epsilon])])
        return op("Mul", [op("Div", [x, racine]), constant(weight)])

    def rope(x, output=None):
        """[H, 1, hd] tourne de l'angle de sa position : chaque paire (x[2i], x[2i+1]) de theta_i."""
        tourne_x = op("MatMul", [x, tourne])
        return op("Add", [op("Mul", [x, "cos"]), op("Mul", [tourne_x, "sin"])], output=output)

    epsilon = constant(1e-5)
    echelle = constant(1.0 / math.sqrt(hd))
    permutation = np.zeros((hd, hd), np.float32)         # (x @ permutation)[2i] = -x[2i+1], [2i+1] = x[2i]
    paires = np.arange(0, hd, 2)
    permutation[paires + 1, paires], permutation[paires, paires + 1] = -1.0, 1.0
    tourne = constant(permutation)

    entrees = [helper.make_tensor_value_info(nom, TensorProto.FLOAT, forme) for nom, forme in
               [("x", [1, 1, dim]), ("cos", [1, 1, hd]), ("sin", [1, 1, hd]), ("masque", [1, 1, size + 1])]
               + [(nom + str(layer), [heads, size, hd]) for layer in range(layers) for nom in ("K", "V")]]
    sorties = [helper.make_tensor_value_info("h", TensorProto.FLOAT, [1, 1, dim])]
    sorties += [helper.make_tensor_value_info(nom + str(layer), TensorProto.FLOAT, [heads, 1, hd])
                for layer in range(layers) for nom in ("k", "v")]

    x = reshape("x", [1, dim])
    for layer in range(layers):
        p = "layers.%d." % layer
        att, ffn = p + "attention.", p + "feed_forward."
        h = rms(x, w[p + "attention_norm.weight"])
        q = reshape(matmul(h, w[att + "wq.weight"]), [heads, 1, hd])
        k = reshape(matmul(h, w[att + "wk.weight"]), [heads, 1, hd])
        v = reshape(matmul(h, w[att + "wv.weight"]), [heads, 1, hd], output="v%d" % layer)
        k = rope(k, output="k%d" % layer)
        q = rope(q)
        K = op("Concat", ["K%d" % layer, k], axis=1)                     # [H, T+1, hd]
        V = op("Concat", ["V%d" % layer, v], axis=1)
        scores = op("MatMul", [q, op("Transpose", [K], perm=[0, 2, 1])])  # [H, 1, T+1]
        scores = op("Add", [op("Mul", [scores, echelle]), "masque"])
        a = op("MatMul", [op("Softmax", [scores], axis=-1), V])           # [H, 1, hd]
        x = op("Add", [x, matmul(reshape(a, [1, dim]), w[att + "wo.weight"])])
        h = rms(x, w[p + "ffn_norm.weight"])
        porte = matmul(h, w[ffn + "w1.weight"])
        valeur = matmul(h, w[ffn + "w3.weight"])
        ffn_out = op("Mul", [op("Mul", [porte, op("Sigmoid", [porte])]), valeur])
        x = op("Add", [x, matmul(ffn_out, w[ffn + "w2.weight"])])
    reshape(x, [1, 1, dim], output="h")
    graph = helper.make_graph(nodes, "pas", entrees, sorties, initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="ncs1")
    model.ir_version = 8
    return model


def export(checkpoint, directory=None, context=64):
    """Traduit le reseau du pas d'un point de controle : pas.onnx, net.xml, net.bin et llm.json dans le dossier (par
    defaut, a cote du point de controle). Demande le paquet onnx. Renvoie le dossier."""
    import onnx
    from . import convert
    checkpoint = pathlib.Path(checkpoint).resolve()
    cfg, w = read_checkpoint(checkpoint)
    directory = pathlib.Path(directory) if directory else checkpoint.with_name(checkpoint.stem + "-pas")
    model = step_model(cfg, w, context)
    onnx.checker.check_model(model)
    folder = pathlib.Path(convert(model, str(directory)).directory)
    onnx.save(model, str(folder / "pas.onnx"))
    (folder / "llm.json").write_text(json.dumps(dict(config=cfg, context=context, checkpoint=str(checkpoint))),
                                     encoding="utf-8")
    return str(folder)


def fetch(url, size, path):
    """Rapporte un fichier s'il manque ou s'il n'a pas la taille attendue ; rien de partiel n'est garde."""
    path = pathlib.Path(path)
    if path.is_file() and path.stat().st_size == size:
        return str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as reponse, part.open("wb") as handle:
        while chunk := reponse.read(1 << 20):
            handle.write(chunk)
    if part.stat().st_size != size:
        part.unlink()
        raise RuntimeError("%s : taille inattendue, %d octets attendus" % (url, size))
    part.replace(path)
    return str(path)


# *** l'objet ***

class LLM:
    """Un point de controle sur la cle, dans une session moteur ouverte. folder : le dossier d'export()."""

    def __init__(self, engine, folder, tokenizer=None):
        folder = pathlib.Path(folder)
        info = json.loads((folder / "llm.json").read_text(encoding="utf-8"))
        self.cfg, self.context = info["config"], int(info["context"])
        _, w = read_checkpoint(info["checkpoint"])
        self.embedding = np.array(w["tok_embeddings.weight"], np.float32)
        self.classifier = np.array(w["output.weight"], np.float32)     # [vocab, dim] : logits = x @ classifier.T
        self.norm = np.array(w["norm.weight"], np.float32)
        heads, hd, size = self.cfg["n_heads"], self.cfg["dim"] // self.cfg["n_heads"], self.context
        angles = np.arange(size)[:, None] * (1.0 / 10000.0 ** (np.arange(0, hd, 2) / hd))
        # la cle calcule en FP16 : les entrees partent en demi-precision, deux fois moins d'octets sur le fil
        # (une vingtaine de millisecondes par pas de gagnee), sans rien changer au resultat
        self.cos = np.cos(angles).repeat(2, 1)[None].astype(np.float16)
        self.sin = np.sin(angles).repeat(2, 1)[None].astype(np.float16)
        self.cache = dict((nom + str(layer), np.zeros((heads, size, hd), np.float16))
                          for layer in range(self.cfg["n_layers"]) for nom in ("K", "V"))
        self.mask = np.full((1, 1, size + 1), -1e4, np.float16)
        self.tok = tokenizer if isinstance(tokenizer, Tokenizer) else \
            Tokenizer(tokenizer or fetch(*TOKENIZER, os.path.join(CACHE, "tokenizer.bin")), self.cfg["vocab_size"])
        self.model = engine.load(str(folder))
        self.last = {}

    def step(self, token, position):
        """Un jeton a une position : les logits du jeton suivant [vocab], et la duree du cote du moteur (ms)."""
        # valides : les positions passees (lignes 0..position-1 du cache) et la courante (concatenee en ligne T)
        self.mask[0, 0, :position] = 0.0
        self.mask[0, 0, position:self.context] = -1e4
        self.mask[0, 0, self.context] = 0.0
        entrees = dict(x=self.embedding[token][None, None].astype(np.float16), cos=self.cos[:, position:position + 1],
                       sin=self.sin[:, position:position + 1], masque=self.mask)
        entrees.update(self.cache)
        outputs, ms = self.model.infer(entrees)
        for layer in range(self.cfg["n_layers"]):
            self.cache["K%d" % layer][:, position] = outputs["k%d" % layer][:, 0]
            self.cache["V%d" % layer][:, position] = outputs["v%d" % layer][:, 0]
        h = np.asarray(outputs["h"][0, 0], np.float32)
        return (h / math.sqrt(float(np.mean(h * h)) + 1e-5) * self.norm) @ self.classifier.T, ms

    def generate(self, prompt, max_tokens=80, temperature=0.0, seed=None, stream=None):
        """La suite d'un texte, jeton par jeton. stream(piece) recoit le texte au fil de l'eau ; temperature 0 donne
        toujours la meme suite. La cle calcule le pas de decodage, l'ordinateur encode et choisit le jeton."""
        ids = self.tok.encode(prompt)
        rng = np.random.default_rng(seed)
        for tableau in self.cache.values():
            tableau[:] = 0
        toks, durees, produits, morceaux, fini, debut = list(ids), [], [], [], False, None
        for position in range(self.context):
            logits, ms = self.step(toks[position], position)
            if position < len(ids) - 1:
                continue                                     # encore dans le debut donne
            if debut is None:
                debut = time.perf_counter()
            durees.append(ms)
            nxt = int(np.argmax(logits / temperature + rng.gumbel(size=logits.shape))) if temperature > 0 else int(np.argmax(logits))
            if nxt == BOS:
                fini = True
                break
            toks.append(nxt)
            produits.append(nxt)
            piece = self.tok.decode(toks[-2], nxt)
            if piece:
                morceaux.append(piece)
                if stream:
                    stream(piece)
            if len(produits) >= max_tokens or position + 1 >= self.context:
                break
        seconds = time.perf_counter() - debut if debut is not None else 0.0
        self.last = dict(tokens=len(produits), ids=produits, seconds=seconds, tok_s=len(produits) / seconds if seconds else 0.0,
                         ms=float(np.median(durees)) if durees else 0.0, finished=fini, prompt_tokens=len(ids) - 1)
        return "".join(morceaux)
