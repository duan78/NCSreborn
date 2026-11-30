"""Modele de langage sur la cle : un point de controle au format llama2.c (TinyStories de karpathy, ou un modele
entraine sur un corpus a soi) ecrit du texte, un jeton a la fois, seul ou par lots.

La cle calcule un pas de decodage a cout constant. L'encodage des jetons et le classifieur, les deux tables de
32 000 lignes, restent sur l'ordinateur. La memoire de la conversation reste dans le conteneur du moteur : a
chaque jeton, le reseau de la cle recoit les cles K et les valeurs V du jeton precedent, pour chaque couche, et
rend celles du jeton courant, que le pas suivant renvoie. Sans cette memoire, chaque jeton devrait repasser tout
le prefixe : environ 14 ms par jeton de contexte, un peu plus d'un jeton par seconde. Avec, une quarantaine de
millisecondes par jeton de bout en bout, quel que soit le contexte.

Tout point de controle llama2.c convient, tetes de memoire groupees comprises. Plusieurs textes peuvent
s'ecrire d'un meme pas : la cle les calcule ensemble, chacun avance d'un jeton a chaque appel. Un guide de
decodage (un fichier Python a vous, voir load_guide) dit ce que chaque jeton candidat a contre lui avant le
tirage.

    from ncs1 import Engine
    from ncs1.llm import LLM, export, load_guide

    export("stories15M.bin", "stories15m")              # une fois : le reseau du pas, traduit pour la cle
    with Engine() as engine:                            # la cle branchee, Docker lance
        lm = LLM(engine, "stories15m", tokenizer="tokenizer.bin")
        print(lm.generate("Once upon a time"))
        print(lm.generate("Once upon a time", temperature=0.8, top_k=40, seed=3))
        print(lm.generate_batch(["Once upon a time"] * 8))    # huit histoires d'un meme pas

En ligne de commande :  python -m ncs1 llm "Once upon a time"      ncs1 serve      ncs1 web
"""

import itertools
import json
import math
import os
import pathlib
import struct
import threading
import time
import urllib.request

import numpy as np

BOS = 1                                                  # llama2.c : le jeton de debut termine aussi une histoire
CACHE = os.path.join(os.path.expanduser("~"), ".ncs1", "models")
TOKENIZER = ("https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin", 433869)
HF = "https://huggingface.co/karpathy/tinyllamas/resolve/main/"
# nom -> (point de controle, vocabulaire), chacun (url, taille en octets) : ce qui arrive avec une autre taille est refuse
KNOWN = {"tinystories15m": ((HF + "stories15M.bin", 60816028), TOKENIZER),
         "tinystories260k": ((HF + "stories260K/stories260K.bin", 1056540), (HF + "stories260K/tok512.bin", 6227)),
         "tinystories42m": ((HF + "stories42M.bin", 167020572), TOKENIZER)}
TINYSTORIES = KNOWN["tinystories15m"][0]                # TinyStories-15M : (url, taille)
CANDIDATS = 256       # ce parmi quoi un tirage se fait, et ce qu'un guide regarde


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


def used_tokens(checkpoint):
    """Les identifiants des jetons qu'un point de controle peut ecrire, s'il garde leur liste a cote de lui
    (<nom>.tokens.txt, un par ligne : l'outillage d'entrainement de CoralTPU-Reborn l'ecrit depuis le corpus).
    Le classifieur ne calcule alors les logits que de ceux-la : un jeton d'une autre langue ne peut plus sortir."""
    path = pathlib.Path(checkpoint).with_name(pathlib.Path(checkpoint).stem + ".tokens.txt")
    if not path.is_file():
        return None
    return np.unique(np.array([int(x) for x in path.read_text(encoding="utf-8-sig").split()], np.int64))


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

def step_model(cfg, w, context, batch=1):
    """Le reseau ONNX d'un pas de decodage, ecrit directement (numpy seul, sans PyTorch).

    Entrees : le jeton encode x [1, B, D], une ligne par texte traite ensemble (B = 1 par defaut) ; cos et sin
    [1, 1, hd] de sa position ; un masque [1, 1, T+1] (0 sur les positions valides, -1e4 ailleurs) ; puis K et V
    de chaque couche [B*Hm, T, hd], Hm le nombre de tetes de memoire. Sorties : l'etat cache h [1, B, D], puis k
    et v de la couche [B*Hm, 1, hd], pour chaque couche. Les cles et valeurs du jeton courant sont concatenees en
    derniere ligne des caches par le reseau lui-meme.

    Les tetes de memoire groupees (Hm < H) ne coutent rien de plus : la tete de memoire j sert les tetes de
    question j*r a j*r+r-1 (r = H/Hm), comme dans llama2.c, et le reseau calcule leurs questions ensemble.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    memory = cfg["n_kv_heads"]
    if cfg["n_heads"] % memory:
        raise ValueError("%d tetes de question pour %d tetes de memoire : la division n'est pas entiere" % (cfg["n_heads"], memory))
    dim, hidden, heads, layers, size = cfg["dim"], cfg["hidden_dim"], cfg["n_heads"], cfg["n_layers"], context
    hd, repeat, rows = dim // heads, heads // memory, batch * memory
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
        return op("Reshape", [x, constant(shape, np.int64)], output)

    def rms(x, weight):
        """x / sqrt(moyenne(x^2) + eps) * weight, sur [B, dim]."""
        carre = op("Mul", [x, x])
        moyenne = op("ReduceMean", [carre], axes=[-1], keepdims=1)       # opset 13 : les axes sont un attribut
        racine = op("Sqrt", [op("Add", [moyenne, epsilon])])
        return op("Mul", [op("Div", [x, racine]), constant(weight)])

    def rope(x, tourne, shape, output=None):
        """x [B, tetes*hd] et sa rotation tourne [B, tetes*hd], remis en [B*Hm, r, hd] : x*cos + tourne*sin."""
        return op("Add", [op("Mul", [reshape(x, shape), "cos"]), op("Mul", [reshape(tourne, shape), "sin"])], output)

    epsilon = constant(1e-5)
    echelle = constant(1.0 / math.sqrt(hd))
    permutation = np.zeros((hd, hd), np.float32)         # (x @ permutation)[2i] = -x[2i+1], [2i+1] = x[2i]
    paires = np.arange(0, hd, 2)
    permutation[paires + 1, paires], permutation[paires, paires + 1] = -1.0, 1.0
    # La rotation de chaque tete est la meme : un produit ordinaire a poids constant, par blocs diagonaux (un bloc
    # par tete), tourne toutes les tetes d'un coup. Un produit par tete, « par lots », coute cinq fois plus cher
    # sur la cle (bench/anatomy.py : 0,5 ms contre 0,1 ms), et il y en a deux par couche.
    tourne_q = constant(np.kron(np.eye(heads, dtype=np.float32), permutation))
    tourne_k = constant(np.kron(np.eye(memory, dtype=np.float32), permutation))

    entrees = [helper.make_tensor_value_info(nom, TensorProto.FLOAT, forme) for nom, forme in
               [("x", [1, batch, dim]), ("cos", [1, 1, hd]), ("sin", [1, 1, hd]), ("masque", [1, 1, size + 1])]
               + [(nom + str(layer), [rows, size, hd]) for layer in range(layers) for nom in ("K", "V")]]
    sorties = [helper.make_tensor_value_info("h", TensorProto.FLOAT, [1, batch, dim])]
    sorties += [helper.make_tensor_value_info(nom + str(layer), TensorProto.FLOAT, [rows, 1, hd])
                for layer in range(layers) for nom in ("k", "v")]

    x = reshape("x", [batch, dim])
    for layer in range(layers):
        p = "layers.%d." % layer
        att, ffn = p + "attention.", p + "feed_forward."
        h = rms(x, w[p + "attention_norm.weight"])
        q = matmul(h, w[att + "wq.weight"])                             # [B, dim]
        k = matmul(h, w[att + "wk.weight"])                             # [B, Hm*hd]
        v = reshape(matmul(h, w[att + "wv.weight"]), [rows, 1, hd], output="v%d" % layer)
        k = rope(k, op("MatMul", [k, tourne_k]), [rows, 1, hd], output="k%d" % layer)
        q = rope(q, op("MatMul", [q, tourne_q]), [rows, repeat, hd])   # [B*Hm, r, hd] : les r questions d'une tete de memoire
        K = op("Concat", ["K%d" % layer, k], axis=1)                     # [B*Hm, T+1, hd]
        V = op("Concat", ["V%d" % layer, v], axis=1)
        scores = op("MatMul", [q, op("Transpose", [K], perm=[0, 2, 1])])  # [B*Hm, r, T+1]
        scores = op("Add", [op("Mul", [scores, echelle]), "masque"])
        a = op("MatMul", [op("Softmax", [scores], axis=-1), V])           # [B*Hm, r, hd]
        x = op("Add", [x, matmul(reshape(a, [batch, dim]), w[att + "wo.weight"])])
        h = rms(x, w[p + "ffn_norm.weight"])
        porte = matmul(h, w[ffn + "w1.weight"])
        valeur = matmul(h, w[ffn + "w3.weight"])
        ffn_out = op("Mul", [op("Mul", [porte, op("Sigmoid", [porte])]), valeur])
        x = op("Add", [x, matmul(ffn_out, w[ffn + "w2.weight"])])
    reshape(x, [1, batch, dim], output="h")
    graph = helper.make_graph(nodes, "pas", entrees, sorties, initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="ncs1")
    model.ir_version = 8
    return model


def export(checkpoint, directory=None, context=64, batch=1, tokenizer=None):
    """Traduit le reseau du pas d'un point de controle : pas.onnx, net.xml, net.bin et llm.json dans le dossier (par
    defaut, a cote du point de controle). batch : de textes traites ensemble par un pas (1 par defaut) ; context :
    la taille de la memoire, donc du texte le plus long possible. Demande le paquet onnx. Renvoie le dossier."""
    import onnx
    from . import convert
    checkpoint = pathlib.Path(checkpoint).resolve()
    cfg, w = read_checkpoint(checkpoint)
    directory = pathlib.Path(directory) if directory else checkpoint.with_name(checkpoint.stem + "-pas")
    model = step_model(cfg, w, context, batch)
    onnx.checker.check_model(model)
    folder = pathlib.Path(convert(model, str(directory), device_onnx="pas.onnx").directory)
    (folder / "llm.json").write_text(json.dumps(dict(config=cfg, context=context, batch=batch, checkpoint=str(checkpoint),
                                                     tokenizer=str(pathlib.Path(tokenizer).resolve()) if tokenizer else None)),
                                     encoding="utf-8")
    return str(folder)


def fetch(url, size, path):
    """Rapporte un fichier s'il manque ou s'il n'a pas la taille attendue ; rien de partiel n'est garde."""
    path = pathlib.Path(path)
    if path.is_file() and path.stat().st_size == size:
        return str(path)
    print("Telechargement de %s (%.1f Mo)..." % (url.rsplit("/", 1)[1], size / 1e6), flush=True)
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


def prepare(model="tinystories15m", context=64, output=None, tokenizer=None):
    """De quoi charger un modele de langage : (dossier du reseau du pas, vocabulaire).

    model : un nom connu (tinystories15m, tinystories260k, tinystories42m : rapportes une fois), un point de
    controle llama2.c, ou un dossier deja traduit (son llm.json dit le point de controle et le contexte, et
    `context` est alors ignore). Le reseau du pas est traduit une fois, dans le cache (~/.ncs1/models/langage) ;
    `output` le traduit ailleurs, a chaque fois. tokenizer : le vocabulaire (tokenizer.bin de llama2.c, rapporte
    une fois ; pour un point de controle a vous, tokenizer.bin place a cote de lui s'il y est).
    """
    folder = pathlib.Path(output) if output else None
    if folder is None and os.path.isdir(model) and os.path.isfile(os.path.join(model, "llm.json")):
        folder = pathlib.Path(model)
        info = json.loads((folder / "llm.json").read_text(encoding="utf-8"))
        checkpoint, tokenizer = pathlib.Path(info["checkpoint"]), tokenizer or info.get("tokenizer")
    else:
        known = KNOWN.get(str(model).lower())
        if known:
            checkpoint = pathlib.Path(fetch(*known[0], os.path.join(CACHE, known[0][0].rsplit("/", 1)[1])))
            tokenizer = tokenizer or fetch(*known[1], os.path.join(CACHE, known[1][0].rsplit("/", 1)[1]))
        else:
            checkpoint = pathlib.Path(model)
            beside = checkpoint.with_name("tokenizer.bin")
            tokenizer = tokenizer or (str(beside) if beside.is_file() else None)
        folder = folder or pathlib.Path(CACHE) / "langage" / ("%s-%d" % (checkpoint.stem, context))
        description = folder / "model.json"
        if output or not description.is_file() or '"onnx"' not in description.read_text(encoding="utf-8"):
            export(checkpoint, folder, context, tokenizer=tokenizer)  # une fois ; ou de nouveau pour la cle simulee
    tokenizer = tokenizer or fetch(*TOKENIZER, os.path.join(CACHE, "tokenizer.bin"))
    return str(folder), str(tokenizer)


def load_guide(path, lm):
    """Un guide de decodage depuis un fichier Python : sa fonction guide(lm) rend ce que LLM.generate accepte comme
    `guide` (une fonction des identifiants des jetons candidats et du texte ecrit, rendant une penalite par
    candidat ; -inf : jamais). None sans fichier. Le meme fichier sert sur la cle Coral (CoralTPU-Reborn) et ici."""
    if path is None:
        return None
    import importlib.util
    path = pathlib.Path(path)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.guide(lm)


# *** l'objet ***

class LLM:
    """Un point de controle sur la cle, dans une session moteur ouverte. folder : le dossier d'export().

    Un objet par dossier : deux objets sur le meme dossier se disputent son reseau (en fermer un le decharge).
    Un seul texte a la fois sur la cle, ou plusieurs par generate_batch. tokens : False ignore la liste des jetons
    du corpus que le point de controle garde a cote de lui (used_tokens) ; avec elle, le classifieur ne calcule les
    logits que de ces jetons : trois fois moins de poids a lire a chaque pas, et un jeton d'une autre langue ne peut
    plus sortir.
    """

    def __init__(self, engine, folder, tokenizer=None, tokens=True):
        self._read(folder, tokenizer, tokens)
        self._engine, self._models = engine, {}
        self.lock = threading.Lock()
        self.last = {}

    def _read(self, folder, tokenizer, tokens=True):
        """Le point de controle, son vocabulaire, ses tables, la memoire du pas (commun au modele sur la cle et a sa
        reference en flottant, bench/llm_check.py)."""
        folder = pathlib.Path(folder)
        info = json.loads((folder / "llm.json").read_text(encoding="utf-8"))
        self.cfg, self.context, self.folder = info["config"], int(info["context"]), folder
        self.batch = int(info.get("batch", 1))
        self.checkpoint = pathlib.Path(info["checkpoint"])
        self.name = self.checkpoint.stem
        _, w = read_checkpoint(self.checkpoint)
        self.embedding = np.array(w["tok_embeddings.weight"], np.float32)
        self.token_ids = used_tokens(self.checkpoint) if tokens else None
        self.classifier = np.array(w["output.weight"][self.token_ids] if self.token_ids is not None else w["output.weight"],
                                   np.float32)                        # [vocabulaire retenu, dim] : logits = x @ classifier.T
        self.norm = np.array(w["norm.weight"], np.float32)
        self.heads, self.hd = self.cfg["n_kv_heads"], self.cfg["dim"] // self.cfg["n_heads"]
        size = self.context
        angles = np.arange(size)[:, None] * (1.0 / 10000.0 ** (np.arange(0, self.hd, 2) / self.hd))
        # la cle calcule en FP16 : les entrees partent en demi-precision, deux fois moins d'octets sur le fil
        # (une vingtaine de millisecondes par pas de gagnee), sans rien changer au resultat
        self.cos = np.cos(angles).repeat(2, 1)[None].astype(np.float16)
        self.sin = np.sin(angles).repeat(2, 1)[None].astype(np.float16)
        self.mask = np.full((1, 1, size + 1), -1e4, np.float16)
        self.tok = tokenizer if isinstance(tokenizer, Tokenizer) else \
            Tokenizer(tokenizer or fetch(*TOKENIZER, os.path.join(CACHE, "tokenizer.bin")), self.cfg["vocab_size"])
        # La memoire de la conversation est cote moteur : le pas n'en envoie que les cles et valeurs du jeton
        # precedent (rendues par le pas d'avant), a ecrire dans la ligne qui est la leur (step).
        self.memoire = [nom + str(layer) for layer in range(self.cfg["n_layers"]) for nom in ("K", "V")]
        self.dernieres = {}

    @property
    def max_context(self):
        return self.context

    def load(self, batch=1):
        """Le reseau du pas pour `batch` textes : charge une fois par taille, d'un dossier d'export par taille."""
        if batch not in self._models:
            folder = self.folder if batch == self.batch else self.folder.with_name(self.folder.name + "-B%d" % batch)
            if not (folder / "llm.json").is_file():
                export(self.checkpoint, folder, self.context, batch)
            self._models[batch] = self._engine.load(str(folder), key="%s-%d" % (folder.name, batch))
        return self._models[batch]

    def close(self):
        for model in self._models.values():
            model.unload()
        self._models.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _ids(self, ranks):
        """Des rangs du classifieur aux identifiants des jetons (identite, sans liste des jetons du corpus)."""
        return self.token_ids[ranks] if self.token_ids is not None else np.asarray(ranks)

    def step(self, tokens, position):
        """Un jeton par ligne (une liste), a une meme position : les logits du jeton suivant [B, vocabulaire], et la
        duree du pas du cote du moteur (ms).

        La memoire de la conversation est cote moteur (Model.infer, rows) : le pas n'envoie que les cles et
        les valeurs du jeton precedent, a ecrire en ligne position - 1 ; celles du jeton courant reviennent
        avec l'etat cache, pour le pas suivant.
        """
        rows = len(tokens)
        # valides : les positions passees (lignes 0..position-1 du cache) et la courante (concatenee en ligne T)
        self.mask[0, 0, :position] = 0.0
        self.mask[0, 0, position:self.context] = -1e4
        self.mask[0, 0, self.context] = 0.0
        entrees = dict(x=self.embedding[tokens][None].astype(np.float16), cos=self.cos[:, position:position + 1],
                       sin=self.sin[:, position:position + 1], masque=self.mask)
        if position:  # les lignes du jeton precedent s'ecrivent ; au premier pas, les anciennes sont masquees
            entrees.update(self.dernieres)
            outputs, ms = self.load(rows).infer(entrees, rows=dict((name, position - 1) for name in self.memoire))
        else:
            outputs, ms = self.load(rows).infer(entrees, keep=self.memoire)
        self.dernieres = dict((name, outputs[name.lower()]) for name in self.memoire)  # k0..v5 : les sorties du pas
        h = np.asarray(outputs["h"][0], np.float32)
        return (h / np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + 1e-5) * self.norm) @ self.classifier.T, ms

    def _pick_rows(self, logits, ids, finis, position, top_k, temperature, rng, guide, textes):
        """Le jeton suivant de chaque ligne : parmi les top_k meilleurs (0 : tous), apres ce que le guide a contre
        chacun. Le plus probable a temperature 0 ; sinon un tirage, de meme loi, parmi les CANDIDATS meilleurs."""
        if temperature <= 0 and not top_k and guide is None:
            return self._ids(logits.argmax(1))
        k = min(max(top_k, CANDIDATS) if guide is not None else top_k or CANDIDATS, logits.shape[1])
        top = np.argpartition(-logits, k - 1, axis=1)[:, :k]
        score = np.take_along_axis(logits, top, 1).astype(np.float64)
        if guide is not None:  # une ligne encore dans son debut, ou terminee, n'est pas montree au guide
            for i in range(len(ids)):
                if position + 1 >= len(ids[i]) and not finis[i]:
                    score[i] += np.asarray(guide(self._ids(top[i]).tolist(), textes[i]), np.float64)
        if top_k and top_k < k:
            score[np.arange(len(ids))[:, None], np.argsort(-score, 1)[:, top_k:]] = -np.inf
        pick = score.argmax(1) if temperature <= 0 else (score / temperature + rng.gumbel(size=score.shape)).argmax(1)
        return self._ids(top[np.arange(len(ids)), pick])

    def _batch_stream(self, prompts, max_tokens, temperature, seed, top_k, guide):
        """B textes en parallele : un pas de decodage calcule les B lignes ensemble. Rend (ligne, morceau de texte)
        a chaque jeton ecrit. La cle calcule le pas de decodage, l'ordinateur encode et choisit les jetons."""
        rows, rng = len(prompts), np.random.default_rng(seed)
        ids = [self.tok.encode(prompt) for prompt in prompts]
        if any(len(row) > self.context for row in ids):
            raise ValueError("un debut depasse les %d jetons de contexte du reseau (ncs1 llm --context, ou export(..., context=...))"
                             % self.context)
        textes = list(prompts)
        seqs, produits, finis = [row[:1] for row in ids], [[] for _ in ids], [False] * rows
        attente = [b""] * rows  # octets d'un caractere pas encore entier, par ligne (voir Tokenizer.decode)
        if self._engine is not None:
            self.load(rows)  # le reseau de cette taille est charge, s'il ne l'etait pas : hors chronometre
        durees, debut = [], None
        for position in range(self.context):
            if debut is None:  # le premier pas qui ecrit : ce qui precede lit le debut donne
                debut = time.perf_counter()
            logits, ms = self.step([seq[-1] for seq in seqs], position)
            durees.append(ms)
            suivants = self._pick_rows(logits, ids, finis, position, top_k, temperature, rng, guide, textes)
            for i, seq in enumerate(seqs):
                if position + 1 < len(ids[i]):
                    seq.append(ids[i][position + 1])
                    continue                                    # encore dans le debut donne
                if finis[i]:
                    continue
                if int(suivants[i]) == BOS:                     # le modele termine le texte
                    finis[i] = True
                    continue
                seq.append(int(suivants[i]))
                produits[i].append(seq[-1])
                self.tok.en_attente, attente[i] = attente[i], b""
                piece = self.tok.decode(seq[-2], seq[-1])
                attente[i], self.tok.en_attente = self.tok.en_attente, b""
                textes[i] += piece
                yield i, piece
            if all(finis) or all(len(row) >= max_tokens for row in produits):
                break
        seconds = time.perf_counter() - debut
        total = sum(len(row) for row in produits)
        single = rows == 1
        self.last = dict(tokens=len(produits[0]) if single else [len(row) for row in produits], batch=rows, steps=len(durees),
                         ids=produits[0] if single else produits,
                         seconds=seconds, tok_s=total / seconds if seconds else 0.0,
                         ms=float(np.median(durees)) if durees else 0.0,
                         finished=finis[0] if single else finis,
                         prompt_tokens=len(ids[0]) - 1 if single else [len(row) - 1 for row in ids])

    def stream(self, prompt, max_tokens=80, temperature=0.0, seed=None, top_k=0, guide=None):
        """La suite d'un texte, morceau par morceau (un generateur) : ce que generate() rend, au fil de l'eau."""
        with self.lock:
            for _, piece in self._batch_stream([prompt], max_tokens, temperature, seed, top_k, guide):
                yield piece

    def generate(self, prompt, max_tokens=80, temperature=0.0, seed=None, stream=None, top_k=0, guide=None):
        """La suite d'un texte, jeton par jeton. stream(piece) recoit le texte au fil de l'eau ; temperature 0 donne
        toujours la meme suite. top_k restreint le choix aux k meilleurs jetons (0 : tous) ; guide (load_guide) dit
        ce que chaque candidat a contre lui avant le choix."""
        morceaux = []
        with self.lock:
            for _, piece in self._batch_stream([prompt], max_tokens, temperature, seed, top_k, guide):
                morceaux.append(piece)
                if stream:
                    stream(piece)
        return "".join(morceaux)

    def generate_batch(self, prompts, max_tokens=80, temperature=0.8, seed=None, top_k=0, guide=None):
        """Plusieurs suites a la fois : un meme pas de decodage fait avancer tous les textes d'un jeton, au lieu
        d'un appel par texte. Rend la suite de chaque debut, dans l'ordre."""
        outs = [""] * len(prompts)
        with self.lock:
            for row, piece in self._batch_stream(list(prompts), max_tokens, temperature, seed, top_k, guide):
                outs[row] += piece
        return outs

    def count(self, text):
        """Le nombre de jetons d'un texte (son debut compris)."""
        return len(self.tok.encode(text))
