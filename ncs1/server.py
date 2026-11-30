"""Un serveur au format OpenAI sur la cle : tout ce qui sait s'adresser a un serveur OpenAI peut l'utiliser.

    python -m ncs1 serve [--port 8472] [--model tinystories15m] [--guide mon_guide.py]
    curl http://127.0.0.1:8472/v1/completions -H "Content-Type: application/json" -d "{\\"prompt\\": \\"Once upon a time\\", \\"max_tokens\\": 60}"
    curl http://127.0.0.1:8472/v1/chat/completions -H "Content-Type: application/json" -d "{\\"messages\\": [{\\"role\\": \\"user\\", \\"content\\": \\"Once upon a time\\"}]}"

Une generation a la fois : la cle n'en fait qu'une, les autres demandes attendent. "stream": true repond au fil
de l'eau (evenements envoyes par le serveur), comme OpenAI. Plusieurs debuts dans une demande, ou "n" suites du
meme debut, s'ecrivent ensemble, d'un meme pas de decodage.

Le modele (un point de controle llama2.c : TinyStories, ou un modele a vous) prolonge un texte, il ne repond pas
aux questions : une demande de conversation devient le texte a prolonger (les contenus des messages, dans
l'ordre, separes par une ligne vide).

Le serveur suit la cle. Debranchee, il le dit dans /health et refuse une generation (503) ; rebranchee, il
repart sur elle tout seul : une session moteur met la cle en route elle-meme, sans tache planifiee ni
administrateur. La cle simulee (NCS1_MOCK=1) ou le processeur du moteur (--device CPU) servent de la meme facon.
"""

import argparse
import json
import pathlib
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import __version__, llm
from .client import Engine, EngineClosed, EngineError

DEFAULT_PORT = 8472
START_TIMEOUT_S = 300.0  # lancement de Docker, mise en route de la cle, chargement : une demande attend au plus ca
RETRY_S = 5.0            # deux tentatives de demarrage sont espaces d'au moins ca
MAX_BATCH = 16  # textes au plus d'un meme pas : au-dela, la cle n'y gagne plus (son calcul grandit d'environ 15 ms par texte)


class Away(RuntimeError):
    """La cle n'est pas la, ou le moteur n'a pas pu demarrer : la generation est refusee."""


def model_id(model, ident=None):
    """Le nom sous lequel les clients demandent le modele : celui du point de controle (stories15M ->
    tinystories15m-ncs1), ou celui donne."""
    if ident:
        return ident
    name = pathlib.Path(model).stem.lower()
    return ("tiny" + name if name.startswith("stories") else name) + "-ncs1"


class Session:
    """Le moteur dans son conteneur et le modele de langage : demarres a la demande, une generation a la fois.

    lock se prend pour une generation : la cle n'en fait qu'une, les autres demandes attendent. guard, pour
    demarrer ou fermer le moteur.
    """

    def __init__(self, model="tinystories15m", tokenizer=None, context=64, guide=None, warm=(), device="MYRIAD",
                 verbose=False, output=None, ident=None):
        self.options = dict(model=model, tokenizer=tokenizer, context=context, guide=guide, device=device, output=output)
        self.warm, self.verbose, self.id = tuple(warm), verbose, model_id(model, ident)
        self.lock, self.guard = threading.Lock(), threading.Lock()
        self.engine = self.model = self.guide = None
        self.tried = float("-inf")  # instant de la derniere tentative de demarrage
        self.started = time.time()

    def stick(self):
        """« ok » : une cle est branchee (le moteur la met en route lui-meme) ; « away » ; « » : rien a regarder
        (cle simulee, ou processeur du moteur). Aucun peripherique n'est ouvert."""
        from . import mock
        if mock.enabled(self.options["device"]) or self.options["device"].upper() != "MYRIAD":
            return ""
        from . import device  # Windows seulement : la cle n'y est regardee qu'ici
        return "ok" if device.list() else "away"

    def get(self, wait=START_TIMEOUT_S):
        """Le modele de langage, son moteur demarre s'il ne l'est pas ; None sans la cle, ou s'il n'a pas pu."""
        if not self.guard.acquire(timeout=wait):
            return None  # un demarrage est deja en cours et n'en finit pas
        try:
            if self.model is None and self.stick() != "away" and time.time() - self.tried >= RETRY_S:
                try:
                    self._start()
                except (EngineError, EngineClosed, OSError) as error:
                    print("le moteur n'a pas demarre : %s" % error, flush=True)
            return self.model
        finally:
            self.guard.release()

    def _start(self):
        from . import mock
        begin, self.tried = time.perf_counter(), time.time()
        options = self.options
        folder, tokenizer = llm.prepare(options["model"], options["context"], options["output"], options["tokenizer"])
        engine = Engine(device=options["device"], verbose=self.verbose)
        engine.start()
        try:
            model = llm.LLM(engine, folder, tokenizer=tokenizer)
            model.load(1)
            for size in self.warm:  # les tailles de lot annoncees : chargees d'avance, la premiere demande n'attend pas
                model.load(size)
            guide = llm.load_guide(options["guide"], model)
        except BaseException:
            engine.close()
            raise
        self.engine, self.model, self.guide = engine, model, guide
        print("%s : %d couches, contexte de %d jetons%s, prets en %.1f s" % (
            model.name, model.cfg["n_layers"], model.context, " ; guide de decodage" if guide is not None else "",
            time.perf_counter() - begin), flush=True)

    def drop(self):
        """La cle s'est arretee ou a ete debranchee : tout fermer, la demande suivante repart de zero."""
        with self.guard:
            engine, self.engine, self.model, self.guide = self.engine, None, None, None
        if engine is not None:
            engine.close()

    def follow(self):
        """La cle est revenue apres une absence : le serveur repart sur elle, sans attendre une demande."""
        if self.model is None and not self.guard.locked() and self.stick() != "away" and time.time() - self.tried >= RETRY_S:
            threading.Thread(target=self.get, name="ncs1-follow", daemon=True).start()

    def health(self):
        """Ce que dit /health : la cle, le modele, la derniere generation."""
        from . import mock
        stick = self.stick()
        body = dict(status="ok" if self.model is not None else "away" if stick == "away" else "starting", stick=stick,
                    model=self.id, context=self.options["context"], guide=self.options["guide"] is not None,
                    guide_loaded=self.guide is not None, busy=self.lock.locked(),
                    engine=self.engine.build if self.engine is not None else None,
                    checkpoint=str(self.model.checkpoint) if self.model is not None else None,
                    uptime_s=round(time.time() - self.started, 1))
        body["device"] = "Intel Neural Compute Stick 1 (Myriad 2)" if stick else \
            "cle simulee (onnxruntime)" if mock.enabled(self.options["device"]) else "processeur du moteur"
        if self.model is not None:
            body["last"] = self.model.last
        self.follow()
        return body


def generate(session, prompts, max_tokens, temperature, seed, top_k, guide):
    """Rend (ligne, morceau de texte) a chaque jeton ecrit.

    L'appelant tient session.lock jusqu'a la fin du generateur : model.last reste celui de cette generation.
    Away sans la cle ; RuntimeError si la cle s'arrete en route (le serveur alors la suit).
    """
    model = session.get()
    if model is None:
        raise Away()
    try:
        for row, piece in model._batch_stream(prompts, max_tokens, temperature, seed, top_k, guide):
            yield row, piece
    except (EngineClosed, EngineError) as error:
        session.drop()
        raise RuntimeError("la cle s'est arretee : %s" % error) from error


def finish(row, last):
    ended = last.get("finished", False)
    return "stop" if (ended[row] if isinstance(ended, list) else ended) else "length"


def refused(message):
    return dict(error=dict(message=message, type="server_error"))


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # connexion tenue : un client garde la sienne pour tout un flux
    server_version = "ncs1/" + __version__
    session = None  # pose par serve()

    def log_message(self, fmt, *args):
        print("%s %s" % (self.log_date_time_string(), fmt % args), flush=True)

    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def events(self):
        """Un flux d'evenements envoyes par le serveur, comme en fait OpenAI."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def event(self, obj):
        self.wfile.write(("data: %s\n\n" % json.dumps(obj, ensure_ascii=False)).encode("utf-8"))
        self.wfile.flush()

    def done(self):
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/health"):
            return self.send(200, self.session.health())
        if path == "/v1/models":
            session = self.session
            return self.send(200, dict(object="list", data=[dict(id=session.id, object="model", created=int(session.started),
                                                                 owned_by="ncs1", context_window=session.options["context"])]))
        self.send(404, dict(error=dict(message="rien ici : %s" % path, type="invalid_request_error")))

    def do_POST(self):
        try:
            self.post()
        except ConnectionError:
            pass  # le client est parti (connexion coupee, reinitialisee, tuyau casse)
        except Exception as error:  # noqa: BLE001 - un bug de ce serveur : le dire, et continuer de servir
            import traceback
            traceback.print_exc()
            try:
                self.send(500, dict(error=dict(message="erreur du serveur : %r" % error, type="server_error")))
            except OSError:
                pass

    def post(self):
        path = self.path.split("?")[0]
        if path not in ("/v1/completions", "/v1/chat/completions"):
            return self.send(404, dict(error=dict(message="rien ici : %s" % path, type="invalid_request_error")))
        session, bad = self.session, dict(type="invalid_request_error")
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            chat = path.endswith("chat/completions")
            if chat:
                prompts = ["\n\n".join(str(m.get("content", "")) for m in body["messages"] if isinstance(m, dict) and m.get("content"))]
            else:
                p = body.get("prompt", "Once upon a time")
                prompts = [str(x["text"] if isinstance(x, dict) else x) for x in p] if isinstance(p, list) else [str(p)]
            n = max(1, min(int(body.get("n", 1)), MAX_BATCH))
            prompts = prompts * n if len(prompts) == 1 else prompts[:MAX_BATCH]
            if not prompts[0].strip():
                return self.send(400, dict(error=dict(message="rien a prolonger", **bad)))
            temperature, top_k, seed = float(body.get("temperature", 1.0)), int(body.get("top_k", 0)), body.get("seed")
            stream, echo = bool(body.get("stream", False)), bool(body.get("echo", False))
            # le guide charge sert, sauf si la demande s'en passe
            guide = session.guide if (session.guide is not None and body.get("guide", True)) else None
            asked = int(body.get("max_tokens", body.get("max_new_tokens", 200)))
        except (ValueError, KeyError, TypeError) as error:
            return self.send(400, dict(error=dict(message="requete invalide : %r" % error, **bad)))
        if session.stick() == "away":
            return self.send(503, refused("la cle est absente : la rebrancher, ce serveur la suit"))
        model = session.get()
        if model is None:
            return self.send(503, refused("le moteur n'a pas pu demarrer : sans Docker, ou sans la cle ? Reessayer."))
        counts = [model.count(p) for p in prompts]
        max_tokens = max(1, min(asked, model.max_context - max(counts)))  # le contexte borne le texte
        cid, created = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24], int(time.time())
        obj = "chat.completion" if chat else "text_completion"
        texts, gens = [""] * len(prompts), [0] * len(prompts)

        def chunk(choices):
            self.event(dict(id=cid, object=obj + ".chunk", created=created, model=session.id, choices=choices))

        with session.lock:  # une generation a la fois
            try:
                if not stream:
                    for row, piece in generate(session, prompts, max_tokens, temperature, seed, top_k, guide):
                        texts[row] += piece
                        gens[row] += 1
                    last = dict(model.last)
                else:
                    self.events()
                    if chat:
                        chunk([dict(index=0, delta=dict(role="assistant", content=""), finish_reason=None)])
                    for row, piece in generate(session, prompts, max_tokens, temperature, seed, top_k, guide):
                        texts[row] += piece
                        gens[row] += 1
                        if chat:
                            chunk([dict(index=0, delta=dict(content=piece), finish_reason=None)])
                        else:
                            chunk([dict(index=row, text=piece, logprobs=None, finish_reason=None)])
                    last = dict(model.last)
            except ConnectionError:
                return  # le client est parti au milieu : la cle est libre
            except Away:
                message = "la cle est absente : la rebrancher, ce serveur la suit"
            except RuntimeError as error:  # la cle s'est arretee : le dire, continuer de servir, la suivre
                message = str(error)
            else:
                if not stream:
                    if chat:
                        choices = [dict(index=0, message=dict(role="assistant", content=texts[0]), logprobs=None, finish_reason=finish(0, last))]
                    else:
                        choices = [dict(text=(prompts[i] if echo else "") + texts[i], index=i, logprobs=None, finish_reason=finish(i, last))
                                  for i in range(len(prompts))]
                    return self.send(200, dict(id=cid, object=obj, created=created, model=session.id, choices=choices,
                                               usage=dict(prompt_tokens=sum(counts), completion_tokens=sum(gens),
                                                          total_tokens=sum(counts) + sum(gens))))
                ends = [dict(index=0, delta={}, finish_reason=finish(0, last))] if chat else \
                    [dict(index=i, text="", logprobs=None, finish_reason=finish(i, last)) for i in range(len(prompts))]
                chunk(ends)
                options = body.get("stream_options")
                if isinstance(options, dict) and options.get("include_usage"):
                    # comme OpenAI : un dernier evenement sans choix porte l'usage, seulement pour qui l'a demande
                    self.event(dict(id=cid, object=obj + ".chunk", created=created, model=session.id, choices=[],
                                    usage=dict(prompt_tokens=sum(counts), completion_tokens=sum(gens),
                                               total_tokens=sum(counts) + sum(gens))))
                return self.done()
            if stream:
                self.event(dict(error=dict(message=message, type="server_error")))
                return self.done()
            self.send(503, refused(message))


def sizes(text):
    """« 4,8 » -> (4, 8) : les tailles de lot a charger d'avance."""
    try:
        return tuple(int(x) for x in (text or "").split(",") if x.strip())
    except ValueError:
        raise SystemExit("--warm attend des tailles de lot separees par des virgules, comme 4,8")


def add_options(parser, port=DEFAULT_PORT):
    """Les options communes aux serveurs (serve, web)."""
    parser.add_argument("--port", type=int, default=port)
    parser.add_argument("--model", default="tinystories15m",
                        help="tinystories15m, tinystories260k, tinystories42m, un point de controle llama2.c, ou un dossier deja traduit")
    parser.add_argument("--tokenizer", help="le vocabulaire (tokenizer.bin de llama2.c par defaut)")
    parser.add_argument("--context", type=int, default=64, help="jetons de contexte du reseau traduit (defaut : 64 ; 256 au plus)")
    parser.add_argument("--guide", help="un fichier Python dont guide(lm) rend un guide de decodage (ncs1.llm.load_guide)")
    parser.add_argument("--warm", default="", help="tailles de lot chargees au demarrage, comme 4,8")
    parser.add_argument("--id", help="le nom du modele pour les clients (defaut : celui du point de controle)")
    parser.add_argument("--output", help="dossier du reseau traduit (traduit de nouveau)")


def session_of(args):
    return Session(model=args.model, tokenizer=args.tokenizer, context=args.context, guide=args.guide, warm=sizes(args.warm),
                   device=args.device, verbose=args.verbose, output=args.output, ident=args.id)


def serve(args):
    """Le serveur au format OpenAI, jusqu'a Ctrl+C. args : celui de la ligne de commande (voir add_options)."""
    for flux in (sys.stdout, sys.stderr):
        flux.reconfigure(encoding="utf-8", errors="replace")  # le texte du modele peut avoir des accents
    session = Handler.session = session_of(args)
    print("ncs1 serve %s : %s sur http://127.0.0.1:%d/v1%s" % (
        __version__, session.id, args.port, " (cle simulee)" if session.stick() == "" and args.device.upper() != "CPU" else ""), flush=True)
    try:
        session.get()  # le moteur demarre tout de suite : la premiere demande n'attend pas
        ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        session.drop()
    return 0
