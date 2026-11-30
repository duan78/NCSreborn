"""Le modele de langage dans une page : un debut a taper, quelques reglages, le texte au fil de l'eau.

    python -m ncs1 web [--port 8473] [--model tinystories15m] [--presets sujets.json] [--guide mon_guide.py]

Puis ouvrir http://127.0.0.1:8473 dans un navigateur. La page ne parle qu'a ce serveur, sur la boucle locale.

Une generation a la fois : la cle n'en fait qu'une, une demande attend la precedente. « Variantes » demande
plusieurs suites du meme debut, ecrites ensemble d'un meme pas de decodage. --presets donne des boutons qui
remplissent la zone de texte : une liste JSON de {"nom", "debut"} (ou {"name", "prompt"} : le format des
prereglages de CoralTPU-Reborn, donc les memes fichiers servent), ou une barre | dans le debut marque ou placer
le curseur. --guide charge un guide de decodage (ncs1.llm.load_guide) : la page a alors une case « Guidé ».

Le serveur suit la cle (ncs1.server) : debranchee, la page le dit et /generate repond 503 ; rebranchee, il
repart sur elle tout seul, et la page revient d'elle-meme.
"""

import json
import pathlib
import sys
import time
from http.server import ThreadingHTTPServer

from . import __version__
from .server import MAX_BATCH, Away, Handler, generate, refused, session_of

DEFAULT_PORT = 8473
PAGE = pathlib.Path(__file__).with_name("data") / "web.html"


class Page(Handler):
    """Les routes de la page ; le reste (envoi, flux d'evenements, erreurs) est celui du serveur d'API."""
    presets = []

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            return self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if path == "/health":
            body = self.session.health()
            body["presets"] = [item.get("name") for item in self.presets]
            return self.send(200, body)
        if path == "/presets":
            return self.send(200, self.presets)
        self.send(404, dict(error=dict(message="rien ici : %s" % path, type="invalid_request_error")))

    def post(self):
        if self.path.split("?")[0] != "/generate":
            return self.send(404, dict(error=dict(message="rien ici : %s" % self.path, type="invalid_request_error")))
        session = self.session
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            prompt = str(body.get("prompt", ""))
            if not prompt.strip():
                return self.send(400, dict(error=dict(message="rien a prolonger", type="invalid_request_error")))
            count = max(1, min(int(body.get("n", 1)), MAX_BATCH))
            temperature, top_k, seed = float(body.get("temperature", 0.0)), int(body.get("top_k", 0)), body.get("seed")
            guide = session.guide if (session.guide is not None and body.get("guide", True)) else None  # le guide charge sert, sauf si la page s'en passe
            asked = int(body.get("max_tokens", 100))
        except (ValueError, TypeError) as error:
            return self.send(400, dict(error=dict(message="requete invalide : %r" % error, type="invalid_request_error")))
        if session.stick() == "away":
            return self.send(503, refused("la cle est absente : la rebrancher, cette page la suit"))
        model = session.get()
        if model is None:
            return self.send(503, refused("le moteur n'a pas pu demarrer : sans Docker, ou sans la cle ? Reessayer."))
        max_tokens = max(1, min(asked, model.max_context - model.count(prompt)))  # le contexte borne le texte
        self.events()
        try:
            with session.lock:  # une generation a la fois
                begin = time.perf_counter()
                for row, piece in generate(session, [prompt] * count, max_tokens, temperature, seed, top_k, guide):
                    self.event(dict(type="piece", row=row, text=piece))
                last = dict(model.last)
        except ConnectionError:
            return  # la page est partie, ou a demande l'arret : la cle est libre
        except (Away, RuntimeError) as error:  # sans la cle, ou la cle s'est arretee en route
            message = str(error) if isinstance(error, RuntimeError) else "la cle est absente : la rebrancher, cette page la suit"
            try:
                self.event(dict(type="error", message=message))
            except OSError:
                pass
            return
        self.event(dict(type="done", wall_s=round(time.perf_counter() - begin, 3), guided=guide is not None, **last))


def run(args):
    """La page, jusqu'a Ctrl+C. args : celui de la ligne de commande (voir add_options)."""
    for flux in (sys.stdout, sys.stderr):
        flux.reconfigure(encoding="utf-8", errors="replace")  # le texte du modele peut avoir des accents
    if args.presets:
        Page.presets = [dict(name=str(item.get("name", item.get("nom", ""))), prompt=str(item.get("prompt", item.get("debut", ""))))
                        for item in json.loads(pathlib.Path(args.presets).read_text(encoding="utf-8-sig"))]
    session = Handler.session = session_of(args)
    print("ncs1 web %s : %s dans un navigateur, http://127.0.0.1:%d%s" % (
        __version__, session.id, args.port,
        " ; cle simulee" if session.stick() == "" and args.device.upper() != "CPU" else ""), flush=True)
    try:
        session.get()  # le moteur demarre tout de suite : la premiere demande n'attend pas
        ThreadingHTTPServer(("127.0.0.1", args.port), Page).serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        session.drop()
    return 0
