# -*- coding: utf-8 -*-
"""La page du modele de langage (ncs1 web), lancee sur un port libre et interrogee comme un navigateur le ferait.

    python bench/web_check.py [--device MYRIAD|CPU|MOCK] [--log journal]

Le serveur est un autre processus : il tient la cle, celui-ci ne lui parle que par http : la page, la sante, les
prereglages, et l'ecriture au fil de l'eau (evenements envoyes par le serveur) d'une ou plusieurs variantes.
"""
import argparse
import json
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent.parent
CONNU = ", there was a little girl named Lily. She loved to play outside in the sunshine."  # glouton, apres « Once upon a time »
ok = True


def check(name, good, detail=""):
    global ok
    ok &= bool(good)
    print(("REUSSI" if good else "ECHEC ") + "  " + name + (": " + detail if detail else ""), flush=True)


def get(port, path, timeout=600):
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d%s" % (port, path), timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def events(port, body):
    req = urllib.request.Request("http://127.0.0.1:%d/generate" % port, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    out, done = [], False
    with urllib.request.urlopen(req, timeout=600) as r:
        assert r.headers.get("Content-Type", "").startswith("text/event-stream")
        for line in r:
            line = line.decode("utf-8").strip()
            if line.startswith("data: "):
                out.append(json.loads(line[6:]))
                if out[-1].get("type") in ("done", "error"):
                    done = True
    return out, done


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="MYRIAD", choices=("MYRIAD", "CPU", "MOCK"))
    ap.add_argument("--log", default=os.path.join(tempfile.gettempdir(), "ncs1-page.log"))
    a = ap.parse_args()
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    presets = pathlib.Path(a.log).with_name("ncs1-presets-essai.json")
    presets.write_text(json.dumps([dict(name="Le parc", prompt="One day, Lily went to the |"), dict(nom="Un chien", debut="There was a dog named |")]),
                         encoding="utf-8")
    log = open(a.log, "w", encoding="utf-8")
    srv = subprocess.Popen([sys.executable, "-u", "-m", "ncs1", "web", "--port", str(port), "--device", a.device, "--presets", str(presets)],
                           stdout=log, stderr=subprocess.STDOUT, cwd=str(HERE))
    try:
        st, health = time.perf_counter(), None
        while time.perf_counter() - st < 300:
            try:
                _, raw = get(port, "/health", timeout=5)
                health = json.loads(raw)
                break
            except Exception:  # noqa: BLE001 - le serveur ne repond pas encore
                if srv.poll() is not None:
                    break
                time.sleep(0.5)
        check("la page est servie, moteur pret", health is not None and health.get("status") == "ok",
              json.dumps(dict((k, health.get(k)) for k in ("model", "device", "presets")), ensure_ascii=False) if health
              else "sorti avec %s : voir %s" % (srv.poll(), a.log))
        if health is None:
            print("ECHEC")
            sys.exit(1)
        code, page = get(port, "/")
        check("/ donne la page (html, en francais)", code == 200 and b"<html lang=\"fr\">" in page and "Écrire la suite".encode("utf-8") in page,
              "%d octets" % len(page))
        code, raw = get(port, "/presets")
        liste = json.loads(raw)
        check("/presets : les deux formats de fichier se lisent", code == 200 and [p["name"] for p in liste] == ["Le parc", "Un chien"]
              and liste[1]["prompt"] == "There was a dog named |", json.dumps(liste, ensure_ascii=False))
        check("/health nomme les préréglages", health.get("presets") == ["Le parc", "Un chien"], str(health.get("presets")))

        ev, fini = events(port, dict(prompt="Once upon a time", temperature=0, max_tokens=25, n=1, seed=0, top_k=0))
        texte = "".join(e["text"] for e in ev if e.get("type") == "piece")
        dernier = ev[-1]
        check("une suite au fil de l'eau : le texte connu, morceau par morceau, puis la fin", fini and dernier.get("type") == "done"
              and texte.startswith(CONNU[:40]) and dernier.get("tokens") == 25 and dernier.get("batch") == 1,
              "%d evenements, %r, %s jetons/s" % (len(ev), texte[:50], round(dernier.get("tok_s", 0), 1)))
        ev, fini = events(port, dict(prompt="Once upon a time", temperature=0.8, max_tokens=12, n=3, seed=3, top_k=40))
        texte = "".join(e["text"] for e in ev if e.get("type") == "piece")
        dernier = ev[-1]
        check("trois variantes d'un meme pas : trois lignes ecrites, un compte rendu cumule", fini and dernier.get("type") == "done"
              and dernier.get("batch") == 3 and sum(dernier.get("tokens", [])) == 36 and len(texte) > 60,
              "%d evenements, %s jetons en %s s, %s jetons/s cumules" % (len(ev), dernier.get("tokens"), dernier.get("wall_s"), round(dernier.get("tok_s", 0), 1)))
        code, raw = get(port, "/health")
        check("/health dit que la cle est libre apres", json.loads(raw).get("busy") is False)
        code, raw = get(port, "/rien")
        check("une route inconnue repond 404", code == 404)
        req = urllib.request.Request("http://127.0.0.1:%d/generate" % port, data=json.dumps(dict(prompt="  ")).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=30)
            code = 200
        except urllib.error.HTTPError as e:
            code = e.code
        check("un debut vide est refuse avec 400", code == 400, str(code))
        print("REUSSI" if ok else "ECHECS", flush=True)
    finally:
        srv.terminate()
        try:
            srv.wait(20)
        except Exception:  # noqa: BLE001
            srv.kill()
        log.close()
        presets.unlink(missing_ok=True)
    sys.exit(0 if ok else 1)
