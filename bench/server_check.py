# -*- coding: utf-8 -*-
"""Le serveur au format OpenAI (ncs1 serve), lance sur un port libre et interroge comme un client le ferait.

    python bench/server_check.py [--device MYRIAD|CPU|MOCK] [--log journal]

Le serveur est un autre processus : il tient la cle, celui-ci ne lui parle que par http. Sur la cle, le moteur
est tue en cours de route (son conteneur) : le serveur doit refuser une generation, puis repartir tout seul.
"""
import argparse
import json
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent.parent
GLOUTON = dict(prompt="Once upon a time", max_tokens=40, temperature=0)
# ce que le modele glouton ecrit apres ce debut : identique sur la cle et sur la cle simulee (30 novembre 2026)
CONNU = ", there was a little girl named Lily. She loved to play outside in the sunshine. One day, she saw a big, red ball in the sky. It was the sun!"

ok = True


def check(name, good, detail=""):
    global ok
    ok &= bool(good)
    print(("REUSSI" if good else "ECHEC ") + "  " + name + (": " + detail if detail else ""), flush=True)


def call(port, path, body=None, timeout=600):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def events(port, path, body):
    """Les evenements envoyes par le serveur d'une reponse au fil de l'eau, en objets, jusqu'a [DONE]."""
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    out, done = [], False
    with urllib.request.urlopen(req, timeout=600) as r:
        assert r.headers.get("Content-Type", "").startswith("text/event-stream"), r.headers.get("Content-Type")
        for line in r:
            line = line.decode("utf-8").strip()
            if line == "data: [DONE]":
                done = True
                break
            if line.startswith("data: "):
                out.append(json.loads(line[6:]))
    return out + [dict(done=done)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="MYRIAD", choices=("MYRIAD", "CPU", "MOCK"), help="celui du serveur (defaut : la cle)")
    ap.add_argument("--log", default=os.path.join(tempfile.gettempdir(), "ncs1-serveur.log"), help="ou va le journal du serveur")
    a = ap.parse_args()
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    log = open(a.log, "w", encoding="utf-8")
    srv = subprocess.Popen([sys.executable, "-u", "-m", "ncs1", "serve", "--port", str(port), "--warm", "3", "--device", a.device],
                           stdout=log, stderr=subprocess.STDOUT, cwd=str(HERE))
    try:
        st, health = time.perf_counter(), None
        while time.perf_counter() - st < 300:
            try:
                _, health = call(port, "/health", timeout=5)
                break
            except Exception:  # noqa: BLE001 - le serveur ne repond pas encore
                if srv.poll() is not None:
                    break
                time.sleep(0.5)
        check("le serveur repond a /health, pret", health is not None and health.get("status") == "ok",
              json.dumps(dict((k, health.get(k)) for k in ("model", "device", "engine")), ensure_ascii=False) if health
              else "sorti avec %s : voir %s" % (srv.poll(), a.log))
        if health is None:
            print("ECHEC"); sys.exit(1)
        modele = health["model"]
        check("le modele porte le nom attendu", modele.startswith("tinystories15m"), modele)
        _, m = call(port, "/v1/models")
        check("/v1/models nomme le modele", m.get("object") == "list" and [d["id"] for d in m["data"]] == [modele], str(m))

        st = time.perf_counter()
        (code, r) = call(port, "/v1/completions", GLOUTON)
        ms = (time.perf_counter() - st) * 1e3
        texte = r["choices"][0]["text"]
        check("/v1/completions, glouton : le texte connu sur ce debut", code == 200 and texte == CONNU,
              "%.0f ms, usage %s, fin %s" % (ms, r.get("usage"), r["choices"][0]["finish_reason"]))
        check("completions : prompt et jetons ecrits comptes", r["usage"]["completion_tokens"] == 40 and
              r["usage"]["total_tokens"] == r["usage"]["prompt_tokens"] + 40, str(r["usage"]))
        (code, r) = call(port, "/v1/completions", dict(GLOUTON, max_tokens=12, echo=True))
        check("completions avec echo : le debut vient en tete", code == 200 and r["choices"][0]["text"].startswith("Once upon a time" + CONNU[:20]))
        (code, r) = call(port, "/v1/completions", dict(GLOUTON, max_tokens=1000))
        check("completions : max_tokens est borne par le contexte", code == 200 and r["choices"][0]["finish_reason"] in ("stop", "length")
              and r["usage"]["prompt_tokens"] + r["usage"]["completion_tokens"] <= health["context"], str(r["usage"]))

        debuts = ["Once upon a time, there was a little girl named Lily.", "Once upon a time, there was a small dog named Max.",
                  "Once upon a time, there was a big cat named Sue."]
        st = time.perf_counter()
        (code, r) = call(port, "/v1/completions", dict(prompt=debuts, max_tokens=30, temperature=0.0))
        check("completions avec trois debuts : trois histoires, ecrites ensemble", code == 200 and len(r["choices"]) == 3 and
              all(c["text"].strip() for c in r["choices"]) and [c["index"] for c in r["choices"]] == [0, 1, 2],
              "%.0f ms ; usage %s" % ((time.perf_counter() - st) * 1e3, r.get("usage")))

        (code, r) = call(port, "/v1/chat/completions", dict(messages=[dict(role="system", content="You write stories for children."),
                                                                     dict(role="user", content="Once upon a time")], max_tokens=30, temperature=0))
        msg = r["choices"][0]["message"]
        check("/v1/chat/completions : un message d'assistant", code == 200 and msg.get("role") == "assistant" and
              msg["content"].startswith(CONNU[:30]) and r["object"] == "chat.completion", repr(msg.get("content", "")[:90]))
        (code, r) = call(port, "/v1/chat/completions", dict(messages=[dict(role="user", content="Once upon a time")], max_tokens=0))
        check("conversation : max_tokens nul donne au moins un jeton", code == 400 or (code == 200 and r["usage"]["completion_tokens"] >= 1), str(code))

        ev = events(port, "/v1/completions", dict(GLOUTON, stream=True, stream_options=dict(include_usage=True)))
        texte = "".join(c.get("text", "") for e in ev if e.get("object") == "text_completion.chunk" for c in e.get("choices", []))
        fins = [c["finish_reason"] for e in ev for c in e.get("choices", []) if c.get("finish_reason")]
        usages = [e["usage"] for e in ev if e.get("usage")]
        check("completions au fil de l'eau : le meme texte, par morceaux, puis [DONE]", ev[-1]["done"] and texte == CONNU and
              fins[-1] in ("stop", "length") and usages[-1]["completion_tokens"] == 40,
              "%d evenements, fin %s, usage %s" % (len(ev) - 1, fins[-1] if fins else None, usages[-1] if usages else None))
        ev = events(port, "/v1/chat/completions", dict(messages=[dict(role="user", content="Once upon a time")], max_tokens=25, temperature=0, stream=True))
        texte = "".join(c["delta"].get("content", "") for e in ev if e.get("object") == "chat.completion.chunk" for c in e.get("choices", []))
        premier = ev[0]["choices"][0]["delta"]
        check("conversation au fil de l'eau : le role, puis le texte, puis [DONE]", ev[-1]["done"] and premier.get("role") == "assistant"
              and texte.startswith(CONNU[:25]), "%d evenements, texte %r" % (len(ev) - 1, texte[:40]))

        (code, r) = call(port, "/v1/completions", dict(prompt="Once upon a time", max_tokens=30, temperature=1.2, seed=7))
        x = r["choices"][0]["text"]
        (code2, r2) = call(port, "/v1/completions", dict(prompt="Once upon a time", max_tokens=30, temperature=1.2, seed=7))
        (code3, r3) = call(port, "/v1/completions", dict(prompt="Once upon a time", max_tokens=30, temperature=1.2, seed=8))
        check("tirage : une graine donne la meme histoire, une autre une autre", code == code2 == code3 == 200 and
              x == r2["choices"][0]["text"] and x != r3["choices"][0]["text"], "graine 7 : %r\n      graine 8 : %r" % (x[:70], r3["choices"][0]["text"][:70]))

        try:
            from openai import OpenAI  # le client officiel, quand il est installe : ce que la plupart des outils utilisent
        except ImportError:
            print("INFO   le paquet openai n'est pas installe : le client officiel n'a pas ete essaye (pip install openai)")
        else:
            client = OpenAI(base_url="http://127.0.0.1:%d/v1" % port, api_key="none")
            ids = [m.id for m in client.models.list().data]
            check("client openai : models.list()", ids == [modele], str(ids))
            c = client.completions.create(model=modele, prompt="Once upon a time", max_tokens=30, temperature=0)
            check("client openai : completions.create()", c.choices[0].text.startswith(CONNU[:30]) and c.usage.completion_tokens == 30,
                  "%r, usage %d+%d" % (c.choices[0].text[:50], c.usage.prompt_tokens, c.usage.completion_tokens))
            m = client.chat.completions.create(model=modele, messages=[dict(role="user", content="Once upon a time")], max_tokens=20, temperature=0)
            check("client openai : chat.completions.create()", m.choices[0].message.role == "assistant" and
                  m.choices[0].message.content.startswith(CONNU[:20]), repr(m.choices[0].message.content[:60]))
            texte = "".join(p.choices[0].delta.content or "" for p in client.chat.completions.create(
                model=modele, messages=[dict(role="user", content="Once upon a time")], max_tokens=20, temperature=0, stream=True) if p.choices)
            check("client openai : chat.completions.create(stream=True)", texte.startswith(CONNU[:20]), repr(texte[:60]))
            c = client.completions.create(model=modele, prompt=["Once upon a time", "One day, a small cat"], max_tokens=15, temperature=0)
            check("client openai : completions.create() avec deux debuts", len(c.choices) == 2 and all(x.text.strip() for x in c.choices),
                  "usage %d jetons" % c.usage.total_tokens)

        sorties, erreurs = [None] * 4, []

        def une(i):
            try:
                sorties[i] = call(port, "/v1/completions", dict(prompt="Once upon a time, story number %d:" % i, max_tokens=25,
                                                                temperature=0.9, seed=i))[1]["choices"][0]["text"]
            except Exception as e:  # noqa: BLE001
                erreurs.append(repr(e))
        fils = [threading.Thread(target=une, args=(i,)) for i in range(4)]
        st = time.perf_counter()
        for f in fils:
            f.start()
        for f in fils:
            f.join(600)
        check("quatre demandes a la fois : toutes repondues, une generation a la fois", not erreurs and all(o and o.strip() for o in sorties)
              and all(sorties[i] != sorties[j] for i in range(4) for j in range(i + 1, 4)),
              "%.0f ms a elles quatre" % ((time.perf_counter() - st) * 1e3) + (", erreurs %s" % erreurs[:2] if erreurs else ""))
        (code, r) = call(port, "/v1/completions", dict(prompt="", max_tokens=5))
        check("un debut vide est refuse avec 400", code == 400, r.get("error", {}).get("message", ""))
        (code, r) = call(port, "/v1/rien", {})
        check("une route inconnue repond 404", code == 404)

        if a.device == "MYRIAD":
            subprocess.run(["docker", "kill", "ncs1-engine-%d" % srv.pid], capture_output=True)
            st = time.perf_counter()
            (code, r) = call(port, "/v1/completions", dict(GLOUTON, max_tokens=10))
            check("le moteur meurt : la generation est refusee (503), le serveur continue", code == 503, "%s en %.0f ms" % (r.get("error", {}).get("message", "")[:90], (time.perf_counter() - st) * 1e3))
            st = time.perf_counter()
            (code, r) = call(port, "/v1/completions", dict(GLOUTON, max_tokens=20))
            check("le serveur repart tout seul : le meme texte, 200", code == 200 and r["choices"][0]["text"].startswith(CONNU[:20]),
                  "%.1f s" % (time.perf_counter() - st))

        (code, r) = call(port, "/v1/completions", dict(GLOUTON, max_tokens=20))
        check("toujours la meme histoire apres tout", code == 200 and r["choices"][0]["text"].startswith(CONNU[:20]))
        _, health = call(port, "/health")
        print("REUSSI" if ok else "ECHECS", flush=True)
        print("derniere generation : %s" % json.dumps(health.get("last"), ensure_ascii=False))
    finally:
        srv.terminate()
        try:
            srv.wait(20)
        except Exception:  # noqa: BLE001
            srv.kill()
        log.close()
    sys.exit(0 if ok else 1)
