"""Optimust Translocal: the tool and the lab, on one local page.

    python app.py                 # open http://localhost:8000 (Gemma through Ollama)
    python app.py --mock          # same page, built-in stand-in instead of a model
    python app.py --say "Ese tipo es un tíguere."   # one phrase in the terminal
    python app.py --arch speculative                 # which architecture the page starts on

Standard library only. Nothing leaves this computer: the page talks to this
script, and this script talks to Ollama on localhost.
"""

from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from model import ModelError, make_backend
from lab import ARCHS, choices_summary, latest_lab, run_arch
from model import make_translator
from pipeline import NAME, JudgeConfig, load_json

HERE = Path(__file__).parent
STATE: dict = {}


def reply(handler: BaseHTTPRequestHandler, status: int, body, kind="application/json") -> None:
    data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", kind + "; charset=utf-8")
    handler.send_header("Content-Length", str(len(data)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(data)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:  # keep the terminal quiet
        return

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            reply(self, 200, (HERE / "ui.html").read_bytes(), "text/html")
        elif self.path == "/api/meta":
            reply(self, 200, {
                "name": NAME,
                "model": STATE["backend"].describe(),
                "translator": STATE["translator"].describe() if STATE["translator"] else None,
                "profiles": [{"id": p["id"], "label": p["label"], "language": p.get("language", "")}
                             for p in STATE["profiles"].values()],
                "samples": [t["phrase"] for t in STATE["tests"]],
                "config": vars(STATE["config"]),
                "archs": list(ARCHS), "arch": STATE["arch"],
            })
        elif self.path == "/api/lab":
            reply(self, 200, {"lab": latest_lab(), "choices": choices_summary()})
        else:
            reply(self, 404, {"error": "not found"})

    def stream_run(self, arch: str, phrase: str, speaker: dict, listener: dict) -> None:
        """Send one JSON line per finished step, then the result (or an error)."""
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()  # HTTP/1.0: the stream ends when the connection closes

        def send(event: dict) -> None:
            self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))
            self.wfile.flush()

        try:
            result = run_arch(arch, phrase, STATE["backend"], STATE["library"], speaker, listener,
                              STATE["config"], translator=STATE["translator"],
                         on_step=lambda name, detail=None: send({"step": name, **(detail or {})}))
            send({"result": result})
        except ModelError as error:
            send({"error": str(error)})
        except (BrokenPipeError, ConnectionResetError):
            pass  # the page was closed mid-run

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError):
            return reply(self, 400, {"error": "bad request"})

        if self.path == "/api/run":
            phrase = str(body.get("phrase", "")).strip()
            if not phrase:
                return reply(self, 400, {"error": "Type a phrase first."})
            if len(phrase) > 400:
                return reply(self, 400, {"error": "Keep it to one or two sentences."})
            profiles = STATE["profiles"]
            speaker = profiles.get(body.get("speaker")) or profiles["dominican-teen"]
            listener = profiles.get(body.get("listener")) or profiles["us-school-counselor"]
            arch = body.get("arch") if body.get("arch") in ARCHS else STATE["arch"]
            return self.stream_run(arch, phrase, speaker, listener)

        if self.path == "/api/label":
            record = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                      "phrase": body.get("phrase"), "label": body.get("label"),
                      "who": "speaker" if body.get("who") == "speaker" else "listener",
                      "note": str(body.get("note", ""))[:500], "result": body.get("result")}
            with open(HERE / "labels.jsonl", "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            return reply(self, 200, {"saved": True})

        reply(self, 404, {"error": "not found"})


def show(result: dict) -> None:
    print(f"\n{result['phrase']}")
    print(f"  -> {result['verdict'].upper()}: {result['reason']}"
          + ("   [check safety directly]" if result["safety_check"] else ""))
    for index in result["shown"]:
        reading = result["readings"][index]
        print(f"     ({reading['mean'] if reading['mean'] is not None else '  - ':>4}) {reading['rendering']}")
        print(f"            means: {reading['meaning']}  | tone: {reading['tone']}")
    print(f"  {result['seconds']}s, {result['model'].get('model')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--mock", action="store_true", help="use the built-in stand-in, not a model")
    parser.add_argument("--model", help="Ollama model tag (default gemma4:e4b)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--say", help="run one phrase in the terminal and exit")
    parser.add_argument("--arch", default="council", choices=list(ARCHS))
    parser.add_argument("--translator", help="translator-only model for the one-answer step, "
                        "for example translategemma")
    args = parser.parse_args()

    library = load_json("library.json")
    STATE.update(
        library=library,
        profiles={p["id"]: p for p in load_json("profiles.json")},
        tests=load_json("testset.json"),
        # the stand-in answers instantly, so on the page it pauses briefly per
        # step to let the progress be seen; --say and the tests stay instant
        backend=make_backend(mock=args.mock, model=args.model, library=library,
                             mock_delay=0.0 if args.say else 0.45),
        config=JudgeConfig(), arch=args.arch,
        translator=make_translator(args.translator, mock=args.mock),
    )

    if args.say:
        profiles = STATE["profiles"]
        try:
            show(run_arch(args.arch, args.say, STATE["backend"], library, profiles["dominican-teen"],
                          profiles["us-school-counselor"], STATE["config"], translator=STATE["translator"]))
        except ModelError as error:
            raise SystemExit(f"Stopped: {error}")
        return

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"{NAME} is running: http://localhost:{args.port}")
    print(f"Model: {STATE['backend'].describe()}")
    if STATE["translator"]:
        print(f"Translator: {STATE['translator'].describe()}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
