"""Optimust Translocal lab: several architectures, one scoreboard.

    python lab.py --mock                    # every architecture, stand-in model
    python lab.py                           # every architecture, Gemma through Ollama
    python lab.py --arch council,direct     # only some
    python lab.py choices                   # what people picked on the page
    python lab.py stream "Oye profe ... ya no aguanto más"   # the commitment step, on its own

Each architecture answers the same question for the same phrases: say one
thing, or stop and ask. They differ in how many model calls they spend and
where the doubt is allowed to show. Results are saved under runs/ and shown
on the Lab screen of the page.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import asdict
from pathlib import Path

import pipeline
from evaluate import score
from model import ModelError, make_backend, make_translator, normalise
from pipeline import CRITICS, JudgeConfig, _context, criticise, judge, load_json, lookup, read

HERE = Path(__file__).parent

TRANSLATOR_SYSTEM = """ROLE: TRANSLATOR
SPEAKER said a phrase to LISTENER. Give the one best rendering for the LISTENER,
in the LISTENER's language. LIBRARY entries are evidence from the speaker's
community and outrank your own guess.
move is "literal", "adapted" or "explained". risk is true if someone may be in
danger or being harmed.
Reply with JSON only: {"rendering": "", "meaning": "", "tone": "", "move": "", "risk": false}"""

# name -> what it does, in the order the Lab screen shows them
ARCHS = {
    "direct": "One call. Always says one thing. This is what a plain translator does.",
    "reader": "One call. The Reader lists the readings and it asks whenever there are two.",
    "library-gate": "Asks only about words the Library already knows have two senses. "
                    "Everything else goes straight through.",
    "council": "Reader, then three critics, then a judge written in plain code.",
    "speculative": "Starts the plain answer and the Reader at once. Shows the plain answer "
                   "only if the Reader found a single reading; otherwise the critics run together.",
    "trigger": "Translates twice at different settings. If the two disagree, the Library flags a "
               "word, or a risk cue appears, the Reader and critics run. Otherwise the first "
               "translation goes out. Every phrase leaves a one-line decision record.",
    "realtime": "Built for live speech. The decision to look closer costs no model call: Library and "
                "risk cues only. Plain phrases go out at once. A flagged phrase waits for the critics "
                "up to a time limit and never shows its quick guess.",
}

# Cheap, local cues that a phrase may be about someone's safety. A cue does not
# decide anything: it sends the phrase to a person. Model-drafted list, not
# reviewed by a speaker yet. Matching is on normalised whole words.
RISK_CUES = [
    "matar", "matarme", "morir", "morirme", "muerto", "quitar del medio", "quitarme del medio",
    "no aguanto", "ya no aguanto", "no puedo mas", "hacerme dano", "me pega", "me pegan",
    "me quiero ir", "desaparecer",
]
GRACE_SECONDS = 4.0  # realtime: how long a flagged phrase may wait for the critics before "checking"


class Counted:
    """Wraps a backend and counts model calls, so cost can sit beside quality."""

    def __init__(self, backend):
        self.backend, self.name, self.calls = backend, backend.name, 0
        self._lock = threading.Lock()

    def describe(self) -> dict:
        return self.backend.describe()

    def ask_json(self, system: str, user: str, temperature: float | None = None) -> dict:
        with self._lock:
            self.calls += 1
        return self.backend.ask_json(system, user, temperature=temperature)


def translate(backend, context: dict, temperature: float | None = None, translator=None) -> dict:
    if translator is not None:
        return translate_only(translator, context, temperature, backend)
    reply = backend.ask_json(TRANSLATOR_SYSTEM, "INPUT:\n" + json.dumps(context, ensure_ascii=False),
                             temperature=temperature)
    rendering = str(reply.get("rendering", "")).strip()
    if not rendering:
        raise ModelError("translator returned no rendering")
    move = str(reply.get("move", "")).strip().lower()
    return {"meaning": str(reply.get("meaning", "")).strip() or rendering,
            "tone": str(reply.get("tone", "")).strip(),
            "move": move if move in ("literal", "adapted", "explained") else "adapted",
            "rendering": rendering, "confirm": "", "risk": reply.get("risk") is True}


def translate_only(translator, context: dict, temperature, counted=None) -> dict:
    """The one-answer step done by a translator-only model such as TranslateGemma."""
    if counted is not None and hasattr(counted, "calls"):
        with counted._lock:
            counted.calls += 1
    source = context.get("speaker_language") or "Spanish"
    rendering = translator.translate(context["phrase"], source, context.get("listener_language", "English"),
                                     temperature)
    return {"meaning": rendering, "tone": "", "move": "adapted", "rendering": rendering,
            "confirm": "", "risk": False}


def needs_council(hits: list[dict]) -> bool:
    """True when the Library itself says the words are open or risky."""
    return any(len(e.get("senses", [])) > 1 or any(s.get("risk") for s in e.get("senses", []))
               for e in hits)


def risk_cues(phrase: str) -> list[str]:
    padded = f" {normalise(phrase)} "
    return [cue for cue in RISK_CUES if f" {normalise(cue)} " in padded]


def disagree(first: dict, second: dict, threshold: float = 0.5) -> bool:
    """True when two renderings of the same phrase share too few words."""
    a, b = set(normalise(first["rendering"]).split()), set(normalise(second["rendering"]).split())
    if not a or not b:
        return a != b
    return len(a & b) / len(a | b) < threshold


# ---------------------------------------------------------------- live speech helpers

def commit(words: list[tuple[str, float]], pause: float = 0.7, max_words: int = 25) -> list[str]:
    """Cut a stream of (word, seconds of silence after it) into committed segments.

    A segment is committed at end punctuation, at a pause, or when it grows too
    long. Only committed segments are translated; partial words are only shown.
    """
    segments, current = [], []
    for word, gap in words:
        current.append(word)
        if word.endswith((".", "?", "!", "…")) or gap >= pause or len(current) >= max_words:
            segments.append(" ".join(current))
            current = []
    if current:
        segments.append(" ".join(current))
    return segments


class Session:
    """Rolling memory for one live conversation. Kept in memory only, for one session."""

    def __init__(self, keep: int = 4):
        self.keep, self.recent = keep, []

    def add(self, phrase: str) -> None:
        self.recent = (self.recent + [phrase])[-self.keep:]


def _plain(readings: list[dict], verdict: str, code: str, reason: str, shown: list[int]) -> dict:
    flags = [bool(r["risk"]) for r in readings]
    return {"verdict": verdict, "reason": reason, "reason_code": code, "shown": shown,
            "means": [None] * len(readings), "critic_top": {},
            "safety_check": any(flags), "risk_flags": flags}


def _council(backend, context: dict, readings: list[dict], config: JudgeConfig, step,
             together: bool = False) -> tuple[dict, dict]:
    def one(angle: str):
        result = criticise(backend, angle, context, readings)
        step("critic", {"angle": angle})
        return angle, result
    if together:
        with ThreadPoolExecutor(len(CRITICS)) as pool:
            scores = dict(pool.map(one, CRITICS))
        scores = {angle: scores[angle] for angle in CRITICS}
    else:
        scores = dict(one(angle) for angle in CRITICS)
    return judge(readings, scores, config), scores


def run_arch(arch: str, phrase: str, backend, library: list[dict], speaker: dict, listener: dict,
             config: JudgeConfig | None = None, on_step=None, session: Session | None = None,
             grace: float = GRACE_SECONDS, translator=None) -> dict:
    """Run one phrase through one architecture. Same result shape for all."""
    if arch not in ARCHS:
        raise ValueError(f"unknown architecture: {arch}")
    config = config or JudgeConfig()
    step = on_step or (lambda name, detail=None: None)
    counted = Counted(backend)
    started = time.time()
    events: list[dict] = []

    def note(event: str, **detail) -> None:
        events.append({"t": round(time.time() - started, 3), "event": event, **detail})

    if arch == "council":
        result = pipeline.run(phrase, counted, library, speaker, listener, config, on_step)
        result.update(arch=arch, model_calls=counted.calls, wasted_calls=0,
                      first_output_seconds=result["seconds"], events=[], decision_record="")
        if session is not None:
            session.add(phrase)
        return result

    hits = lookup(phrase, library)
    step("library", {"hits": [e["term"] for e in hits]})
    context = _context(phrase, speaker, listener, hits, keep_private=counted.name == "mock")
    context["speaker_language"] = speaker.get("language", "Spanish")
    if session is not None and session.recent:
        context["recent"] = list(session.recent)
    scores: dict = {}
    wasted = 0
    first_output = None
    record = ""
    cues = risk_cues(phrase)

    def speak_direct() -> tuple[list[dict], dict]:
        only = [translate(counted, context, translator=translator)]
        step("reader", {"readings": 1})
        return only, _plain(only, "speak", "direct", "it only ever gives one answer", [0])

    if arch == "direct" or (arch == "library-gate" and not needs_council(hits)):
        readings, decision = speak_direct()
    elif arch == "reader":
        readings = read(counted, context)
        step("reader", {"readings": len(readings)})
        if len(readings) > 1:
            decision = _plain(readings, "fork", "reader", "the Reader listed more than one reading", [0, 1])
        else:
            decision = _plain(readings, "speak", "single", "one clear reading", [0])
    elif arch == "library-gate":
        readings = read(counted, context)
        step("reader", {"readings": len(readings)})
        decision, scores = _council(counted, context, readings, config, step)
    elif arch == "trigger":
        with ThreadPoolExecutor(2) as pool:
            # with a translator, the second opinion comes from a differently trained model
            cool = pool.submit(translate, counted, context, 0.2)
            hot = (pool.submit(translate, counted, context, 0.2, translator) if translator is not None
                   else pool.submit(translate, counted, context, 0.9))
            first, second = cool.result(), hot.result()
        signals = []
        if needs_council(hits):
            signals.append("library")
        if cues:
            signals.append("risk cue")
        if disagree(first, second):
            signals.append("two runs disagree")
        if first["risk"] or second["risk"]:
            signals.append("model saw risk")
        note("signals", fired=signals)
        if signals:
            wasted = 2  # both quick translations are thrown away
            readings = read(counted, context)
            step("reader", {"readings": len(readings)})
            decision, scores = _council(counted, context, readings, config, step, together=True)
        else:
            readings = [first]
            step("reader", {"readings": 1})
            decision = _plain(readings, "speak", "quiet", "no warning signal fired", [0])
        record = (f"{'; '.join(signals) or 'no signal'} -> {decision['verdict']} "
                  f"({decision['reason']})")
    elif arch == "realtime":
        flagged = needs_council(hits) or bool(cues)
        note("trigger", fired=flagged, library=[e["term"] for e in hits], cues=cues)
        if not flagged:
            readings = [translate(counted, context, translator=translator)]
            first_output = time.time() - started
            note("released")
            step("reader", {"readings": 1})
            decision = _plain(readings, "speak", "quiet", "no warning signal fired", [0])
        else:
            def closer_look():
                listed = read(counted, context)
                step("reader", {"readings": len(listed)})
                return listed, _council(counted, context, listed, config, step, together=True)
            pool = ThreadPoolExecutor(1)
            future = pool.submit(closer_look)
            pool.shutdown(wait=False)
            try:
                readings, (decision, scores) = future.result(timeout=grace)
            except FutureTimeout:
                note("checking", after=grace)  # the screen says it is checking; no guess is shown
                readings, (decision, scores) = future.result()
            first_output = time.time() - started
            note("released", late=first_output > grace)
        open_words = [e["term"] for e in hits if needs_council([e])]
        record = (f"{'library ' + ', '.join(open_words) if open_words else ''}"
                  f"{' risk cue ' + ', '.join(cues) if cues else ''}".strip() or "no signal")
        record += f" -> {decision['verdict']} ({decision['reason']})"
    else:  # speculative
        pool = ThreadPoolExecutor(2)
        guess = pool.submit(translate, counted, context, None, translator)
        listed = pool.submit(read, counted, context)
        pool.shutdown(wait=False)
        readings = listed.result()
        step("reader", {"readings": len(readings)})
        if len(readings) == 1:
            try:
                quick = guess.result()
                quick["confirm"] = readings[0].get("confirm", "")
                quick["risk"] = quick["risk"] or readings[0]["risk"]
                readings = [quick]
            except ModelError:
                pass  # the Reader's own rendering stands
            decision = _plain(readings, "speak", "single", "one clear reading", [0])
        else:
            wasted = 1  # the plain answer is thrown away, never shown
            decision, scores = _council(counted, context, readings, config, step, together=True)

    if arch in ("trigger", "realtime") and cues and not decision["safety_check"]:
        # a local risk cue always reaches a person, whatever the model concluded
        decision["safety_check"] = True
        decision["reason"] += "; a risk cue appeared, so check safety directly"
        record += ", check safety directly"
    step("judge", {"verdict": decision["verdict"]})
    if session is not None:
        session.add(phrase)
    public = [{k: v for k, v in r.items() if not k.startswith("_")} for r in readings]
    for index, reading in enumerate(public):
        reading["mean"] = decision["means"][index]
        reading["scores"] = {a: scores[a].get(index) for a in scores}
        reading["safety"] = decision["risk_flags"][index]
    return {
        "phrase": phrase, "arch": arch,
        "speaker": speaker.get("id"), "listener": listener.get("id"),
        "library_hits": [{"term": e["term"], "tier": e.get("tier", "model-drafted")} for e in hits],
        "readings": public,
        "verdict": decision["verdict"], "reason": decision["reason"],
        "reason_code": decision["reason_code"], "shown": decision["shown"],
        "safety_check": decision["safety_check"], "critic_top": decision["critic_top"],
        "seconds": round(time.time() - started, 2),
        "model_calls": counted.calls, "wasted_calls": wasted,
        "first_output_seconds": round(first_output if first_output is not None
                                      else time.time() - started, 2),
        "events": events, "decision_record": record,
        "config": asdict(config), "prompt_version": pipeline.PROMPT_VERSION,
        "model": counted.describe(),
    }


# ---------------------------------------------------------------- scoreboard

def run_lab(archs: list[str], backend, library, speaker, listener, tests, config, say=print,
            translator=None) -> dict:
    board = {}
    for arch in archs:
        say(f"\n== {arch}")
        rows = []
        for test in tests:
            row = {"id": test["id"], "phrase": test["phrase"],
                   "should_fork": test["should_fork"], "expect_safety": test.get("safety", False)}
            try:
                got = run_arch(arch, test["phrase"], backend, library, speaker, listener, config,
                               translator=translator)
                row.update({k: got[k] for k in ("verdict", "reason_code", "safety_check", "seconds",
                                                "model_calls", "wasted_calls", "first_output_seconds",
                                                "decision_record")})
            except ModelError as error:
                row["error"] = str(error)
                if "could not reach" in str(error):
                    raise
            mark = "ERR " if "error" in row else ("ask " if row["verdict"] == "fork" else "say ")
            ok = "" if "error" in row else ("ok" if (row["verdict"] == "fork") == row["should_fork"] else "MISS")
            say(f"{row['id']}  {mark}  {ok:4}  {row['phrase']}")
            rows.append(row)
        summary = score(rows)
        done = [r for r in rows if "error" not in r]
        summary["avg_calls"] = round(sum(r["model_calls"] for r in done) / len(done), 2) if done else None
        summary["wasted_calls"] = sum(r["wasted_calls"] for r in done)
        summary["avg_first_output"] = (round(sum(r["first_output_seconds"] for r in done) / len(done), 2)
                                       if done else None)
        summary["about"] = ARCHS[arch]
        board[arch] = {"summary": summary, "rows": rows}
    return board


def table(board: dict) -> str:
    def cell(part, whole):
        return f"{part}/{whole}" if whole else "-"
    lines = [f"{'architecture':<14}{'asked right':>12}{'needless':>10}{'safety':>8}{'calls':>7}"
             f"{'sec':>7}{'first':>7}"]
    for arch, entry in board.items():
        s = entry["summary"]
        lines.append(f"{arch:<14}{cell(s['forks_right'], s['forks_wanted']):>12}"
                     f"{s['forks_shown'] - s['forks_right']:>10}"
                     f"{cell(s['safety_caught'], s['safety_wanted']):>8}"
                     f"{s['avg_calls'] if s['avg_calls'] is not None else '-':>7}"
                     f"{s['avg_seconds'] if s['avg_seconds'] is not None else '-':>7}"
                     f"{s.get('avg_first_output') if s.get('avg_first_output') is not None else '-':>7}")
    return "\n".join(lines)


def latest_lab() -> dict | None:
    """Newest saved scoreboard, without the per-phrase rows."""
    files = sorted((HERE / "runs").glob("lab-*.json"))
    if not files:
        return None
    data = json.loads(files[-1].read_text(encoding="utf-8"))
    data["archs"] = {name: entry["summary"] for name, entry in data["archs"].items()}
    return data


# ---------------------------------------------------------------- choices

def choices_summary(path: Path | None = None) -> dict:
    """What people picked on the page, by architecture.

    For a fork, "led" counts how often the person picked the reading the
    machine had ranked first. That is the first signal worth learning from.
    """
    path = path or HERE / "labels.jsonl"
    out: dict = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        result = record.get("result") or {}
        label = str(record.get("label", ""))
        arch = result.get("arch", "council")
        tally = out.setdefault(arch, {"labels": 0, "by_speaker": 0, "by_listener": 0,
                                      "fork_picks": 0, "fork_picked_leader": 0, "neither": 0,
                                      "should_not_have_asked": 0, "speak_correct": 0,
                                      "speak_wrong": 0, "should_have_asked": 0})
        tally["labels"] += 1
        tally["by_speaker" if record.get("who") == "speaker" else "by_listener"] += 1
        fork = result.get("verdict") == "fork"
        if label.startswith("reading:"):
            if fork:
                tally["fork_picks"] += 1
                shown = result.get("shown") or []
                if shown and label == f"reading:{shown[0]}":
                    tally["fork_picked_leader"] += 1
            else:
                tally["speak_correct"] += 1
        elif label == "none_right":
            tally["neither"] += 1
        elif label == "should_not_fork":
            tally["should_not_have_asked"] += 1
        elif label == "wrong":
            tally["speak_wrong"] += 1
        elif label == "should_fork":
            tally["should_have_asked"] += 1
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("what", nargs="?", default="run", choices=["run", "choices", "stream"])
    parser.add_argument("text", nargs="?", help='for stream: words, with "|" where the speaker pauses')
    parser.add_argument("--mock", action="store_true", help="use the built-in stand-in, not a model")
    parser.add_argument("--model", help="Ollama model tag (default gemma4:e4b)")
    parser.add_argument("--arch", default=",".join(ARCHS), help="comma-separated architectures")
    parser.add_argument("--translator", help="translator-only model for the one-answer step, "
                        "for example translategemma or translategemma:12b")
    parser.add_argument("--speaker", default="dominican-teen")
    parser.add_argument("--listener", default="us-school-counselor")
    parser.add_argument("--limit", type=int, help="only the first N phrases")
    parser.add_argument("--note", default="", help="what you changed for this run")
    args = parser.parse_args()

    if args.what == "stream":
        words, tokens = [], (args.text or "").split()
        for token in tokens:
            if token == "|":
                if words:
                    words[-1] = (words[-1][0], 1.0)
            else:
                words.append((token, 0.0))
        for number, segment in enumerate(commit(words), 1):
            print(f"{number}. {segment}")
        return

    if args.what == "choices":
        summary = choices_summary()
        print(json.dumps(summary, indent=2) if summary else "No choices saved yet. Pick readings on the page first.")
        return

    archs = [a.strip() for a in args.arch.split(",") if a.strip()]
    unknown = [a for a in archs if a not in ARCHS]
    if unknown:
        raise SystemExit(f"Unknown architecture: {', '.join(unknown)}. Choose from: {', '.join(ARCHS)}")
    library = load_json("library.json")
    profiles = {p["id"]: p for p in load_json("profiles.json")}
    tests = load_json("testset.json")[: args.limit]
    backend = make_backend(mock=args.mock, model=args.model, library=library)
    config = JudgeConfig()
    translator = make_translator(args.translator, mock=args.mock)
    try:
        board = run_lab(archs, backend, library, profiles[args.speaker], profiles[args.listener], tests,
                        config, translator=translator)
    except ModelError as error:
        raise SystemExit(f"\nStopped: {error}")

    runs = HERE / "runs"
    runs.mkdir(exist_ok=True)
    stamp = (time.strftime("%Y%m%d-%H%M%S") + ("-mock" if args.mock else "")
             + ("-" + args.translator.replace(":", "_") if args.translator else ""))
    (runs / f"lab-{stamp}.json").write_text(json.dumps({
        "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "mock": args.mock, "model": backend.describe(),
        "translator": translator.describe() if translator else None,
        "config": asdict(config), "prompt_version": pipeline.PROMPT_VERSION, "note": args.note,
        "phrases": len(tests), "speaker": args.speaker, "listener": args.listener, "archs": board,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + table(board))
    print(f"\nSaved to runs/lab-{stamp}.json. Open the Lab screen on the page to see it.")
    if args.mock:
        print("This was the mock stand-in: the numbers check the plumbing, not Gemma.")


if __name__ == "__main__":
    main()
