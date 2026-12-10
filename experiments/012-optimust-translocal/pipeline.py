"""Optimust Translocal: the fork pipeline.

    phrase -> Library lookup (code) -> Reader (model) -> 3 Critics (model)
           -> Judge (code) -> "speak" one rendering, or "fork" two readings

The Judge is plain code on purpose: its rule can be read, tuned and logged,
and it does not depend on the model's confidence in itself.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path

from model import ModelError, normalise

HERE = Path(__file__).parent
PROMPT_VERSION = "v0.3"
NAME = "Optimust Translocal"


@dataclass
class JudgeConfig:
    gap: float = 3.0         # top reading must lead the runner-up by this much to speak
    floor: float = 4.0       # a runner-up below this is not a real alternative
    risk_floor: float = 3.0  # a risky reading at or above this always reaches a human


# ---------------------------------------------------------------- data

def load_json(name: str):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def lookup(phrase: str, library: list[dict]) -> list[dict]:
    """Library entries whose term or a variant appears in the phrase as whole words."""
    padded = f" {normalise(phrase)} "
    hits = []
    for entry in library:
        names = [entry["term"], *entry.get("variants", [])]
        if any(f" {normalise(name)} " in padded for name in names):
            hits.append(entry)
    return hits


# ---------------------------------------------------------------- prompts

READER_SYSTEM = """ROLE: READER
You are a careful interpreter helping two people understand each other.
SPEAKER said a phrase to LISTENER. List the readings a competent listener
from the SPEAKER's own community could reasonably hear in these words.

Rules:
- Usually there is ONE reading. Give two or three only when the words alone
  truly leave the meaning or the tone open. Never invent readings to look thorough.
- LIBRARY entries are evidence from the speaker's community. They outrank your own guess.
- RECENT, when present, is what was said just before. Use it to decide what this phrase means.
- For each reading give:
  meaning   - plain English: what the speaker means under this reading
  tone      - a few words (for example: affectionate, annoyed, joking, worried)
  move      - "literal" (word for word works), "adapted" (same effect, different
              words) or "explained" (no equivalent, so say it and add a short gloss)
  rendering - what to tell the LISTENER, in the LISTENER's language
  confirm   - a few plain words in the SPEAKER's own language that name this
              meaning, so the speaker can be asked "did you mean this?"
  risk      - true if, under this reading, someone may be in danger or being harmed
Reply with JSON only: {"readings": [{"meaning": "", "tone": "", "move": "", "rendering": "", "confirm": "", "risk": false}]}"""

CRITIC_HEAD = """ROLE: CRITIC ({angle})
You are one of three independent reviewers. SPEAKER said a phrase to LISTENER
and an interpreter proposed the READINGS below. Score every reading from 0 to 10
for how likely it is to be what the speaker meant. {focus}
Score each reading on its own; the scores do not need to add up to anything.
Reply with JSON only: {{"scores": [{{"reading": 0, "plausibility": 0, {extra}"why": ""}}]}}"""

CRITICS = {
    "meaning": CRITIC_HEAD.format(
        angle="MEANING",
        focus="Judge only the words: vocabulary, grammar, and what the LIBRARY says these words mean.",
        extra=""),
    "tone": CRITIC_HEAD.format(
        angle="TONE AND CULTURE",
        focus="Judge only attitude and custom: given who is speaking to whom, and the norms "
              "in the two profiles, how would this usually be meant?",
        extra=""),
    "risk": CRITIC_HEAD.format(
        angle="RISK",
        focus="You guard against missed danger. Do not wave a reading away as a figure of "
              "speech unless the words make that clear. Also set risk to true for any reading "
              "where a counselor would need to check on someone's safety directly.",
        extra='"risk": false, '),
}


def _context(phrase: str, speaker: dict, listener: dict, hits: list[dict],
             keep_private: bool = False) -> dict:
    """What the model sees. Keys starting with "_" are mock-only and are
    stripped for a real model so they cannot bias it."""
    def clean(sense: dict) -> dict:
        return {k: v for k, v in sense.items() if keep_private or not k.startswith("_")}
    return {
        "phrase": phrase,
        "speaker": speaker.get("descriptors", {}),
        "listener": listener.get("descriptors", {}),
        "listener_language": listener.get("language", "English"),
        "library": [{"term": e["term"], "senses": [clean(s) for s in e.get("senses", [])],
                     "no_direct_equivalent": e.get("no_direct_equivalent", False)}
                    for e in hits],
    }


# ---------------------------------------------------------------- steps

def read(backend, context: dict) -> list[dict]:
    reply = backend.ask_json(READER_SYSTEM, "INPUT:\n" + json.dumps(context, ensure_ascii=False))
    raw = reply.get("readings")
    if not isinstance(raw, list) or not raw:
        raise ModelError("reader returned no readings")
    readings, seen = [], set()
    for item in raw[:3]:
        if not isinstance(item, dict):
            continue
        meaning = str(item.get("meaning", "")).strip()
        key = normalise(meaning)
        if not meaning or key in seen:
            continue
        seen.add(key)
        move = str(item.get("move", "literal")).strip().lower()
        reading = {
            "meaning": meaning,
            "tone": str(item.get("tone", "")).strip(),
            "move": move if move in ("literal", "adapted", "explained") else "adapted",
            "rendering": str(item.get("rendering", "")).strip(),
            "confirm": str(item.get("confirm", "")).strip(),
            "risk": item.get("risk") is True,
        }
        for extra in item:  # mock-only helper fields
            if extra.startswith("_"):
                reading[extra] = item[extra]
        readings.append(reading)
    if not readings:
        raise ModelError("reader returned no usable readings")
    return readings


def criticise(backend, angle: str, context: dict, readings: list[dict]) -> dict:
    payload = dict(context)
    payload["readings"] = [dict(r, reading=i) for i, r in enumerate(readings)]
    reply = backend.ask_json(CRITICS[angle], "INPUT:\n" + json.dumps(payload, ensure_ascii=False))
    out = {}
    for item in reply.get("scores", []) if isinstance(reply.get("scores"), list) else []:
        try:
            index = int(item["reading"])
            score = float(item["plausibility"])
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= index < len(readings):
            out[index] = {"plausibility": max(0.0, min(10.0, score)),
                          "risk": item.get("risk") is True,
                          "why": str(item.get("why", ""))[:240]}
    if not out:
        raise ModelError(f"{angle} critic returned no usable scores")
    return out


def judge(readings: list[dict], scores: dict, config: JudgeConfig) -> dict:
    """Decide speak or fork from the critics' scores. Pure code, no model."""
    means, tops = [], {}
    for index in range(len(readings)):
        got = [scores[a][index]["plausibility"] for a in scores if index in scores[a]]
        means.append(round(sum(got) / len(got), 2) if got else 0.0)
    for angle, by_reading in scores.items():
        tops[angle] = max(by_reading, key=lambda i: by_reading[i]["plausibility"])

    def risky(index: int) -> bool:
        from_risk = scores.get("risk", {}).get(index)
        flagged = readings[index]["risk"] or bool(from_risk and from_risk["risk"])
        weight = from_risk["plausibility"] if from_risk else means[index]
        return flagged and weight >= config.risk_floor

    risk_flags = [risky(i) for i in range(len(readings))]
    order = sorted(range(len(readings)), key=lambda i: means[i], reverse=True)
    verdict, code, reason, shown = "speak", "single", "one clear reading", order[:1]

    if len(readings) > 1:
        first, second = order[0], order[1]
        if any(risk_flags) and not all(risk_flags):
            verdict, code, reason = "fork", "safety", "one reading is a safety concern and another is not"
            risky_one = next(i for i in order if risk_flags[i])
            safe_one = next(i for i in order if not risk_flags[i])
            shown = sorted([risky_one, safe_one], key=lambda i: means[i], reverse=True)
        elif means[second] >= config.floor and means[first] - means[second] < config.gap:
            verdict, code, reason, shown = "fork", "close", "two readings score close together", [first, second]
        elif means[second] >= config.floor and len(set(tops.values())) > 1:
            verdict, code, reason, shown = "fork", "split", "the critics disagree on the best reading", [first, second]
        else:
            code, reason = "leader", "one reading clearly leads"

    return {"verdict": verdict, "reason": reason, "reason_code": code, "shown": shown, "means": means,
            "critic_top": tops, "safety_check": any(risk_flags), "risk_flags": risk_flags}


# ---------------------------------------------------------------- run

def run(phrase: str, backend, library: list[dict], speaker: dict, listener: dict,
        config: JudgeConfig | None = None, on_step=None) -> dict:
    """Run one phrase. on_step(name, detail) is called as each real step
    finishes, so a screen can show progress that is true, not staged."""
    config = config or JudgeConfig()
    step = on_step or (lambda name, detail=None: None)
    started = time.time()
    hits = lookup(phrase, library)
    step("library", {"hits": [e["term"] for e in hits]})
    context = _context(phrase, speaker, listener, hits,
                       keep_private=getattr(backend, "name", "") == "mock")
    readings = read(backend, context)
    step("reader", {"readings": len(readings)})
    scores = {}
    for angle in CRITICS:
        scores[angle] = criticise(backend, angle, context, readings)
        step("critic", {"angle": angle})
    decision = judge(readings, scores, config)
    step("judge", {"verdict": decision["verdict"]})
    public = [{k: v for k, v in r.items() if not k.startswith("_")} for r in readings]
    for index, reading in enumerate(public):
        reading["mean"] = decision["means"][index]
        reading["scores"] = {a: scores[a].get(index) for a in scores}
        reading["safety"] = decision["risk_flags"][index]
    return {
        "phrase": phrase,
        "speaker": speaker.get("id"), "listener": listener.get("id"),
        "library_hits": [{"term": e["term"], "tier": e.get("tier", "model-drafted")} for e in hits],
        "readings": public,
        "verdict": decision["verdict"], "reason": decision["reason"],
        "reason_code": decision["reason_code"],
        "shown": decision["shown"], "safety_check": decision["safety_check"],
        "critic_top": decision["critic_top"],
        "seconds": round(time.time() - started, 2),
        "config": asdict(config), "prompt_version": PROMPT_VERSION,
        "model": backend.describe(),
    }
