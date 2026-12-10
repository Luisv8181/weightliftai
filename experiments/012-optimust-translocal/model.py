"""Optimust Translocal: model backends.

Two backends share one method, ask_json(system, user) -> dict:

- OllamaBackend talks to a local Ollama server (default model gemma4:e4b).
- MockBackend is a deterministic stand-in built from the Library. It exists
  only so the plumbing, the judge and the scorer can be tested without a
  model. Its answers say nothing about how Gemma will do.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request

DEFAULT_MODEL = os.environ.get("TRANSLOCAL_MODEL", "gemma4:e4b")
DEFAULT_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")


class ModelError(RuntimeError):
    """The model could not be reached or did not return usable JSON."""


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply.

    Small models sometimes wrap JSON in prose or code fences, so this tries
    the whole string first and then the outermost {...} span.
    """
    text = text.strip()
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            value = json.loads(text[start : end + 1])
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass
    raise ModelError("model reply was not a JSON object: " + text[:200])


class OllamaBackend:
    name = "ollama"

    def __init__(self, model: str = DEFAULT_MODEL, host: str = DEFAULT_HOST,
                 temperature: float = 0.2, timeout: int = 180):
        self.model = model
        self.host = host.rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.temperature = temperature
        self.timeout = timeout

    def describe(self) -> dict:
        return {"backend": self.name, "model": self.model, "host": self.host,
                "temperature": self.temperature}

    def _chat(self, system: str, user: str, think_off: bool = True,
              temperature: float | None = None) -> str:
        payload_in = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "options": {"temperature": self.temperature if temperature is None else temperature},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if think_off:
            payload_in["think"] = False  # keep replies short; dropped below if refused
        body = json.dumps(payload_in).encode("utf-8")
        request = urllib.request.Request(
            self.host + "/api/chat", data=body,
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as reply:
                payload = json.loads(reply.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:300]
            if think_off and error.code == 400 and "think" in detail.lower():
                return self._chat(system, user, think_off=False, temperature=temperature)
            raise ModelError(f"Ollama answered {error.code}: {detail}") from error
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            raise ModelError(
                f"could not reach Ollama at {self.host}. Is it running, and has "
                f"'{self.model}' been pulled? ({error})") from error
        return payload.get("message", {}).get("content", "")

    def ask_json(self, system: str, user: str, temperature: float | None = None) -> dict:
        last_error: Exception | None = None
        for _ in range(2):  # one retry: small models occasionally emit broken JSON
            try:
                return extract_json(self._chat(system, user, temperature=temperature))
            except ModelError as error:
                last_error = error
                if "could not reach" in str(error) or "answered" in str(error):
                    break
        raise ModelError(str(last_error))


class MockBackend:
    """Deterministic stand-in. Reads the role from the system prompt's first line."""

    name = "mock"
    model = "mock"

    def __init__(self, library: list[dict] | None = None, delay: float = 0.0):
        self.library = library or []
        self.delay = delay  # seconds per call, so the screen's progress is visible

    def describe(self) -> dict:
        return {"backend": self.name, "model": self.model}

    def ask_json(self, system: str, user: str, temperature: float | None = None) -> dict:
        if self.delay:
            time.sleep(self.delay)
        role = system.splitlines()[0].strip().upper()
        data = json.loads(user[user.index("{"):])
        if role.startswith("ROLE: READER"):
            return self._read(data)
        if role.startswith("ROLE: TRANSLATOR"):
            return self._translate(data, temperature or 0.0)
        if role.startswith("ROLE: CRITIC"):
            return self._criticise(role, data)
        raise ModelError("mock backend got an unknown role: " + role)

    def _read(self, data: dict) -> dict:
        phrase = data["phrase"]
        readings = []
        for entry in data.get("library", []):
            if len(entry.get("senses", [])) < 2:
                continue
            for sense in entry["senses"][:2]:
                readings.append({
                    "meaning": sense["meaning"],
                    "tone": sense.get("tone", "neutral"),
                    "move": "explained" if entry.get("no_direct_equivalent") else "adapted",
                    "rendering": f"[mock] {phrase} -> {sense['meaning']}",
                    "confirm": f"[mock] {sense['meaning']}",
                    "risk": bool(sense.get("risk")),
                    "_weight": sense.get("_w", 5),
                })
            break
        if not readings:
            glosses = [s["meaning"] for e in data.get("library", []) for s in e.get("senses", [])]
            readings.append({
                "meaning": "; ".join(glosses) or "plain statement",
                "tone": "neutral", "move": "literal",
                "rendering": f"[mock] {phrase}", "risk": False, "_weight": 9,
            })
        return {"readings": readings}

    def _translate(self, data: dict, temperature: float = 0.0) -> dict:
        """One answer, no doubt: the heaviest Library sense, or the phrase as it is.
        Run hot (temperature above 0.5) it takes the runner-up sense when the
        second is close enough, so two runs can disagree the way a real model might."""
        senses = [(s.get("_w", 5), s, e) for e in data.get("library", []) for s in e.get("senses", [])]
        senses.sort(key=lambda item: item[0], reverse=True)
        if temperature > 0.5 and len(senses) > 1 and senses[1][0] >= 3:
            senses = senses[1:]
        if not senses:
            return {"rendering": f"[mock] {data['phrase']}", "meaning": "plain statement",
                    "tone": "neutral", "move": "literal", "risk": False}
        _, sense, entry = senses[0]
        return {"rendering": f"[mock] {data['phrase']} -> {sense['meaning']}",
                "meaning": sense["meaning"], "tone": sense.get("tone", "neutral"),
                "move": "explained" if entry.get("no_direct_equivalent") else "adapted",
                "risk": bool(sense.get("risk"))}

    def _criticise(self, role: str, data: dict) -> dict:
        scores = []
        for index, reading in enumerate(data["readings"]):
            score = int(reading.get("_weight", 5))
            if "RISK" in role and reading.get("risk"):
                score = max(score, 6)
            scores.append({"reading": index, "plausibility": score,
                           "risk": bool(reading.get("risk")) if "RISK" in role else False,
                           "why": "mock"})
        return {"scores": scores}


# ---------------------------------------------------------------- translator

LANG_CODES = {"spanish": "es", "english": "en", "español": "es", "inglés": "en"}

TRANSLATEGEMMA_PROMPT = (
    "You are a professional {src} ({src_code}) to {tgt} ({tgt_code}) translator. Your goal is to "
    "accurately convey the meaning and nuances of the original {src} text while adhering to {tgt} "
    "grammar, vocabulary, and cultural sensitivities.\n"
    "Produce only the {tgt} translation, without any additional explanations or commentary. "
    "Please translate the following {src} text into {tgt}:\n\n\n{text}")


def lang_code(name: str) -> str:
    return LANG_CODES.get(name.strip().lower(), name.strip().lower()[:2])


class TranslateGemmaBackend:
    """A translator-only model: text in, one translation out. It cannot read the
    Library, the profiles or a JSON instruction, so it only fills the one-answer step."""

    name = "translategemma"

    def __init__(self, model: str = "translategemma", host: str = DEFAULT_HOST, timeout: int = 120):
        self.model, self.timeout = model, timeout
        self.host = host.rstrip("/") if host.startswith("http") else "http://" + host.rstrip("/")

    def describe(self) -> dict:
        return {"translator": self.name, "model": self.model}

    def translate(self, text: str, source: str, target: str, temperature: float | None = None) -> str:
        prompt = TRANSLATEGEMMA_PROMPT.format(src=source, src_code=lang_code(source), tgt=target,
                                              tgt_code=lang_code(target), text=text)
        body = {"model": self.model, "stream": False,
                "messages": [{"role": "user", "content": prompt}]}
        if temperature is not None:
            body["options"] = {"temperature": temperature}
        request = urllib.request.Request(self.host + "/api/chat", data=json.dumps(body).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as reply:
                payload = json.loads(reply.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            raise ModelError(f"Ollama answered {error.code} for {self.model}: "
                             f"{error.read().decode('utf-8', 'replace')[:300]}") from error
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            raise ModelError(f"could not reach Ollama at {self.host}. Has '{self.model}' been pulled? "
                             f"({error})") from error
        text_out = payload.get("message", {}).get("content", "").strip()
        if not text_out:
            raise ModelError(f"{self.model} returned an empty translation")
        return text_out


class MockTranslator:
    """Stand-in for a translator that never sees the Library: it renders words
    as a standard dictionary would, so it disagrees on community words."""

    name = "mock-translator"

    def describe(self) -> dict:
        return {"translator": self.name, "model": "mock"}

    def translate(self, text: str, source: str, target: str, temperature: float | None = None) -> str:
        return f"[mock-tg] {text}"


def make_translator(spec: str | None, mock: bool = False):
    """None means: the main model does its own translating."""
    if not spec:
        return None
    return MockTranslator() if mock else TranslateGemmaBackend(model=spec)


def make_backend(mock: bool = False, model: str | None = None,
                 library: list[dict] | None = None, mock_delay: float = 0.0):
    if mock:
        return MockBackend(library, delay=mock_delay)
    return OllamaBackend(model=model or DEFAULT_MODEL)


_ACCENTS = str.maketrans("áéíóúüñ", "aeiouun")


def normalise(text: str) -> str:
    """Lowercase, strip accents and punctuation, collapse spaces."""
    text = text.lower().translate(_ACCENTS)
    text = text.replace("'", "").replace("’", "")
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()
