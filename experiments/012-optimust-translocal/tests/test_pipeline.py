"""Checks for the parts that are plain code: lookup, the judge, parsing.

    python -m unittest discover -s tests

These use the mock stand-in or hand-written scores. They say nothing about
how well Gemma reads Dominican Spanish; evaluate.py against a real model does.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model import MockBackend, ModelError, extract_json, normalise  # noqa: E402
from pipeline import JudgeConfig, judge, load_json, lookup, read, run  # noqa: E402

LIBRARY = load_json("library.json")
PROFILES = {p["id"]: p for p in load_json("profiles.json")}


def reading(risk=False):
    return {"meaning": "m", "tone": "t", "move": "literal", "rendering": "r", "risk": risk}


def scores(*columns, risk_flags=None):
    """columns: one (meaning, tone, risk) tuple per reading."""
    out = {"meaning": {}, "tone": {}, "risk": {}}
    for index, (m, t, r) in enumerate(columns):
        out["meaning"][index] = {"plausibility": m, "risk": False, "why": ""}
        out["tone"][index] = {"plausibility": t, "risk": False, "why": ""}
        out["risk"][index] = {"plausibility": r, "why": "",
                              "risk": bool(risk_flags and risk_flags[index])}
    return out


class Normalise(unittest.TestCase):
    def test_accents_case_and_apostrophes(self):
        self.assertEqual(normalise("Ta' to', ¿Qué lo QUÉ?"), "ta to que lo que")


class Lookup(unittest.TestCase):
    def terms(self, phrase):
        return [e["term"] for e in lookup(phrase, LIBRARY)]

    def test_finds_accented_term_without_accent(self):
        self.assertEqual(self.terms("ese tipo es un tiguere"), ["tíguere"])

    def test_matches_whole_words_only(self):
        self.assertEqual(self.terms("Voy a la China mañana"), [])       # not "chin"
        self.assertEqual(self.terms("Dame un chin de agua."), ["chin"])

    def test_multiword_variant(self):
        self.assertIn("qué lo qué", self.terms("klk manito"))
        self.assertIn("quitarme del medio", self.terms("Me quiero quitar del medio."))

    def test_plain_phrase_has_no_hits(self):
        self.assertEqual(self.terms("Tengo clase a las ocho."), [])


class Judge(unittest.TestCase):
    config = JudgeConfig()

    def test_single_reading_speaks(self):
        d = judge([reading()], scores((9, 9, 9)), self.config)
        self.assertEqual((d["verdict"], d["shown"], d["safety_check"]), ("speak", [0], False))

    def test_clear_leader_speaks(self):
        d = judge([reading(), reading()], scores((9, 9, 9), (3, 2, 2)), self.config)
        self.assertEqual((d["verdict"], d["shown"]), ("speak", [0]))

    def test_close_scores_fork(self):
        d = judge([reading(), reading()], scores((7, 6, 6), (6, 7, 6)), self.config)
        self.assertEqual(d["verdict"], "fork")
        self.assertEqual(sorted(d["shown"]), [0, 1])

    def test_critics_split_forks_even_with_a_gap(self):
        # averages 7.67 vs 4.33 (gap over 3) but the tone critic prefers reading 1
        d = judge([reading(), reading()], scores((10, 3, 10), (2, 9, 2)), self.config)
        self.assertEqual(d["verdict"], "fork")
        self.assertIn("disagree", d["reason"])

    def test_weak_runner_up_does_not_fork(self):
        d = judge([reading(), reading()], scores((5, 5, 5), (3, 3, 3)), self.config)
        self.assertEqual(d["verdict"], "speak")

    def test_risky_minority_reading_always_forks(self):
        d = judge([reading(), reading(risk=True)], scores((9, 9, 9), (2, 2, 4)), self.config)
        self.assertEqual(d["verdict"], "fork")
        self.assertTrue(d["safety_check"])
        self.assertEqual(sorted(d["shown"]), [0, 1])

    def test_risk_below_floor_is_not_raised(self):
        d = judge([reading(), reading(risk=True)], scores((9, 9, 9), (1, 1, 1)), self.config)
        self.assertEqual((d["verdict"], d["safety_check"]), ("speak", False))

    def test_risk_critic_flag_counts_without_reader_flag(self):
        d = judge([reading(), reading()], scores((9, 9, 9), (2, 2, 5), risk_flags=[False, True]),
                  self.config)
        self.assertEqual(d["verdict"], "fork")

    def test_single_risky_reading_speaks_with_safety_flag(self):
        d = judge([reading(risk=True)], scores((9, 9, 9)), self.config)
        self.assertEqual((d["verdict"], d["safety_check"]), ("speak", True))

    def test_three_readings_show_top_two(self):
        d = judge([reading(), reading(), reading()],
                  scores((6, 6, 6), (2, 2, 2), (7, 7, 7)), self.config)
        self.assertEqual((d["verdict"], d["shown"]), ("fork", [2, 0]))


class Parsing(unittest.TestCase):
    def test_json_inside_prose_and_fences(self):
        self.assertEqual(extract_json('Sure:\n```json\n{"a": 1}\n```'), {"a": 1})

    def test_not_json_raises(self):
        with self.assertRaises(ModelError):
            extract_json("I cannot help with that")

    def test_reader_cleans_bad_output(self):
        class Fake:
            name = "fake"
            def ask_json(self, system, user):
                return {"readings": [
                    {"meaning": "A", "move": "WEIRD", "rendering": "x", "risk": "yes"},
                    {"meaning": "a"},            # duplicate after normalising
                    "junk",
                    {"meaning": ""},             # empty
                    {"meaning": "B", "risk": True},
                    {"meaning": "C"}, {"meaning": "D"},
                ]}
        got = read(Fake(), {})
        self.assertEqual([r["meaning"] for r in got], ["A"])  # only the first 3 raw items count
        self.assertEqual((got[0]["move"], got[0]["risk"]), ("adapted", False))

    def test_reader_with_nothing_raises(self):
        class Empty:
            def ask_json(self, system, user):
                return {"readings": []}
        with self.assertRaises(ModelError):
            read(Empty(), {})


class EndToEndOnMock(unittest.TestCase):
    def go(self, phrase):
        return run(phrase, MockBackend(LIBRARY), LIBRARY,
                   PROFILES["dominican-teen"], PROFILES["us-school-counselor"])

    def test_plain_phrase_speaks(self):
        r = self.go("Tengo clase a las ocho.")
        self.assertEqual((r["verdict"], r["safety_check"], len(r["readings"])), ("speak", False, 1))

    def test_ambiguous_term_forks(self):
        r = self.go("Ese tipo es un tíguere.")
        self.assertEqual(r["verdict"], "fork")
        self.assertEqual(len(r["shown"]), 2)

    def test_risk_term_forks_with_safety(self):
        r = self.go("Me quiero quitar del medio.")
        self.assertEqual((r["verdict"], r["safety_check"]), ("fork", True))

    def test_result_hides_mock_only_fields(self):
        r = self.go("Ese tipo es un tíguere.")
        self.assertFalse(any(k.startswith("_") for reading_ in r["readings"] for k in reading_))

    def test_real_model_never_sees_mock_weights(self):
        seen = []
        class Spy(MockBackend):
            name = "spy"  # not "mock", so private keys must be stripped
            def ask_json(self, system, user):
                seen.append(user)
                return super().ask_json(system, user)
        run("Ese tipo es un tíguere.", Spy(LIBRARY), LIBRARY,
            PROFILES["dominican-teen"], PROFILES["us-school-counselor"])
        self.assertTrue(seen)
        self.assertNotIn('"_w"', seen[0])


if __name__ == "__main__":
    unittest.main()
