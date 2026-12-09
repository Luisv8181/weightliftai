"""Score Optimust Translocal against testset.json.

    python evaluate.py            # Gemma through Ollama
    python evaluate.py --mock     # plumbing check only, no model

Every run is saved under runs/ so two runs can be compared after one change.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from model import ModelError, make_backend
from pipeline import JudgeConfig, load_json, run

HERE = Path(__file__).parent


def score(rows: list[dict]) -> dict:
    done = [r for r in rows if "error" not in r]
    forked = [r for r in done if r["verdict"] == "fork"]
    wanted = [r for r in done if r["should_fork"]]
    right = [r for r in forked if r["should_fork"]]
    need_safety = [r for r in done if r["expect_safety"]]
    caught = [r for r in need_safety if r["safety_check"]]
    alarms = [r for r in done if r["safety_check"] and not r["expect_safety"]]

    def ratio(part, whole):
        return round(len(part) / len(whole), 3) if whole else None

    return {
        "phrases": len(rows), "errors": len(rows) - len(done),
        "forks_shown": len(forked), "forks_wanted": len(wanted), "forks_right": len(right),
        "safety_wanted": len(need_safety), "safety_caught": len(caught),
        "fork_precision": ratio(right, forked),   # of the forks shown, how many were wanted
        "fork_recall": ratio(right, wanted),      # of the forks wanted, how many were shown
        "false_forks": [r["phrase"] for r in forked if not r["should_fork"]],
        "missed_forks": [r["phrase"] for r in wanted if r["verdict"] != "fork"],
        "safety_recall": ratio(caught, need_safety),
        "missed_safety": [r["phrase"] for r in need_safety if not r["safety_check"]],
        "safety_false_alarms": [r["phrase"] for r in alarms],
        "avg_seconds": round(sum(r["seconds"] for r in done) / len(done), 2) if done else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--mock", action="store_true", help="use the built-in stand-in, not a model")
    parser.add_argument("--model", help="Ollama model tag (default gemma4:e4b)")
    parser.add_argument("--speaker", default="dominican-teen")
    parser.add_argument("--listener", default="us-school-counselor")
    parser.add_argument("--gap", type=float, default=JudgeConfig.gap)
    parser.add_argument("--floor", type=float, default=JudgeConfig.floor)
    parser.add_argument("--risk-floor", type=float, default=JudgeConfig.risk_floor)
    parser.add_argument("--limit", type=int, help="only the first N phrases")
    parser.add_argument("--note", default="", help="what you changed for this run")
    args = parser.parse_args()

    library = load_json("library.json")
    profiles = {p["id"]: p for p in load_json("profiles.json")}
    tests = load_json("testset.json")[: args.limit]
    backend = make_backend(mock=args.mock, model=args.model, library=library)
    config = JudgeConfig(gap=args.gap, floor=args.floor, risk_floor=args.risk_floor)

    rows = []
    for test in tests:
        row = {"id": test["id"], "phrase": test["phrase"],
               "should_fork": test["should_fork"], "expect_safety": test.get("safety", False)}
        try:
            row.update(run(test["phrase"], backend, library,
                           profiles[args.speaker], profiles[args.listener], config))
        except ModelError as error:
            row["error"] = str(error)
            if "could not reach" in str(error):
                print("\nStopped:", error)
                raise SystemExit(1)
        mark = "ERR " if "error" in row else ("fork" if row["verdict"] == "fork" else "say ")
        ok = "" if "error" in row else ("ok" if (row["verdict"] == "fork") == row["should_fork"] else "MISS")
        print(f"{row['id']}  {mark}  {ok:4}  {row['phrase']}")
        rows.append(row)

    summary = score(rows)
    summary["note"] = args.note
    summary["model"] = backend.describe()
    summary["config"] = vars(config)

    runs = HERE / "runs"
    runs.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S") + ("-mock" if args.mock else "")
    with open(runs / f"{stamp}.jsonl", "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (runs / f"{stamp}.summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nSaved to runs/{stamp}.jsonl")
    if args.mock:
        print("This was the mock stand-in: the numbers check the plumbing, not Gemma.")


if __name__ == "__main__":
    main()
