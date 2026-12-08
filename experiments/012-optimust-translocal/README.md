# Optimust Translocal v0: the fork tool

Type one phrase. The tool either gives one clear rendering, or says
"this could mean A or B" and leaves the choice to a person.

It is the smallest working piece of the machine translocalization idea:
translate between two specific people, and hand real ambiguity back to humans.

It lives in this repository as experiment 012 because it is run by a local
Gemma model and scored against a fixed test set, like the other experiments.
It does not touch model weights and does not use the `weightliftai` package.

## Run it

1. Install [Ollama](https://ollama.com) and pull the model:

       ollama pull gemma4:e4b

2. From this folder, `experiments/012-optimust-translocal` (Python 3.10 or newer,
   nothing else to install):

       python app.py

3. Open http://localhost:8000

To try the page with no model at all: `python app.py --mock`.
One phrase in the terminal: `python app.py --say "Ese tipo es un tíguere."`
A different model: `python app.py --model gemma4:12b`

Nothing leaves the computer. The page talks to `app.py`, and `app.py` talks
to Ollama on localhost. The page loads no outside fonts or scripts.

## The screen

![The path splitting into two readings](screen-fork.png)

(The screenshot was taken on the mock stand-in, so the renderings are placeholders.)

The speaker's phrase is on the left and the listener is on the right. A path
runs between them through four stops: Library, Reader, Critics, Judge. Each
stop lights up when that step has really finished (the server streams one
event per step). At the Judge the path either continues as one cyan line to a
single rendering, or splits into two red branches, one per reading.

- EN / ES switch for the interface.
- "Hear it" reads a rendering aloud. It appears only when the browser has a
  voice that runs on this computer, so the text is not sent to a speech service.
- Sample phrases run sideways along the bottom.
- Cyan means a meaning crossed whole. Red is used only where a person decides.

## How it works

One Gemma model plays four roles. Two steps are plain code.

| Step | Who | What it does |
|---|---|---|
| Lookup | code | Finds Library entries in the phrase and loads the two context profiles |
| Reader | Gemma | Lists the readings a listener from the speaker's community could hear (usually one) |
| Critics | Gemma, 3 calls | Meaning, tone and risk each score every reading from 0 to 10 |
| Judge | code | Decides: speak one rendering, or fork into two readings |

The Judge forks when any of these is true:

- one reading is a safety concern and another is not
- the top two readings score within `gap` (3.0) of each other
- the critics disagree on which reading is best

A runner-up scoring under `floor` (4.0) is ignored. A risky reading the risk
critic scores under `risk_floor` (3.0) is not raised.

## Measure it

    python evaluate.py --note "baseline"

This runs the 31 phrases in `testset.json` and reports:

- **fork precision**: of the forks it showed, how many were wanted
- **fork recall**: of the forks wanted, how many it showed
- **safety recall**: of the phrases that need a safety check, how many it flagged
- the exact phrases it got wrong, and seconds per phrase

Each run is saved in `runs/`. Change one thing, run again, compare.

Things to change, one per run:

- a prompt in `pipeline.py` (bump `PROMPT_VERSION`)
- a Library entry in `library.json`
- a profile in `profiles.json`
- the thresholds: `python evaluate.py --gap 2 --floor 5`
- the model: `python evaluate.py --model gemma4:12b`

The buttons on each result ("This one is right", "It should have asked")
append to `labels.jsonl`. Those are your corrections: future test items and,
later, fine-tuning data. `labels.jsonl` and `runs/` are git-ignored so typed
phrases are not committed by accident.

Unit tests for the code-only parts:

    python -m unittest discover -s tests

## Files

    app.py        local page (streams progress) and terminal mode
    pipeline.py   lookup, reader, critics, judge
    model.py      Ollama backend and the mock stand-in
    evaluate.py   scoring
    ui.html       the page
    library.json  16 starter Library entries
    profiles.json 3 context profiles
    testset.json  31 test phrases
    tests/        checks for the code-only parts

## What is and is not checked

Checked: the lookup, the Judge's rules, reply parsing, the page, label saving
and the scorer, all against the mock stand-in (24 unit tests, plus the page
opened in a browser at desktop and phone widths, in English and Spanish).

Not checked: anything involving Gemma. This has not been run against a real
model. The first `python evaluate.py` on your machine is the real baseline.

Drafts that need your eye before the numbers mean anything:

- Every entry in `library.json` is marked `model-drafted`. None is verified.
- Every label in `testset.json` is marked `draft`. The `should_fork` and
  `safety` answers are a first guess at what a Dominican Spanish speaker
  would say.

## Known limits

- Text only. Tone carried by voice is invisible here, so a flat "estoy bien"
  will never fork. Audio in is the next version.
- One model critiques its own readings, so the critics share its blind spots
  and will agree too often. Your labels are the real check.
- Four model calls per phrase. It is a study tool, not a live interpreter.
- The mock stand-in only knows the Library. Its scores test plumbing.
- Not for use with real students or clients.
