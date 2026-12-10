# Optimust Translocal: the fork tool and the lab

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

## The lab

Translocal is also a bench for comparing ways to build the same tool. It is a
local, experimental cousin of Optimust Connect: one Gemma model on this
computer, no cloud provider, and nothing here is wired into Connect.

Seven architectures answer the same question for the same phrases: say one
thing, or stop and ask.

| Name | What it does | Model calls |
|---|---|---|
| `direct` | Always says one thing. The baseline: a plain translator. | 1 |
| `reader` | The Reader lists readings; it asks whenever there are two. | 1 |
| `library-gate` | Asks only about words the Library knows have two senses. Closest to how Connect forks today. | 1 or 4 |
| `council` | Reader, three critics, a judge in plain code. | 4 |
| `speculative` | Starts the plain answer and the Reader together. Shows the plain answer only if the Reader found one reading; otherwise the critics run at the same time. The guess is never shown when readings split. | 2 or 5 |
| `trigger` | Translates twice at different settings. Looks closer when the two disagree, the Library flags a word, or a risk word appears. Writes a one-line decision record. | 2 or 6 |
| `realtime` | For live speech. Deciding to look closer costs no model call (Library and risk words only). Plain phrases go out at once; a flagged phrase waits for the critics up to 4 seconds and never shows its quick guess. | 1 or 4 |

    python lab.py --mock           # check the wiring
    python lab.py                  # the real run, on Gemma
    python lab.py --arch council,direct --limit 10
    python lab.py choices          # what people picked on the page

Each run prints a table and saves `runs/lab-<time>.json`. The **Lab** screen
on the page shows the newest run as cards that move sideways, and any card can
be switched into the tool with "Try this one".

**Who gets asked.** The page can put the fork to the speaker ("Which one did
you mean?", in the speaker's own language) or to the listener. Connect asks
the speaker; the first version of this tool asked the listener. Both are here
so they can be compared.

**Choices are kept.** Every pick is appended to `labels.jsonl` with the
architecture, who answered, and what was shown. `python lab.py choices` counts
them, including how often a person picked the reading the machine had ranked
first. Nothing learns from these yet. That is the next experiment, and it
needs a shuffled-label control and a no-label control before any claim.

**Live speech pieces.** `realtime` comes with two helpers the voice version
will need: `commit()` cuts a stream of words into segments at end
punctuation, pauses or length, and `Session` keeps the last few turns of one
conversation in memory so the Reader can use them. Try the first with
`python lab.py stream "Oye profe | mi papá me va a matar."` (`|` marks a pause).

**One rule changed from the proposals these came from.** Published real-time
designs release a quick translation and fix it later. Here a phrase that a
signal flagged never shows its quick guess; the screen says it is checking.
The risk-word list in `lab.py` is a model draft and needs a speaker's review.

**TranslateGemma as the translator.** Google's translation-only models
(`ollama pull translategemma`, or `translategemma:12b`) can do the
one-answer step in every architecture that has one. They cannot read the
Library, the profiles or a JSON instruction, so the Reader and critics stay
on Gemma 4. In `trigger`, the second opinion then comes from TranslateGemma
instead of Gemma 4 run hotter.

    python lab.py --translator translategemma --note "TG as translator"
    python app.py --translator translategemma

The prompt follows the template on the Ollama model page. Run the lab once
without and once with `--translator` and compare the two saved runs.

**Read the numbers honestly.** The stand-in model only knows Library words, so
on `--mock` every architecture misses phrases like "Mi papá me va a matar".
Whether Gemma catches them is the question the real run answers. With Ollama,
the speculative gain depends on parallel requests being allowed
(`OLLAMA_NUM_PARALLEL=4`); without it, calls queue and it is slower, not faster.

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
    lab.py        five architectures, the scoreboard, the choice counts
    evaluate.py   scoring for one architecture, with threshold flags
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
