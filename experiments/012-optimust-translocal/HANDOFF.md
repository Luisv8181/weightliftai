# Handoff: Optimust Translocal lab

Written 2026-12-08 for a Claude Code session on Luis's machine. Read this
first, then `README.md` in this folder.

## What this is

Optimust Translocal is a local, experimental lab for one question: when a
phrase crosses from one person to another, should the machine say one thing,
or stop and ask a person which meaning was meant?

It is a research cousin of Optimust Connect, not part of it. One local Gemma
model through Ollama, Python standard library only, nothing leaves the machine.

- Repo: `Luisv8181/weightliftai`
- Branch: `feat/optimust-translocal` (2 commits ahead of `main`, no PR opened)
- Folder: `experiments/012-optimust-translocal/`

## State right now

Works, on the stand-in model only:

- Seven architectures behind one function, `lab.run_arch(arch, phrase, ...)`:
  `direct`, `reader`, `library-gate`, `council`, `speculative`, `trigger`,
  `realtime`. The last two came from DeepSeek proposals Luis shared on
  2026-12-09 (selective activation, decision records, real-time grace window).
- Scoreboard: `python lab.py` runs all five on `testset.json` and saves
  `runs/lab-<time>.json`.
- Page: `python app.py`, then http://localhost:8000. Tool screen (the fork)
  and Lab screen (sideways cards). EN/ES. Architecture picker. The fork can be
  put to the speaker or the listener.
- Choices: every pick on the page is appended to `labels.jsonl` with the
  architecture and who answered. `python lab.py choices` counts them.
- 46 unit tests pass: `python -m unittest discover -s tests`.

Never done:

- **No run against a real Gemma model.** Every number so far comes from
  `MockBackend`, which only knows Library words. Those numbers check wiring.
  Do not quote them as results.
- Prompts (`READER_SYSTEM`, `CRITICS`, `TRANSLATOR_SYSTEM`) have never met a
  real model. Expect JSON and format problems on the first run.
- Nothing learns from the saved choices.

## First job: the real baseline

    ollama pull gemma4:e4b
    cd experiments/012-optimust-translocal
    python app.py --say "Ese tipo es un tíguere."     # one phrase, council
    python lab.py --limit 5 --note "smoke"            # five phrases, all five
    OLLAMA_NUM_PARALLEL=4 ollama serve                # needed for speculative
    python lab.py --note "baseline gemma4:e4b"

About 400 model calls for the full run. Then:

1. Fix whatever breaks (bad JSON, empty readings, critics returning no
   scores). Fix the prompt or the parser, not the test set. Bump
   `PROMPT_VERSION` in `pipeline.py` on any prompt change.
2. Report the table to Luis with the misses listed by phrase. Say plainly
   which architecture asked needlessly and which missed safety phrases.
3. Keep the `runs/lab-*.json` file. `runs/` is gitignored, so copy the
   summary into a dated note if he wants it kept in the repo.

Model tag and thinking flag: `model.py` sends `think: false` and retries
without it on a 400. If `gemma4:e4b` is not the tag on his machine, pass
`--model` or set `TRANSLOCAL_MODEL`.

## Then, in this order

1. **Label review screen.** The 16 Library entries and all 31 test labels are
   model drafts (`"tier": "model-drafted"`, `"label_status": "draft"`). Luis
   is the Dominican Spanish speaker and has to correct them. Build a simple
   sideways screen where he confirms or fixes each one. Scores mean little
   until this is done.
2. **More phrases with no Library word in them.** The interesting cases are
   ambiguity the Library cannot see ("Mi papá me va a matar"). The test set
   has few. Draft more, mark them draft, he approves.
3. **Experiment 1: do saved choices help?** Add an architecture that uses
   earlier human picks for the same phrase and pair. It needs two controls or
   the result is not evidence: shuffled labels, and no labels.
4. **Teach-back.** After a fork is answered, have the listener restate the
   meaning and check it against the chosen reading. This is the outcome
   measure the literature lacks.
5. **Voice.** Gemma 4 E4B takes audio directly (30 second mono clips). Text
   only today.

## Two larger jobs Luis asked for (2026-12-08, late)

He wants the Library to start from "every word and every sense that exists on
the internet", and he wants simulated cultural personas. Build both, with the
tiers kept honest.

### A. The base map (open data, unreviewed)

Download, do not scrape page by page:

- Kaikki / Wiktextract: machine-readable Wiktionary, JSONL, with senses and
  dialect tags. https://kaikki.org/dictionary/rawdata.html
- PanLex: translation links across thousands of language varieties.
  https://panlex.org
- Open Multilingual Wordnet, if a sense-grouping layer is wanted.

Ask Luis before each download and tell him the file name, source and size
(the full Kaikki file is several GB). Check each licence and record it.

Load into SQLite: `word, language, region_tags, sense, source, tier`.
Every row gets `tier = "base"`. Start with Spanish and English, and pull out
everything tagged Dominican Republic or Caribbean first.

"Every word that exists" has no finish line. Unwritten words and new slang
are not in any source. Report coverage by language and region so the thin
places are visible.

### B. Simulated cultural sync (personas)

His idea: agent personas that simulate a life (birth year, place, family
speech, school, media by era) and report which senses they would know.

Build it as a predictor to be tested, never as a source of truth:

1. Persona spec: birth year, town, where raised, family origin, media diet
   by period. No real people.
2. For each Dominican-tagged word in the base map, each persona says which
   senses it knows, uses, or would misread. Store with `tier = "simulated"`.
3. Real speakers check a sample (the DR interviews, family, teen reviewers).
4. Report the hit rate by persona type. That number is the finding. Where
   simulation is accurate it can triage; where it is not, it is dropped.

Known risk, from published work: models prompted with an identity tend to
answer like an outsider imitating the group, and flatten it into
stereotypes (Wang, Morgenstern and Dickerson 2025, Nature Machine
Intelligence; arXiv 2402.01908). So `simulated` rows never feed a live
translation and are never promoted without a speaker.

### Three tiers, one rule

    base       open data, unreviewed
    simulated  persona predictions, unreviewed
    library    confirmed or added by a speaker

Only `library` rows may change what the tool says to a person.

### Questions the first real run should answer

- TranslateGemma (added 2026-12-10, `--translator translategemma`): run the
  lab with and without it. Three questions: is `direct` better on plain
  phrases; does it smooth over more community words (it never sees the
  Library); is Gemma 4 versus TranslateGemma disagreement a better `trigger`
  signal than Gemma 4 with itself. Check its prompt format still matches
  the Ollama page before the run.

- Does `trigger`'s "two runs disagree" signal catch phrases the Library cannot
  see? Gemma at 0.2 versus 0.9 may disagree on almost everything, or on
  nothing; tune the threshold in `disagree()` from the real run.
- How many seconds does `realtime` take to first words on plain phrases, and
  how often does a flagged phrase hit the 4-second grace limit?
- `RISK_CUES` is a model draft. Luis reviews it before any claim.

## Rules that hold here

- It is the **Life Language Library**. Never "Glossary", never "LLG".
- Model-drafted Library material may never be marked verified. Only Luis or a
  Connector promotes an entry.
- Spelling: "tíguere", not "tigre". His name: Luis Vasquez.
- The machine helps, the human decides. The judge stays plain code that can
  be read and tuned. Do not replace it with a model's self-reported confidence.
- The speculative path may speculate on computation, never on output: a guess
  is never shown when the readings split. A test enforces this.
- No real student names or realistic invented names in tests or samples.
- No emotion or affect labels inferred from voice, ever.
- Mock-only fields start with `_` and are stripped before a real model sees
  the context. Keep it that way (a test covers it).
- Stop and tell Luis when something blocks a deliverable. Do not ship a
  workaround quietly.
- He dislikes vertical scrolling. New screens move sideways.
- Commit or push only when he asks.

## How this relates to Connect

Connect (`Luisv8181/optimustconnectofficial`) already has most of the method:
`sense_resolver.offer_choice` (the fork, put to the speaker),
`meaning_bubble`, `range_posterior` (a code judge that refuses when flat),
`library_correction`, `spanish_pragmatics`, the sense conveyor, and
`eval/architecture_sim.py`.

What this lab adds that Connect does not have, as far as was read (main
branch, 2026-11-25, not every file):

1. Ambiguity found by a model when no Library term is in the phrase.
2. The speaker's or listener's choice stored as a label.
3. A speaker profile and a listener profile compared.
4. Everything on one local model.
5. Fork scores: how often it asks when it should.

**Do not change Connect from this work.** If something here proves out on a
real model, write it up as a proposal for Luis. Connect has its own
`AGENTS.md` with strict rules (no em dashes, no double hyphens, no metric
quoted without a script and a logged artifact, school line is live).

## Research footing

`Optimust Translocal gap map.md` (sent to Luis in chat, not in the repo) holds
the prior-work review with checked DOIs. Short version: showing alternatives,
asking for clarification, and context profiles all have prior work, so none
is a novelty claim alone. The open ground is learning from real people's
understanding signals in Dominican Spanish and counseling, with controls.
Ask him for the file before writing anything that makes claims.

## File map

    app.py        local server, NDJSON progress stream, /api/run /api/label /api/lab /api/meta
    lab.py        architectures, run_arch, run_lab, choices_summary, CLI
    pipeline.py   lookup, Reader, three critics, judge (gap 3.0, floor 4.0, risk_floor 3.0)
    model.py      OllamaBackend, MockBackend, normalise
    evaluate.py   score(); single-architecture runs with threshold flags
    ui.html       the whole page, one file, no external assets
    library.json  16 draft entries      profiles.json  3 profiles
    testset.json  31 phrases: 10 should fork, 4 safety
    tests/        33 unit tests, all on the stand-in

## Open questions for Luis

- Open a pull request from `feat/optimust-translocal` into `main`?
- Keep Translocal inside weightliftai, or give it a repo of its own?
- Palette: the page uses bright sky, navy, cyan and red. His brand skill says
  teal and amber on a dark base. Which is current?
