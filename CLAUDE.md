# Agent Guidelines — glucosuite-ml

GlucoseDAO's machine-learning and data-processing side of the Gluco suite: model evaluation, test sets and datasets, the model survey; research code, not a medical device, and nothing here is built into an app.
The apps live in GlucoseDAO/glucowatch and take models from here only as published artefacts (glucowatch D15).

`AGENTS.md` is a symlink to this file. If the two ever differ, that is a bug —
`ln -sf CLAUDE.md AGENTS.md`.

---

## Read these first, in this order

Obligatory. Read them yourself. **Do not delegate a document you are about to judge a design
against**: a subagent returns a summary, and a summary of a rule drops the qualifier the decision
turned on. Delegation is for finding things, never for deciding them.

1. **docs/ROADMAP.md** — open work only, in order.
2. **docs/CHANGELOG.md** — what actually landed, newest first.
3. **docs/DECISIONS.md** — the calls settled with the maintainer, each with the alternative it
   rejected.

A charter, when the repository keeps one (a format or a schema, whose invariants outrank any plan),
goes first in this list and wins any conflict with a plan. A per-area reference goes last, read
when the task touches its area.

Everything below is self-contained: no rule here requires following a link to know what you must
not do. Links carry positive detail only.

**The `.claude/` layer is part of this repository's contract.** Its skills, agents, commands and
hooks are named here, each with a line saying what it is for, or they are found by accident. Where
a skill is the canonical copy of a procedure, this file says so in one line and does not restate it.
None existed when this file was written.

Sessions that take a standing role (a seat) all load this file; each seat's own priming lives under
`docs/seats/`, and the seats kit runs them.

---

## 1. When rules conflict: ask, never infer

When two rules conflict (this file against a sibling repository's, against the person's global
preferences, a rule against what the code does), stop and ask. Do not pick the one that looks
better, do not synthesise a compromise, do not silently follow the more specific file. A conflict
between two live rules is almost always a real difference in what the repositories are, and
inferring which applies here is the guess that produces a rule nobody agreed to.

1. **Survey first, ask second.** Read both rules whole and find out why each side holds its
   version. A question that does not carry the reason cannot be answered.
2. **One question per conflict, batched**, never dripped. Each gets two to four concrete options.
3. **Each option states its cost**: what breaks, what it forces elsewhere, which rule it
   contradicts.
4. **Recommend one, and say so.**
5. **Record the answer where it will be read again**: the rule into its section below, the reason
   into §8 in the maintainer's own words, the call into `docs/DECISIONS.md` with the alternative it
   rejected. An answer not written down gets asked again.

A conflict with the charter is not a question: the charter wins.

**Adopting this file is such a moment.** It was laid by the seats kit's `bin/init.py`, and the
sections marked "Not yet written" have more than one right answer. The questions to ask before the
first change: the build, run and test commands; the layout beyond `docs/`; the dependency tier the
code may carry; whether consumers report to this repository (then it keeps a consumer inbox,
which the kit's triage role runs) and which repositories it consumes; whether a `git pull` into it
can break a user's install (then a STOP banner goes at the very top of this file, with the
sentence to hand the person); the sibling repositories, read-only unless the task targets them.

---

## 2. Non-negotiables

Read the whole list before the first edit. The reason follows each rule, because a rule without its
reason gets argued away at 2 a.m.

- **Never claim a test would have caught a bug without running it against the buggy code** and
  watching it fail. A new test is checked by breaking the code it guards.
- **Never silently fall back when the primary input is missing.** Refuse, or say loudly what was
  substituted: the person cannot see that the source differs.
- **Never fill a value from the same source that checks it.** The check then compares a source with
  itself and agrees perfectly, and the value moves from honestly unverified to apparently verified.
  A lookup reports, the person decides, the check checks; a refusal a tool prints is kept verbatim.
- **Never collapse unknown into yes or no.** A check that could not run is not a check that passed;
  a timeout is not a negative answer. Unknown is said as unknown.
- **Never read a reproducible result as a correct one.** A digest match, a strict mode, a
  reproducible build say the bytes came out the same, not that they mean what was intended.
- **Never commit a placeholder path or a made-up example value.** It proves nothing and outlives
  the session that invented it.
- **Never commit large data.** Anything over about 5 MB that must travel goes through Git LFS; a
  large blob in history is very hard to remove afterwards.
- **Never track `.leak_words` or `.leak_allow`.** They name everything the leak gate protects
  (copy `.leak_words.template` to `.leak_words` and fill it; the kit's `bin/leak-gate.sh install`
  turns the gate on). Never commit with `--no-verify`.
- **Git: commit as you go**, one coherent block per commit: a behaviour with its test, doc and
  changelog line. No conventional-commit prefixes. Stage explicit paths, never `git add -A` or
  `git add .`: they sweep in secrets, editor swap files and junk. Local branches are free to create
  and switch. No push, tags, releases, branch deletion or history rewriting: those are the
  maintainer's, unless a seat's priming grants one in writing, by name. Never `git stash drop` or
  `git stash clear`, even on request.

---

## 3. Layout

```
scripts/     standalone uv scripts (food_*, workshop_*, benchmark, model survey) and their test_*.py
web/         pages that run published models in a browser (one HTML file each, no build step)
docs/        all markdown except this file and README.md; docs/model-survey.json, the survey
docs/seats/  each seat's priming and its notes (the seats kit)
data/output/ ignored: local outputs; datasets and weights live in the account's large-file area, never here
```

---

## 4. Build, run, test

- Every script is a standalone `uv` script: `uv run scripts/<name>.py --help`; each carries its own
  dependencies.
- Tests: `uv run pytest` (the `dev` group in `pyproject.toml`; `testpaths = scripts`).
- Long or GPU work goes to the cluster's queue through `sbatch`, never on the login node; the cluster's rules
  (partitions, cards, `--comment`) are the account's own, not this file's.
- The README's table names what each group of scripts is for.

**Run the commands yourself** rather than telling the person to run them, except where a command
needs an interactive terminal: then hand over the exact line.

---

## 5. Code and tests

- **A result that can be unknown says so.** Yes, no and unknown are three answers; when "no" has
  kinds (a refusal, a timeout, a crash, a malformed input), the answer carries which.
- **Ordering is load-bearing** wherever bytes are hashed, compared or shipped: never emit in the
  order of a set or a map without a stable sort.
- **Aggregate a warning raised in a loop**: by reason, once, with a count.
- **Timestamps are stored as ISO-8601 UTC** and shown in local time.
- **A deprecation warning in code you touched is a blocker**: the API moved; fix it, and the rule
  here, so the pattern does not return.
- **Internals are free to change; the contract is not.** The public API, the shape of what is
  written or sent and the command line change only on purpose, and with a version.
- **Tests run the real code path on real data** and compute the expected values from the fixture
  at run time. Never mock the transformation under test. Assert relationships (set equality, sums,
  round trips) over existence or counts, and cover the edges: empty, null, a boundary, malformed
  input.

---

## 6. Docs and their lifecycle

- **All markdown goes in `docs/`**, except this file and `README.md`. Every file under `docs/` is
  named in UPPER_SNAKE; directories stay lowercase.
- **`docs/` is the ground truth.** This file repeats from it only what orients a reader, and every
  prohibition lives here in full: a "don't" behind a link does not get read.
- **`docs/ROADMAP.md` holds open work only.** Done items leave it; the changelog says what landed.
- **`docs/CHANGELOG.md`** records what landed, newest first, in the same commit as the change,
  including a change made here to follow a repository this one consumes.
- **Update the affected docs in the same commit as the change**, never after.
- **Something that belongs to a repository this one consumes but does not own** is reported to
  that repository's inbox (its issues, or its consumer inbox), restated in its terms, never filed
  into its roadmap, and its repository is never edited or committed to. Our side of it goes into our
  changelog.
- **Before a pull request**, show `git diff <upstream>/main --stat HEAD` and
  `git log <upstream>/main..HEAD --oneline` and wait for approval. Files of one installation (local
  settings, local configs) stay out.
- **Prose is plain and honest.** Never describe a capability the repository does not have.

---

## 7. Self-correction

When outdated knowledge of an API causes a real failure, fix the code and the rule here (and the
affected `docs/`), so the next session does not repeat it. When the maintainer corrects a
preference, it goes into §8 in their words, with the reason.

## 8. Learned

Append-only, one line each: the maintainer's preferences in their own words, and the facts of this
machine and this project that reading the code does not reveal.

- Moved out of glucowatch on 2026-12-08 with its history (glucowatch D15). The owner: "ML-only stuff must be
  separate repo as app is kotlin-based and it just uses published models".
- Topics in `#glucosuite-ml`: food reports go to `food`, research beyond food to `research`. The owner, 2026-12-09:
  "please put research beyong food to research topic".
- Research beyond food is about models that turn wearable or phone data into value for the user, not narrow
  single-signal questions. The owner, 2026-12-09: "we need to train or get hf models that can use wearable or phone
  data and produce useful health, sports, longevity or curiosity value for the user and that what your research
  must be about, link to glucose or deabetes is optimal".
- A research model must run on a consumer watch's or phone's data: train and test on data recorded with such
  devices, and say why a model built on clinical hardware would transfer before using it. The owner, 2026-12-09:
  "It is especially important that model should run with either watch or phone data as there are many datasets and
  models trained on expensive medical hardware that doesn't translate to watch or phone".
- The app's watches are Wear OS, and maybe Garmin; never Apple Watch. A result on another device is evidence only, and a
  pilot is tested on Samsung or Wear OS data where it exists. The owner, 2026-12-10: "we do not have apple watch
  support. We might add garmin but apple is not go".
- An ask of the owner (accept a licence, download a file, log in) carries the exact URL to open. The owner,
  2026-12-10: "when you fucking need for me to accept something give a fucking url".
- Results ship as usable things: trained models and datasets go on Hugging Face (GlucoseDao) with their URLs, so a
  workshop issue can be done without senior experience (the link, inputs and outputs, steps and checks); texts use
  plain words. The owner, 2026-12-10: "I fucking ask
  you to put trained models or datasets on hf and as urls, you make issues that are like ideas but nobody without
  senior level of experience can implement them. Also, you should use language good for average politechnica
  student".
- A food model is always scored on nutrition datasets it never trained on, not even in part, beside any held-out
  part of its own datasets; and models meant for use train on several datasets, not one. The owner, 2026-12-10:
  "when you check food you should ALWAYS check how it evaluate nutiors datasets it was never (even partially trained
  on). It is the major rule. Also, I think students will more use models thatn fine-tune, so please use not only one
  dataset but multiple".
- Every reference meant for the owner carries its clickable URL: issues and pull requests (never a bare #N), commits,
  plan items, papers, datasets, models. The owner, 2026-12-11: "how the fuck do I rememberr what #x is about if I
  cannot click on it?" Kit issue https://github.com/winternewt/agent-seat-blueprints/issues/1104.
- Keys on this machine, never printed or committed: `OPENROUTER_API_KEY`, `KAGGLE_API_TOKEN` and `SYNAPSE_AUTH_TOKEN`
  in the git-ignored `.env` (read with python-dotenv). The Kaggle token is also in `~/.kaggle/access_token`, which the
  kaggle CLI reads (`uvx --python 3.12 --with six --from kaggle kaggle ...`; Python 3.14 or a missing `six` breaks it);
  the Synapse token in `~/.synapseConfig`, which synapseclient reads. Added 2026-12-11.
- Open code, weights or data with no licence named are taken as open source (D4). The owner, 2026-12-11: "If
  something is open with no license mentioned assume open-source".
- When work here is blocked by the app (an input kind, a screen, an emulator check), tell glucowatch's lead at once,
  with what is needed and the models it blocks; and glucowatch's seats tell ours when the app is blocked by us. Never
  only note the block. The owner, 2026-12-12: "for the future remember that if you are blocked by the app you must
  inform its lead and vice versa".
- When a scripted download is refused (a 403, a login wall, a page that blocks scripts), try a headless browser
  next, and give the owner the full URL to try by hand in case that fails too. The owner, 2026-12-12: "remember
  whenever scripted download is refused use headless browser and also give me full url so I can try manually if
  headless browser fails".
- transformers renamed `from_pretrained(torch_dtype=...)` to `dtype=` (deprecated by 5.x, which warns); write `dtype=` in scripts pinned to transformers 4.56 or later. Scripts pinned below that (`<5`, from 4.45) keep `torch_dtype` until their pin moves. Found 2026-12-15.
- Facts about a published model live in its card on the Hub, and scripts read them from the card; never a table of
  models in a script. A card says under its title whether GlucoseDAO trained, fine-tuned or only converted the model
  (`**Origin:** ...`); run `uv run --script scripts/hf_origin.py` after any card upload. The owner, 2026-12-16: "do you
  fuckinbg hardcode it? I thought we extract stuff from model cards".
- A published model is one `.onnx` file: the app's Hugging Face import leaves `.onnx_data` and `.onnx.data` files
  out (glucowatch's lead, 2026-12-24, `HuggingFaceModel.kt` line 263), so a model whose weights sit beside the
  graph arrives with none and the session fails to open. The torch.export ONNX exporter splits them out unless
  told not to; `scripts/onnx_export.py` asks for one file and refuses a split one. The app pins
  onnxruntime-android 1.28.0, which runs ai.onnx opsets well past the 18 that exporter writes.
- Code is written to be kept: a reusable tool with tests, its inputs in a data file it reads, run again rather than
  rewritten, never a one-off script for one fetch or one count. Facts about datasets live in one list that the tools
  read and the docs are made from. The owner, 2026-12-23: "try to make more or less production-based code and avoid
  throw-away scripting".
- CPU jobs go to account `cluster` when `itmz`'s shared 320 cores are full, and the partition moves with the
  account: `compute` does not admit `cluster`, so such a job is accepted and never scheduled, its reason shown as
  `(None)`; the CPU partition that takes `cluster` is `requeue`, where work can be preempted and restarted from the
  beginning (`scontrol update JobId=ID Account=cluster Partition=requeue` for a queued job). Small GPU work may ask
  kron-fm for a spare 2080 Ti. The owner, 2026-12-28: "talk with kron-fm, maybe it can allocate some small gpus. In
  terms of cpu threads use cluster if itmz is busy".

## Seats

This repository runs seats of the seats kit (agent-seat-blueprints): `runner` and `builder`. The seat table is
`.blueprints.toml`; each seat's priming lives under `docs/seats/`, with the table of seats in
`docs/seats/README.md`.
