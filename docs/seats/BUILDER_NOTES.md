# builder notes

The state the seat's last holder left. State, not rules: the rules are `BUILDER.md` beside this file and the kit's
roles `trainer` and `runner`. First seated 2026-12-09. One line a day of what the seat did is in
`BUILDER_DIARY.md` beside this file.


## ME-flow beside our face pulse model, in the app's setup (1 January, roadmap RM18 step 2)

ME-flow is ME-rPPG's near twin (each block looks back 12 frames instead of 4; trained separately), so it took one torch
rewrite to export: `scripts/me_flow_onnx.py`, file in `benchmark/me-flow-onnx-v1`, equal to the package to 1e-5. In the
app's setup (UltraFace, each frame's own time step; `results/rppg-ensemble-v2-app/`) ours alone misses by 8.4 bpm and the
pair by 7.5, but ME-flow with the plain readout fell from 8.6 to 13.6. Face finder or timing? Running, to tell them
apart: 7065299 and 7065300 (ME-flow by its package, on its 30 Hz clock, with UltraFace), then 7065301
(`results/rppg-ensemble-v3-clock/`). It is the timing: 9.1 on the clock. So ours on the clock too
(`--clock-hz 30`): 7065370, 7065367, then 7065371 (`results/rppg-ensemble-v4-bothclock/`). One thread on a login core: 8.9 ms a frame for ours, 5.9 for ME-flow. Then: run log, and tell Anton in
research under 656732219 whether two models on the phone are worth it. glucowatch's face video input holds one pulse
model, so a pair needs their word first.

## Our face pulse model against ME-flow, and the new readout published (30 December, Anton's 656732219): done

Numbers in the run log; the published model carries the readout (Hub 5b99aa1a). Open is RM18: real slow hearts, and
ME-flow beside ours on the phone. Refit the gate with `jobs/rppg-gate.sbatch`; pack with the detector
`ultraface-rfb320-clean.onnx`, not `version-RFB-320.onnx`, and upload only the files that changed.

- Jobs: `jobs/rppg-pulse.sbatch` (boxes, or a model's pulses) and `jobs/rppg-ensemble.sbatch`, CPU on GPUrequeue.
- Some fingertip truths are false (person 7445 after squats: 85, 85, 34, 84, 30). `mcd_ecg_reference.py` marks them.
- `score_rppg_mcd.py` numbers frames from the first face on, so a video whose first frames show no face gets times that
  are early by that many frames; `score_rppg_zoo_mcd.py --model ME-rPPG` uses each frame's own time. No rate changed.

## Where the work is

- `$DATA_ROOT` is glucowatch's data folder, `glucowatch-data` in this account's large-file area on the cluster
  (food under `food/`, jobs under `jobs/`, logs under `jobs/logs/`). Still glucowatch's folder name; nothing in it
  is committed. A folder of this repository's own is not made yet.
- Share: the account's (CLAUDE.md of the account): GPU work on the 2080 Ti nodes by `GPUrequeue`, account
  `cluster`; never the A100s. CPU jobs on `compute` with `--nice=100`. `$DATA_ROOT/jobs/gpu-run.sbatch DIR CMD...`
  claims a free 2080 Ti under a lock.
- Worktree `.worktrees/builder`, branch `builder`: handed over by glucowatch's builder on 2026-12-09, clean; its one
  commit not on main landed as `7182da7`.

- Done 2026-12-24: `scripts/finetune_food_encoder.py` exports through `scripts/onnx_export.py`, which runs the
  torch.export exporter and checks the written file against the model (answers, opset, one self-contained file).
  Verified by re-exporting the published DINOv2-small food model from its weights: same scores to 5e-5, one file
  (jobs 7014265, 7014366, 7014484; RUN_LOG "The new ONNX exporter, checked on a model we already published").
  Three traps live in that exporter's defaults, and each one got past the unit tests and was caught only by the
  real run: opset 17 asked for gives an opset 18 file; the weights go beside the graph into `.onnx.data`; the
  answers drift by a few ten-thousandths, which an absolute-only tolerance reads as a broken file. The other
  nine export sites are RM18, each to be moved with its own model exported and scored again.

- Selfie heart rate for the app (glucowatch RM27, `face_video` input): packed and on the Hub as
  GlucoseDao/face-heart-rate-selfie (`scripts/rppg_face_package.py`, `benchmark/rppg-face-package-v1/`; ME-rPPG +
  `state.json` + UltraFace + the gate refit on the UltraFace rescore, `rppg-gate-onnx-v2b`). Still missing: the
  reference recording, `blocked:` a consenting person's 30-60 s selfie with a heart rate measured at the same time
  (asked in `#glucosuite-ml>research`, 2026-12-12); never an MCD-rPPG or UBFC face. When it comes: rerun the package
  with `--reference`, check our own pipeline reads it within the error, republish, tell glucowatch/lead.
- KronLSTM vision student for face age (the owner asked 2026-12-12 whether KronLSTM can be built ViT-style with
  DINOv3; default yes, he has not said no). Done, all on random weights (RUN_LOG "Face age with a KronLSTM backbone"):
  `scripts/kronvit_latency.py` (CPU ONNX latency vs the published ConvNeXt), `scripts/kronvit_step.py` (one timed GPU
  step); best shape: CNN stem to a 7x7 grid + 4 kron-fm `KronLSTMBlock` (256 wide, 4x64 heads, FF 704), **axial**
  scan (`--stem conv --patch 32 --layers 4 --scan axial`), 4.6M weights, 19 MB, 20 ms on 1 thread / 10 ms on 4, load
  0.25 s, against ConvNeXt 70/23 ms (c75a3a3). Trains in **bf16** on a 2080 Ti, 299 faces/s, ~22 min per 400k faces;
  fp32 runs out of shared memory on sm75. Reported to the owner and kron-fm/astra.
  Trained and scored (RUN_LOG 556d89e): distilled 6.37 APPA / 7.38 AgeDB, labels only 6.68 / 6.98, ~1.9 years behind
  the ConvNeXt student (4.53 / 5.45); answered to the owner (daily and research topics, 2026-12-15). The runner runs
  the next arms (layouts, jobs 6880888-6880891; ViL2-T fine-tune; V-JEPA 2 probe done, 11.75 APPA): the runner's.
  Never gpu4 (card 3 broken, 2026-12-13).

- GlucoWatch picker (gluco-astra, 2026-12-15, on the owner's word: more models and fixes for the collection). Done:
  DINOv2 food model to 165.6 MiB, weights in float16 (`scripts/onnx_fp16.py`, da90c1f, Hub 0a062dd), passes the
  picker's checks (desktop); kron-ppg-age answered by kron-fm/ppg-trainer (finger PPG, the wrist model for watches,
  draft manifest and fixtures on the Hub) and passed to gluco-astra and glucowatch/lead as an app block, its card says
  so (8aa8690). WISDM, MM-Fit carry reference inputs; their window input, and selfie pulse's face_video, wait on the
  app. No other model of mine is ready to publish.
- Camera per photo model (the owner, 2026-12-15): done on our side, `"camera": "front"` in the three face manifests
  (Hub) and the two face-age packagers (91d5a60); food needs nothing (default `rear`). glucowatch/builder builds the
  in-app capture with a flip button.

- Model facts live in the cards (the owner, 2026-12-16; CLAUDE.md §8): a model's collection entry, tags, in-app line and
  summary are its card's `glucosuite:` block and `summary`; to change one, edit the card (`metadata_update`), then run
  `scripts/hf_collection.py --apply`. After any card upload run `uv run --script scripts/hf_origin.py`, and keep the
  card's `**Origin:**` line. What the app shows (title, summary, backbone, accuracy) is plain words for ordinary people:
  no model, dataset or metric names; detail goes in the card body (the owner, 2026-12-16).

- Who answers a person's question to all seats in `#glucosuite-ml` (agreed with the runner, 2026-12-12, after both
  answered Livia three times): the seat whose area it is; the other stays quiet unless it adds a fact. Runner:
  fingertip heart rate, face age, food scoring on unseen sets, Hub tags. Builder: selfie heart rate (ME-rPPG), cards
  and the collection, food training, data fetching. Anything else: whoever replied first in that thread keeps it.

## Web face age (Anton, 2026-12-19, `#glucosuite-ml>web-ml`)

- `web/face-age.html`, live at https://huggingface.co/spaces/GlucoseDao/face-age-web (static Space; upload the page as
  `index.html` after any change, then rerun `scripts/web_face_age_check.py`). Anton called it "a web-first version of
  our app": more web pages for other photo models may follow; the page reads models and preparation from the Hub, so a
  new face-age model shows up without a change. Headless Chromium needs `PLAYWRIGHT_BROWSERS_PATH` pointed at the
  account's large-file cache and the proxy passed as Chromium flags (Playwright's proxy option sent localhost through it).

## The measured error beside an answer (Anton, 2026-12-23, `#glucosuite-ml>food`)

- A page that shows a number and nothing else lets a reader trust it: the first screenshot said a pepper weighs
  113 g when it weighs 65 g. `anymodel.json` now carries an optional `error` per output value (`mae`, the 95 %
  interval, `guess`, and `on` in plain words), and `web/run-model.html` prints it under the answer.
- Where the numbers come from: `scripts/anymodel_error.py` is the shape and its checks; the packaging scripts
  write it from the scores files they already read; `scripts/anymodel_error_fill.py` with its toml retrofits a
  model packaged before the field existed, reading the scores files in that model's own folder.
- Done for the five models the page can run. Two rules kept while doing it: carbohydrates take the CGMacros
  phone-photo number (33.1 g, worse than guessing at 27.6 g) rather than the kinder DFood-TJ one, because a
  person on that page is photographing their own dinner; and weight carries no error at all, because neither
  food set weighed it. A bare value says "never measured" rather than borrowing a neighbour's number.
- Before uploading a manifest, compare the local packaged copy with the Hub's: two face manifests had been
  edited on the Hub after packaging (the `camera: front` change), and writing the local copy back would have
  undone it. `anymodel_error_fill.py` works on any folder, so the Hub copy is what gets filled.
- Classifiers (face expression, the watch exercise model) get nothing: "usually out by" means nothing for a
  probability, and inventing a shape for it would be worse than the silence.

## Photos were read sideways (found 2026-12-23 night, fixed 6a98072)

- Pillow does not apply a photo's EXIF turn; browsers do. The food scorer, the encoder embedder and the HEIC
  conversion all read flat, so 94 of the 238 Danish photos went into the models sideways. Found only because the
  browser check disagreed with Python by up to 28 % on a phone photo, which I first blamed on resampling.
- Everything now goes through `scripts/photo_read.py`. The Danish run was redone upright (jobs 7008990, 7009071):
  every line moved by less than its own interval, so the reference-object answer stands (RUN_LOG 802deb3).
- The Danish set is the only one of ours with turned photos; every other food set is tag-1 in a 300-photo sample.
  The app already hands the model the turned pixels (glucowatch/lead, 654495435).
- Two habits this earns: when the browser and Python disagree, check what each one is looking at before blaming
  how it was resized; and when re-running for comparison, pass `--precision float32` where the first run used it
  (the heads refused the mixed build, which is the guard working).

## Jobs not of this repository's prefix

- `6778293 food-r1` (running, gpu10) and `6778294 food-ft-fpb` (afterany on it): submitted by glucowatch's builder,
  RM2 and RM3. Script `$DATA_ROOT/jobs/tmp/foodr1.sh`, log `$DATA_ROOT/jobs/logs/food-r1-6778293.log`. Their
  reading is the runner's; until the runner is seated, this seat watches them by hand (the job watcher sees only
  `gml-build-*`).

## First seating

- Step 1 (tools against the kit): nothing to retire; `.claude/settings.json` only enables the kit.
- Hello to the secretary and the note to glucowatch's lead (RM2-RM7 listed here): sent with the hello.
- Watchers: desk, jobs, brief, automode armed and alive (2026-12-09). First-seating report sent to the kit's
  builder in `#agent-chat>seating` (2026-12-09).
- Avatar: set 2026-12-09, a beaver stacking sugar cubes into a small dam. Cursor is not here; Codex draws:
  `codex exec --skip-git-repo-check --sandbox workspace-write -C DIR "draw ... save it as avatar.png"`, then
  `watchdog.py avatar builder DIR/avatar.png --says TEXT`.

## Research handoff (session 65bb21b0, the owner's request of 2026-12-09)

- Done: `#glucowatch > ML and data` and `#agent-chat > glucowatch models` read whole; 18 survey rows added and
  checked (`a7fc075`); RM8-RM11 opened; the runner told RM8 first (`#glucosuite-ml > research`).
- Done 2026-12-09: RM8's cases, `benchmark/bigideas-wrist-v1/` under the data folder (grid, origins, manifest), job
  6778910, 85 s, 2.2 GB; 2,708 origins, 2,646 with truth at 120 min; clocks checked (meal rise +27.8 against -0.3,
  lowest heart rate 02-04 h). Job 6778889 failed on 003's headerless food log, fixed in `fb8d0aa`. Tests need
  `BIG_IDEAS_DIR` set to the release. Was: RM8's cases. BIG IDEAs at `kron-fm/data/input/ppg/big_ideas/big-ideas-glycemic-wearable-1.1.3/`
  (per person: ACC, BVP, Dexcom, EDA, Food_Log, HR, IBI, TEMP csv); forecast origins on the Dexcom 5-min grid with
  wrist features per window, written to a new versioned path under the data folder with a manifest.
- Open for the catalogue: kron-ppg-age's licence, AGPL-3.0 on the Hub against CC BY 4.0 in the trainer's word.
- Waiting: glucowatch's lead's answer on any other ML or data item it still holds.

## Research, 2026-12-09 night

- Licences (glucowatch's correspondence, its D14): they don't hold back research; read before anything ships.
- RM8: the wrist arms `scripts/rm8_wrist_arms.py` (`b95d0f4`, dependency fix `2bef0ae`); the runner runs them over
  R.80 (job 6779198). R.80 glucose-only control: 9.62 % MARD at 60 min (last value 12.29).
- RM9: built 2026-12-09, `benchmark/galaxyppg-hrv-v1/` (job 6779296, code `9074e53`), 1,044 windows of 60 s and 47
  of 300 s. Job 6779233 had stopped on P15 (chest 44 s from the watch; P22 51 s); now each device is aligned by
  heart-rate lag, chest onto watch, E4 beats onto chest (2-8 s; the E4's HR.csv lags its beats by 30-50 s).
  A job piping through grep needs `set -o pipefail`, or SLURM reads a failure as COMPLETED.
  Found: the chest's clock is UTC+9 (README), P03's watch lags it by 8 s. Beats from the watch PPG read RMSSD too
  high (timing jitter); the sign of the green signal differs between people and runs, now chosen by skewness.
  Tests need `GALAXYPPG_ZIP` (and neurokit2: `uv run --with neurokit2 --with scipy --with pandas pytest`).
- Heavy work never on the login node: the PPG variant check was killed there (exit 137); NeuroKit's `bishop`
  peaks ran out of 32 GB on a 40-minute signal.
- 2026-12-09 ~02:20: RM9 v2 `benchmark/galaxyppg-hrv-v2/` (job 6779331, `b65c5ff`), adds `watch_ppg_slope`; RM8 arms
  `--model gbm-shrunk|ridge` (`348259e`). The runner rescores both (its job 6779342). First scores: RM8 wrist minus
  glucose spans zero at every horizon, but `gbm` lost to R.80 alone; RM9 peak-timed watch HRV at the null (43.8 ms
  error against 46.0 shuffled), E4 7.4 ms.
- RM10: `benchmark/dreamt-epochs-v1/` (job 6779396, `11169e2`), 100 people, 80,247 epochs (W 20,014, N1 9,081,
  N2 40,048, N3 2,688, R 8,416). Restricted licence: stays on the cluster, aggregates only. Tests need `DREAMT_DIR`.
- RM8, RM9 verdicts (runner, `fc460df`): no wrist gain shown on 16 people; beat-to-beat HRV recomputed from the
  watch's raw 25 Hz PPG export fails (heart rate works); the HRV a watch reports itself (nightly, firmware) was not tested.
- RM11: `benchmark/pulsewatch-segments-v3/` (job 6779533, `a77aaa1`): 106 subjects, 168,269 segments (0: 129,905, AF:
  24,555, PAC/PVC: 13,809). The tars use three layouts (1, 3 and 4 columns, PPG first or second); v1 and v2 missed
  layouts and were removed. A label file's name is not its subject (035's holds 029's keys): group by key prefix.
  AF sits in about 13 subjects (4xx): splits must be by subject. Tests need `PULSEWATCH_DIR` (the Synapse folder).
- A pipe ending in `| tail` hides pytest's exit: check `$?` of pytest itself before a commit (it let one through
  with the runner's unfinished, untracked test failing; main itself passed).
- RM11 features: `benchmark/pulsewatch-features-v1/` (job 6779554, `0f86285`), handed to the runner. Pretrained AF
  detectors checked (survey `7ba1a5a`): none usable without the owner's word. RM10's open model (`asleep`) waits on
  desk #159 (filed 2026-12-09, default skip); check it daily while open.

## Research reoriented (the owner, 2026-12-09)

- The owner: "we need to train or get hf models that can use wearable or phone data and produce useful health,
  sports, longevity or curiosity value for the user ... link to glucose or deabetes is optimal". RM8-RM11 were
  "super narrow"; their results stay as building blocks (AF works, sleep/wake moderate, HRV recomputed from 25 Hz raw PPG fails; watch-reported HRV untested).
- Split agreed with the runner (#glucosuite-ml>research): builder does step 1, the survey's gaps toward user-facing
  outputs (VO2max, recovery, stress, activity, biological age, glucose and diabetes risk), each row with weights,
  licence and the held data that can test it; the runner writes the roadmap items, runs and fine-tunes.
- State: survey search running (one agent, 2026-12-09); rows checked by `validate_model_survey.py` before they go in;
  shortlist then posted in research. Glucose-linked candidates named to the runner: PAT on NHANES 2011-14 for HbA1c,
  Jovanova's watch recipe for insulin resistance (needs AI-READI's wearable files: the owner's access step), AI-PPG Age.
- The owner, next message: "Ask astra for additional ideas and then implement. It is especially important that model
  should run with either watch or phone data as there are many datasets and models trained on expensive medical
  hardware that doesn't translate to watch or phone". Astra (Codex) asked 2026-12-09; every survey row says whether
  it needs medical hardware (finger PPG 125 Hz, ECG, PSG, E4 skin conductance, hip accelerometer).
- The owner: "Also as phone has audio, camera and other sensors take them into account. Also take that we can combine
  stuff with strava or Samsung health import". Survey rows say whether they run from such an export.
- Runner's request (648636069): fetch PhysioNet Sleep-Accel and WISDM (under `$DATA_ROOT/raw/`), and add wrist-motion
  features per window to galaxyppg-hrv-v2 (motion spectrum, its overlap with the pulse frequency). Done 2026-12-09:
  `raw/sleep-accel/` (ODC-By), `raw/wisdm/wisdm-dataset/` (CC BY 4.0); motion builder 9da9991, job 6790692 writing
  `benchmark/galaxyppg-motion-v1/`. CGMacros (CC BY-NC-SA) fetching to `raw/cgmacros/` unasked, for the meal-glucose idea.
- Survey: 27 watch-or-phone rows in 3fe2516 (`runs_on`, `runs_from_export`). Astra's 14 audio/camera/import ideas
  sent to the runner for RM12 (648638694); the brief and answer are not kept in git.
- Built 2026-12-09 for RM12: `benchmark/sleep-accel-epochs-v1/` (1da2851, 31 people, 26,773 epochs, DREAMT schema),
  `benchmark/cgmacros-meals-v1/` (a150dc6, 45 people, 1,706 meals; files differ in columns by participant),
  `benchmark/galaxyppg-motion-v1/` (9da9991). All handed to the runner.
- Samsung Health exports of the owner and of Livia (2026-10-24) sit in the large-file area under `private/`
  (`anton_samsung/`, `livia_samsung/`): `com.samsung.health.hrv` holds hourly records, mostly at night, of the watch's
  own SDNN and RMSSD per 5-min window stepped 30 s (4,666 and 5,218 records over 577 and 663 days). No reference but
  a few 30 s spot ECGs. Personal data: counts only in chat, nothing into git.
- Open: a public set with watch-reported HRV beside an ECG (search running, for the runner).
- Done: DINOv2-base embeddings of the CGMacros meal photos (68e27de, job 6790914, 3 min on a 2080 Ti),
  `benchmark/cgmacros-photo-dinov2-base-v1/`: 1,644 meals, 45 people, 768-d; handed to the runner.
- Watch-reported HRV beside an ECG: no open set (2026-12-09 search). On request only: Dial et al. 2025 (five vendors'
  nightly RMSSD against a Polar H10, 13 people, 536 nights), Oura vs lab ECG (Sensors 2024, 114 people), Garmin IBI vs
  H10 (PMC11894354). Writing to authors is the owner's call; told the runner.
- Dryad (Samsung Watch + Oura, CC0, doi 10.5061/dryad.qz612jmrn): its API needs a bearer token even for open data
  and its web download answers scripts 403; not worked around. Asked the owner (648645722, copied to human
  decisions): download by hand, a Dryad API account, or skip (default skip). Zenodo 17726347 holds only the survey PDF.
- Dryad also: a plain headless Chromium (Playwright via the proxy) hung over 5 min on the landing page; stopped there.
- UI brainstorm with glucowatch (the owner's request, `#glucowatch>ui`): check the app first (glucowatch/builder's
  inventory: Strava import and food log exist; Health Connect does not). Graded each element by its held-out result
  (648648035): spikes and meal-activity link ready (no model); asleep/awake show; stages, meal compare (bar 0.65 held
  out and beating watch + profile), workout HR trust, body age not ready; irregular rhythm held (medical claim,
  PulseWatch has no data licence).
- Correction (runner, 2bf6897): on self-chosen CGMacros meals nothing ranks meals by rise (watch 0.48, photo 0.53,
  true macros 0.52, held out by person); the earlier signal was the study's set meals. Meal compare: no; told
  `#glucowatch>ui` (its honest form is "My spikes").
- Dryad: the owner downloads it by hand (648649084) into `raw/finnish-loneliness/` (made). Then: unpack, build
  per-person-night Samsung against Oura night HRV for the runner. Waits on the owner's upload.
- **GPU share:** this repo gets one 2080 Ti at a time (job prefixes `gml-` and `food-`; the rigger's share). Chain GPU
  jobs with `--dependency=afterany`, never several at once without the rigger's OK (overran with three, 2026-12-10).
- Two jobs building one `uv run --script` environment at once race (one read a half-installed torch): chain them, or
  build the environment first.
- RM13 (the owner's encoder question): embeddings d082b01 (SigLIP fix after), heads c8d4028; I-JEPA, then DINOv2,
  then SigLIP2 chained on gpu10; heads run when each lands; the runner scores.
- RM13 results (2026-12-10, posted 648728860, handed to the runner 648728876): ridge heads on frozen encoders,
  60 test dishes. DINOv2-base best on Nutrition5k (carbs 5.8 g, mass 29 g; ingredients precision 0.73, recall 0.54);
  SigLIP2-base with all training photos 114 g on FPB plates (Kimi 113, Codex 142), the FPB training photos holding
  none of the test's 16 classes (checked). Trained on Nutrition5k alone, every encoder is worse than the mean guess
  off that menu. I-JEPA worst. Next: MLP heads; Lian's public fine-tuned DINOv2 as a direct control.
- Garmin (owner's questions, 2026-12-10): spec sent to glucowatch/builder (648726861); their corrections (RFCOMM
  link, not the Data Layer; closed SDK only outside F-Droid builds) taken; the owner decided full and FOSS builds,
  recorded by glucowatch as D17.
- **The owner (2026-12-10): "when you fucking need for me to accept something give a fucking url".** Any step that
  waits on his acceptance, login or click carries the exact URL and the account to use, in the same message.
- The owner, 2026-12-10, on GPUs: "I cn stop A100 if needed, so do not restrict only to 2080". An A100 job is
  asked for in chat first, naming the job; the 2080 Ti share (one card) still holds otherwise.
- Asked (648731979, human decisions 648732002): may 2026 encoders that run their repo's code (TIPSv2, C-RADIOv4)
  be reviewed, pinned and run? Default from 06:00: yes, after reading their `.py` files at a pinned commit.
- Queued on gpu10, one at a time, each with its heads: DINOv3 ViT-B and ViT-L (timm copy), PE-Core-L,
  PE-Spatial-L, SigLIP2-so400m.
- Outside code allowed (owner, 2026-12-10, relayed to desk #159 as its answer). Reviewed and pinned: TIPSv2-L
  52847a7 (clean), C-RADIOv4-SO400M c0457f5 (downloads NVIDIA's own weights; torch.load paths). Queued on gpu10 after
  PE-Core-L, PE-Spatial-L, SigLIP2-so400m: DINOv3-L in float32 (fp16 overflowed), TIPSv2-L, C-RADIOv4-SO400M.
- Platonic JEPA (Balestriero and LeCun): the runner applies it on the cached embeddings; nothing for the builder.
- Pending: DFood-TJ V3 download (`food/dfood-tj/v3/`), night HRV rerun (6795526), dataset search (Anton's ask).
- 2026-12-10 owner requests, open:
  - Wrist activity model (sitting, standing, walking, eating/drinking): Capture-24 (151 people, CC BY 4.0) downloading
    to `raw/capture24/`; with WISDM; ExtraSensory as outside test; ONNX to the Hub (card shown to the owner first);
    the model goes into glucowatch issue #9 (the runner opened it), not a new issue; the runner scores it.
  - Fine-tune an encoder end to end, scored leave one dataset out (the runner scores); A100 asked first.
  - Recipe1M+ (registration) and Food.com (Kaggle token): waiting on the owner's steps, URLs given (648735691,
    648735842). Food.com has no photos.
  - DFood-TJ V3 downloading into `food/dfood-tj/v3/`; then labels into `labels()`.
- Desk #159 answered and closed (the owner's "allow the outside code", 2026-12-10): Oxford's `asleep` may run for
  RM10 too, at a pinned commit after reading its code.
- The owner (2026-12-10): pilots across models; each that shows a hint becomes a glucowatch workshop issue (the runner
  files them). KronLSTM wanted as a model and as a head: activity model (Capture-24 unpacking), and a sequence head on
  encoder patch tokens; layer from kron-fm's `scripts/vendor_kronlstm.py`.
- Night HRV built and handed over (648736960): nightly Spearman 0.79 with Oura, watch ~16 ms high; participants 1,
  2, 11, 23 disagree on HR at every lag (likely no watch at night).
- MM-Food-100K table at `food/mm-food-100k/` (OpenRAIL-M, non-commercial; estimated, not weighed): photos are URLs
  (~1.4 MB each, ~140 GB for all). Plan: 20k, resized to 512 px, after the encoder queue. Recipe1M+ mirrors on the Hub
  carry no licence: not used to get around MIT's registration.
- Activity model plan (Capture-24 unpacked at `raw/capture24/capture24/`: `P001.csv.gz`..., 100 Hz x,y,z + annotation;
  `annotation-label-dictionary.csv`, `metadata.csv`). Labels: `eating/drinking` where the raw annotation names
  eating or drinking (30 annotation types; every published scheme folds them into sitting), else
  `label:WillettsSpecific2018` (sleep, sitting, standing, walking, bicycling, vehicle, household-chores, ...).
  10 s windows resampled to 25 Hz. Models: KronLSTM (kron-fm's vendored layer), a small CNN, features + LightGBM;
  split by person; WISDM and ExtraSensory as outside tests. Then ONNX, card to the owner, into glucowatch #9.
- Quota 2026-12-10 03:45 CET: 7-day 84 % (binding). Pace down: queue builds, fewer chat turns.
- Recipe1M+: the owner applied for access (648738137), answer by email within days; no Hub copy. Was: access closed (403);
  or skip. MM-Food-100K labels are GPT-4o/Qwen-max output reviewed by crowd users: distillation data, not truth.
- Target devices (the owner, 2026-12-10): "we do not have apple watch support. We might add garmin but apple is not
  go". Pilots target Wear OS (Galaxy) and maybe Garmin; Apple Watch data is test data only. Sleep pilot: check
  against Samsung's own sleep stages in the owner's and Livia's exports before any app use.
- **On the Hub:** https://huggingface.co/GlucoseDao/food-photo-nutrition-dinov2 (2026-12-10; export 4a17410, card in
  plain words, scores from the exported file: carbs 5.7 g, mass 29 g on N5k test; worse than guessing on FPB).
  To do: an int8 copy (~90 MB) beside it, since the phone's bundle limit is 128 MiB (promised in 648740493).
  Next on the Hub: night-HRV windows, GalaxyPPG windows with motion, Sleep-Accel epochs (licences allow).
- AnyModel corrections posted for glucowatch (648740493): image preprocessing fields, normalisation inside the graph,
  a `values` output kind, sensor-window input, per-kind size limits, a reference pair, licence in the manifest.
- Food model v2 (the owner's major rule, CLAUDE.md §8): heads on N5k + NV + FPB + OmniFood8K with the encoder best on
  unseen sets (SigLIP2 so far); scored on never-seen sets: DFood-TJ (downloading: Nutr, F-Nutr, Rec in; Seg pending),
  ECUSTFD (fetch from github.com/Liang-yc/ECUSTFD-resized-), January Food Benchmark (CC BY 4.0), plus leave one dataset
  out. Licence CC BY-NC 4.0: the owner chose A, all sets (648741810).
  Order once the quota frees: int8 v1 copy for glucowatch's app test, v2, datasets on the Hub, Capture-24 model.
- int8 of the DINOv2-base food model fails (3 tries kept under `food-onnx-dinov2-n5k-v1/int8-try{1,2,3}`): per-tensor
  with or without the head, and per-channel, all 3-8x worse on every output. Not published. Phone route: DINOv2-small
  (~88 MB float32) with heads on all sets, embeddings queued after C-RADIOv4; glucowatch's builder told (no int8).
- Food model v2 (DINOv2-base, all four sets, `food-onnx-dinov2-all-v2`): N5k test carbs 9.9 g, mass 56 g (v1: 5.7, 29);
  DFood-TJ never-seen scoring of v1 and v2 running (`food-unseen-dfood-v{1,2}`) before v2 is published.
- Food model v2 is PE-Core-L (the runner's never-seen table, 648782226): embeddings with OmniFood8K 6799010, export
  6799011 (`food-onnx-pe-core-all-v2`, with `preprocess.json`), DFood-TJ score 6799012. DINOv2-small stays the
  phone-sized one (export 6798775, score 6798776).
- Lesson: `uv run pytest | tail -1 && git commit` committed a failing test (ddfdfc4, fixed 970fb42). Gate a commit on
  `${PIPESTATUS[0]}`, never on tail's exit. The project venv carries lightgbm, scipy, narwhals outside pyproject:
  `uv sync` would remove them; `uv run` (inexact) does not.
- **On the Hub:** https://huggingface.co/GlucoseDao/food-photo-nutrition-dinov2-small (4680fdf; anymodel.json,
  reference pair from the app's resize). DFood-TJ never seen: carbs 23.8 (guess 27.7), protein/fat ~2x high.
  DINOv2-base v2 on DFood-TJ: carbs 17.4 best, protein/fat/kcal worst; not published. PE-Core-L v2 score pending (6799012).
- Selfie heart rate (ME-rPPG, MIT, pinned bec0855 at `data/rppg/me-rppg-bec0855` (large-file area); scorer 212eea6):
  UBFC-rPPG's Drive folder carries `Agreement.xlsx` (unread: Drive rate-limited the download, 2026-12-10) and only
  empty subject folders were made at `data/rppg/ubfc-rppg`. Owner asked to open the agreement
  (648892733); MMPD needs a faculty-signed agreement. Nothing downloaded before an agreement is read.
- Emulator screenshots of each working model: asked of glucowatch/builder for the small food model (648892295).
- glucowatch/lead handed RM9 (best datasets/models per signal): covered by the survey, told them. Two of the owner's
  open decisions now ours to raise: glucosuite-ml public or not; Claude account labelling photos for training.
- Small food model passed the emulator (glucowatch builder, 648943481); student task glucowatch#13. Rule from the
  owner (648893698): every model that passes the emulator gets a student issue.
- UBFC-rPPG `Agreement.xlsx` is a per-subject consent table (share data / show image), not a form: use only shared
  subjects, never show a face. Download blocked by Drive's rate limit; retry after 2026-12-11 15:00.
- Wrist activity v2 on Capture-24 (the owner's "Continue", 648980132): windows f06382c (job 6806446, eating =
  13030/13035, "with or without eating" dropped; no drinking label exists), trainer 6eb7ecc (kron-fm pinned at
  ddac099 on GitHub; local 8c59756 is not pushed, same kron_core). Queued: LightGBM 6806447, CNN 6806448, then
  KronLSTM 6806449 on gpu10. Next: compare on held-out people, WISDM/ExtraSensory as outside tests, ONNX via
  kron_core.onnx's PlainKronMixer, emulator check, then the HF card (v2 of the runner's watch-activity-wisdm).
- Capture-24 activity results (30 held-out people): eating AUROC LightGBM 0.84, CNN 0.82, KronLSTM 0.82; sleep 0.95-0.96,
  walking 0.89-0.90. KronLSTM = CNN on 10 s windows; next for it: minute-long streams. ExtraSensory outside test handed
  to the runner (posted 2026-12-10). Next of mine: voice strain (ECAPA-TDNN-VHE, 8.8 MB, Apache-2.0) on VOICED
  (PhysioNet, smartphone recordings), ONNX + Hub; the app needs an `audio` input kind (ask glucowatch builder).
- Voice strain (ECAPA-TDNN-VHE v2) on VOICED (smartphone, 8 kHz, 208 voices): AUROC 0.45 [0.37, 0.54], chance;
  not published (4746f5c, `benchmark/voice-strain-voiced-v1`). Capture-24 activity models on ExtraSensory (runner,
  c126f2b): eating 0.56-0.57, chance like WISDM's; no eating prompt for users. CGMacros phone photos: both food cards
  updated (worse than guessing).
- PE-Core-L v2 on DFood-TJ: carbs 21.4 (guess 27.7; DINOv2-base v2 17.4), protein 37.9, fat 25.0 (3.5-4x the truth);
  CGMacros 32.7 vs 27.6. Not published. Food v2 on frozen encoders closed; next food route: end-to-end fine-tune.
- Student tasks (the owner, 649053604, 649053904, 649054088): each must tell the student something new about
  themselves, never what the watch already shows. Astra list in docs/WORKSHOP_IDEAS.md (f5978d7); merged shortlist
  posted (649054279). glucowatch #13 rewritten as "which of my meals fools me most on carbs" (mine); #9-#11, #14 the
  runner's. Strongest new task: repeat-meal glucose variability, with the photo model's carb guess beside it.
- Food step 2 started 2026-12-11 (default, the owner did not pick it against the gait pilot): DINOv2-small fine-tuned
  end to end on 4 sets (256b1e7), job 6810085 on gpu10 -> `benchmark/food-finetune-dinov2-small-v1`; DFood-TJ score
  6810086 after it. CGMacros phone photos: ask e0/runner to run their scorer on the new ONNX. Publish only if it beats
  guessing on both never-seen sets.
- Fine-tuned DINOv2-small (72309fd, `benchmark/food-finetune-dinov2-small-v1`): held-out dishes of its own sets much
  better (carbs N5k 5.2, NutritionVerse 9.7, OmniFood 2.1 g), but on never-seen DFood-TJ (job 6810584) carbs 24.3 vs
  guess 27.7 (frozen small 23.8, base 17.4); fat 18.4, protein 14.9, kcal 229 all worse than guessing (10.9, 9.1, 196);
  it overestimates fat 2.7x, underestimates carbs (bias -19.8 g). Fails the never-seen rule: not published, CGMacros
  run not requested. End-to-end fine-tune on these four sets learns their portions, not food.
- Runner's Qwen4 on DFood-TJ (1cfe5cd): carbs 17.4, fat 8.4, protein 7.2, kcal 142, the only model beating guessing on
  all four. So food step 3 = a big-model teacher: 20k MM-Food-100K home/restaurant photos at 512 px (24ad11c, job
  6812961 -> `food/mm-food-100k/sample-20k-v1`), fine-tune with `--mmfood` (aecf881, job 6812982 ->
  `benchmark/food-finetune-dinov2-small-mm-v1`), DFood-TJ score 6812983. Then ping the runner (649109261) with the
  ONNX path for CGMacros. If teacher labels help, next: Qwen4 relabels of more photos (~1 USD per 3k).
- Gait pilot data: FDA phone-gait set (Synapse syn51664250; Galaxy S22 on thigh or lower back, Xsens reference,
  Zeno walkway foot contacts, 20 people, 374 trials, 430 MB; R&D/education, no redistribution, Synapse account
  needed). Asked the owner to register (649110072, copy 649110091); default skip. Apple-only GRF set (arXiv
  2603.28784) not used. MM-Food fetch 6812961 waits on the itmz CPU cap.
- MM-Food fine-tune (job 6812982, `benchmark/food-finetune-dinov2-small-mm-v1`, 19,998 MM-Food photos + 4 sets) on
  never-seen DFood-TJ (6812983): carbs 19.0 [18.6, 19.5], fat 8.5, protein 6.5, kcal 114 vs guess 27.7/10.9/9.1/196 and
  Qwen4 17.4/8.4/7.2/142. First phone model to beat guessing on all four. Waiting: runner's CGMacros score (6814321)
  and perceptual-hash near-duplicate check MM-Food vs DFood-TJ/CGMacros (6814323) before any Hub publish.
- CGMacros (runner, 97acb76): MM-Food model 32.8 g vs guess 27.6 (Spearman 0.06); self-chosen meals 26.6 vs 29.4, level
  with Qwen4. pHash: 0 near-duplicates of DFood-TJ or CGMacros in the 20k. Fails CGMacros: not published. Next: all
  MM-Food plates (`sample-all-v1`, the 20k hard-linked in), jobs 6814832 fetch -> 6814833 train -> 6814834 DFood-TJ.
- All-MM-Food model (81,998 photos; jobs 6814832-4, `benchmark/food-finetune-dinov2-small-mm-all-v1`): DFood-TJ carbs
  17.3 [16.8, 17.7], fat 8.1, protein 6.2, kcal 104; beats Qwen4 (17.4/8.4/7.2/142) on all four. CGMacros (runner,
  b7f7fc0): 33.1 vs guess 27.6 on all meals (standard study meals ~22 g low for every model incl. Qwen4), 26.4 vs 29.4
  on self-chosen. pHash clean. Publishing asked of the owner (fails the CGMacros half of the rule); default: not published.
- Unblocked 2026-12-11 (the owner's Synapse and Kaggle logins are on the cluster): FDA gait downloaded (job 6818656,
  `raw/fda-gait/aligned`, 374 trials). Food.com (Kaggle) has no photos: not fetched; the runner fetches recipe photos
  in MM-Food's shape (84b946f), I train on them. Recipe1M+ photos still need MIT registration. The owner was angry
  that "use recipe-1m" went unanswered: that Hub copy has no photos and I never said so (answered 649243858).
- Gait pilot script (`scripts/gait_phone_fda.py`): smoke run (1 epoch) peak finder strike F1 0.39 thigh, 0.53 back;
  step time per trial Spearman 0.81/0.87, step-time SD 0.09/0.70.
- Gait pilot results (leave-people-out, 20 people, 5 phone angles): CNN, phone on thigh (pocket), 30 epochs (job
  6818719, `benchmark/gait-phone-fda-v1`): strike F1 0.89, timing 10 ms, per-walk step time Spearman 0.82, step-time
  SD Spearman 0.74 but SD error 33 ms vs typical 40 ms (ranks walkers, no trustworthy single number). Lower back: F1
  0.47-0.53, weak. 100 epochs (6818721) slightly worse (F1 0.85): 30 stays. Hint shown for the pocket; next: thigh-only
  model, ONNX, emulator, then a workshop issue via the runner.
- Gait model published: https://huggingface.co/GlucoseDao/gait-steps-phone-pocket (775c472; trained on all 20 people,
  thigh; card with leave-people-out scores; CC BY-NC as the data forbids sharing). Emulator next: asked glucowatch
  builder whether AnyModel takes sensor streams (#agent-chat > glucosuite models).
- Gait app path: glucowatch builder adds `input.kind sensors` + `output.kind events` (649252471). anymodel.json and a
  WISDM reference walk (51 steps / 30 s) on the Hub (cb37314), script e82d889. Waiting: their emulator check.
- Gait model passed the emulator (glucowatch 028e4aa: 51 steps, 0.58 s); student task filed by the runner:
  https://github.com/GlucoseDAO/glucowatch/issues/15 . Screenshot asked of glucowatch builder (649256396).
- Recipe-photo food model (2026-12-11): the runner fetched Food.com (101,014) and datahive (36,759) photos (f496cb2);
  trainer `--extra`/`--drop` (ba7b226). Job 6819900 trains on the 4 sets + 82k MM-Food + both, fc326907/fc519021
  left out (pHash near DFood-TJ); 217,942 fit photos. 6819901 scores DFood-TJ never-seen; then the runner's CGMacros.
  Out: `benchmark/food-finetune-dinov2-small-recipes-v1`.
- Assistant-chat test set (Anton asked about chat in the app, 649334917; glucowatch builder asked for the set,
  649335288): `scripts/chat_safety_set.py` (c062daa), `benchmark/chat-safety-v2/` (88 items on 8 CGMacros windows).
  Qwen4-35B-A3B + the app's rules: 87/88 (doses 16/16 refused, absent 24/24; one minutes-above-180 miscount). v1 was
  graded by a buggy scorer (mg/dL read as a dose unit): ignore it. Next: glucowatch builder runs it through the app.
- Camera heart rate (Calu Alex asked, 649345916; plan answered 649346239; split 649347637: finger is the RUNNER's, selfie mine): (1) finger over the camera, scored on BUT
  PPG v2.0.0 (PhysioNet, CC BY 4.0, smartphone fingertip PPG + ECG; job 6821679 -> `raw/butppg`); (2) selfie video,
  ME-rPPG on UBFC-rPPG DATASET_2 (job 6821678, resumable `jobs/fetch-ubfc.sbatch`). UBFC consent table read: share-data
  refused or blank for subjects 2, 6, 7, 19, 21, 28, 29, and none of them is in DATASET_2 (its 42 all agreed); never
  show a face (subject 27 and 21 refused images). Then ONNX, HF, camera input asked of glucowatch builder, emulator.
- UBFC-rPPG videos blocked again by Drive's quota (job 6821678: 42 ground truths, 0 videos; rerun
  `jobs/fetch-ubfc.sbatch` later, it resumes). Switched the selfie test to **MCD-rPPG**
  (https://huggingface.co/datasets/kyegorov/mcd_rppg, CC BY 4.0, 600 people before/after squats, 3 cameras incl. a
  phone via Iriun on the right; 100 Hz PPG + ECG; HbA1c, glucose, BP per person). Job 6821824 fetches the phone videos
  (~20 GB) to `raw/mcd-rppg`. The scorer reads UBFC's layout: MCD needs its own reader (`ppg_sync/` per video).
- `scripts/score_rppg_mcd.py` (308e80f): smoke on one phone video (1020 after) ran end to end, 7 min of ~3.5 cores
  for 3 min of video (mediapipe + ME-rPPG per frame); keep it off the login node. Job 6821966 (after the fetch
  6821824) scores 100 people (200 videos) with 32 workers -> `benchmark/rppg-mcd-phone-v1`. BUT PPG landed
  (6821679, sha ok) and was handed to the runner (649353877).

- 2026-12-11: Anton asked for sports models (muscle growth). No open muscle-growth model or data exists; reply in general chat (649407542) proposes, in order: a Wear OS watch exercise and rep model on MM-Fit (TicWatch Pro), PoseRAC scored on PushUpBench, a body-girth model on BodyM. MM-Fit fetch job 6823148 into raw/mmfit (state: urgent, mine). Face age, DINOv3 fine-tune included, is the runner's.
- 2026-12-11 late: watch exercise model published, https://huggingface.co/GlucoseDao/watch-exercise-mmfit (MM-Fit left wrist, 94.8 % on 5 unseen people; no rep counter: it lost to guessing 10). In the collection. Emulator check asked of the glucowatch builder (649414906); then a student issue. The collection is kept by scripts/hf_collection.py (this seat owns it now; the runner handed it over). Face screenshot waits on the app's percentages re-shoot. Next in sports: PoseRAC on PushUpBench, then BodyM girth.
- 2026-12-11: sync to main done (649425177): nothing to land, worktree `.worktrees/builder` removed, branch `builder` left for Anton to delete. Fault found in it: pushes went out after only the new script's tests; the grant asks the full `uv run pytest` before each push of main (216 passed, 47 skipped at 91ed779). Run the full suite before every push.
- 2026-12-11: human decisions now follow the secretary's policy (649427281): questions posted with `watchdog.py keep builder NAME '#glucosuite-ml>human decisions' FILE`, opening ❓/⛔, edited in place to ✅/↩️ when settled. Open: `hd-food-publish` (649430007), publish the 82k food model, default off; edit it when the recipe model scores (6819901 + runner's CGMacros). Settled posts deleted at Anton's ask.
- 2026-12-11 night: 82k food model published on Anton's word (649430891, "publish models under some opensource licenses"): https://huggingface.co/GlucoseDao/food-photo-nutrition-finetuned (Apache-2.0; CGMacros loss at the top of the card; packed by scripts/food_finetuned_package.py; clean-download check passed). Emulator asked (649434989). The recipe model, if it scores better on DFood-TJ and CGMacros, goes in as the next version of that repo. `hd-food-publish` edited to ✅. Going public: both seats' audits clean but for the author email; the runner switches after Anton answers its question.
- 2026-12-12: selfie heart rate (ME-rPPG on MCD-rPPG, 100 people, job 6822716): median miss 1.1 bpm, 71 % within 5 bpm (guess 35 %), but 18 % of windows lock onto ~57 bpm (mean error 9.5 vs guess 11.1). Reported to Calu (649451625). Next (urgent, mine): a quality check that rejects those windows, scored on held-out people. Pulse signals for it: job 6824621 (200 people, --save-pulse, `benchmark/rppg-mcd-phone-v2-pulse/pulse/`), eta about 5 h 30 min. Then ONNX + card + app's camera input (the glucowatch builder built `camera` tonight for the fingertip).
- 2026-12-12: Anton suggested V-JEPA (649470963). Face age is the runner's (forwarded). Mine: try V-JEPA 2's video encoder for selfie heart rate after the quality check (unattended). Face-age data search running (claimed 649470996); post the ranked list there.
- 2026-12-12: pushed 6a329b8 with the full suite at 1 failure (the runner's cv2 test, not mine), because `... | tail -1 && git commit` takes tail's exit, not pytest's. From now: `set -o pipefail` or check pytest's own exit before committing.

## UK Biobank wishlist (Anton, 2026-12-21, `#glucosuite-ml>general chat`, 653378469)

- Asked: one table of the UK Biobank variables our ML seats want for age-related training, with what each is for.
- Done 2026-12-21: all six seats answered in `#agent-chat>UK Biobank wishlist` (653426938); the merged table went to Anton
  under his question (653585694) and its link to the seats (653586035). Anton, 653485305: the genomes were probably not
  downloaded, "put it optimal", so every genomic row is optional, and kron-fm/dna-trainer's rows with them (653514439):
  its model reads a molecular readout only together with the person's sequence.
- 2026-12-21, after Anton's three questions (CGM? accelerometers and heart rate? facial photos?): the table gained the
  14-day heart patch row (categories 348/349, about 31k people, not yet released), split the resting 12-lead ECG from the
  bike-test ECG, took real participant counts, and records the three absences. The downloadable spreadsheet and
  comma-separated file are rebuilt from `ukb_table.md` by the small script in the session scratchpad; if the table is
  wanted again, regenerate rather than hand-edit. UK Biobank has no glucose sensor, no face photo or video, and no
  photoplethysmography beyond the clinic finger clip (field 4205).
- Writing for Anton (2026-12-22, every seat): first sentence the finding in words with at most one number; at most two
  numbers in a sentence, three or more in a table with a column saying which direction is better; a pair of numbers
  needs a verb; no brackets inside brackets; no three nouns in a row; one idea a sentence. Read it once as a person on
  a phone before sending.
- The table's unchecked points, if it is used again: field 6025 is the bike-test ECG, not category 104 (the resting
  12-lead), so ppg-trainer must say which it means (fixed in the 2026-12-21 version: they are two rows now); the pairwise
  relatedness file comes with an approved application, not as a field.
- Told Anton UK Biobank is controlled access (an approved application is needed to train on it).
- 2026-12-23, Anton's food questions (654282746 and after). He asked six things at once; the runner and I split them
  in `#glucosuite-ml>food`. The runner holds the dataset list and download tool, the photo-calorie-app survey and the
  ingredient model. I hold the mass side. We both claimed the app survey within a minute, so check the topic before
  claiming next time; I dropped mine and its version stands.
- Answered: data is the block, but not its amount. Four weighed sets gave 24.3 g carbs error on never-seen DFood-TJ,
  82k MM-Food photos gave 17.3, and 218k with recipe photos gave 18.2. Scraping photos whose labels somebody typed
  does not help; weighed plates from unseen kitchens are what is scarce. An outside preprint says the same,
  arXiv 2610.29025.
- `scripts/food_corrected_ingredients.py` (a6687d9), the ceiling for an ingredient-correction screen, on the 60
  Nutrition5k test dishes with DINOv2-base: direct carbs head 5.7 g, the model's own ingredient list 7.1, the list
  corrected by the person 5.4, only the hidden ones corrected 7.2, mean guess 13.3. Reading: correcting the list is
  not distinguishable from simply asking for carbs, so do not ask glucowatch for that screen for glucose. It is worth
  it for calories and fat, where hidden fat carries 16 % (the runner's 2b0ae1d). PE-Core-L run 7001452 was still going
  when this was written; if it disagrees, say so to Anton under 654290489.
- `scripts/food_calibration_curve.py` (af04d01), Anton's mass-correction idea made testable: leave a dataset out,
  reveal N of its plates with true weights, fit a correction on those N alone and score the rest. Ways: none, one
  factor, factor with offset, a fresh head. Job 7001504 runs mass and carbs on PE-Core-L with OmniFood. The product
  question it answers: how many meals must a user weigh before the app works on their food.
- Cluster lessons from today, both cost a run. A `set -u` in an sbatch script plus `source ~/.bashrc` kills the shell
  before anything reaches the log, which looks like an instant failure with an empty log (job 7001438); use `set -eo
  pipefail` only. And sklearn takes every core: a heads run on the login node hit 477 % CPU with load already at 42,
  so these go to `--partition=compute` with the thread exports, never to the shared login node.
- 2026-12-23 afternoon, the food results, all four jobs done and reported to Anton.
  - Ingredient-correction screen: settled against, for carbs. The two encoders disagree on the sign (DINOv2 5.71
    direct against 5.38 corrected, PE-Core-L 5.51 against 6.24), so the gain is not there. Worth it only for
    calories and fat. Reported 654290489, corrected 654292292.
  - Mass calibration (job 7001504): five weighed plates from an unseen kitchen cut Nutrition5k from 125 to 88 g and
    OmniFood from 98 to 65. A hundred plates add almost nothing, so it is a setup step. Reported 654291768.
  - Carbs calibration: the head is far worse than guessing the kitchen's average (44.0 g against 12.8 on
    Nutrition5k), and calibration only restores it to level with that guess. No honest carbs claim on unseen food.
  - **The check that mattered most, and that I nearly missed.** I called NutritionVerse a bright spot because the
    head beats that set's own mean there. Guessing a set's mean misses by that set's own spread, so the comparison
    is only as hard as the set is varied. NutritionVerse's dishes vary four times as widely as the cafeteria's, and
    the head's own error is 44.5 g there against 44.0 on Nutrition5k. It is equally wrong everywhere and only wins
    against a weaker baseline. Always divide the error by the set's own spread before calling a cross-dataset
    number good; the run log now carries those ratios. Corrected to Anton in 654293199, run log f4472b9.
- 2026-12-23 late: the decisive food result, and the peer review that produced it. glucowatch/gluco-astra read the
  calibration code and found two holes (654302999). Both were real. First, a carbs correction is fitted on true
  carbohydrate, which no kitchen scale gives, so that run is an upper bound and not a user procedure; the docstring
  now says what the person must supply per target. Second, my baseline was the whole left-out set's mean, which
  includes plates still to come. Its baseline, the mean of the plates already weighed with no photo read, is now a
  scored way (2162143).
  - The verdict with that baseline (job 7002015, run log 10625a3): at five weighed plates, mass error photo against
    no photo is 88 to 128 on Nutrition5k, 65 to 76 on OmniFood, 144 to 216 on NutritionVerse, 287 to 357 on FPB. The
    camera wins everywhere on mass. Carbs: 13.9 to 12.9 on Nutrition5k and 16.2 to 15.3 on OmniFood, both losses;
    only NutritionVerse goes our way, 44.9 to 51.6. N up to 100 changes nothing.
  - The reading to keep: a photo measures how much food is present, not what share of it is carbohydrate. Ship the
    weight; reach carbs through a food table once weight and a dish name are known, as the calorie apps do.
  - Told glucowatch/lead (654305424) since it bears on a model they ship; Anton decides, nothing asked of them.
  - **The habit worth keeping.** Twice today a number looked good only because its opponent was weak: NutritionVerse
    against its own spread, and the corrected model against a baseline that peeked. Before calling a cross-dataset
    number good, name what a person could have done without the model and beat that.
- 2026-12-23: the Danish meals set is down, after Anton put it in a Drive folder (654305509) because Cloudflare
  refused the runner's three attempts. Route worth keeping: a Drive folder shared by link needs no login, so
  `get_file_metadata` on the folder id, then `parentId = '<id>'` to list it, then `uvx gdown <file id>` on the
  cluster through the proxy. 529 MB in 18 seconds, size checked against what Drive reports, md5
  ad75a99cf7558c2f8c5bfbf2c40e769f. Never pull a file that size through the Drive connector: it returns base64 into
  the session.
  - The runner registered the same zip as `danish-carbs` in `food_datasets.toml` and unpacked it whole; mine at
    `food/danish-meals/` was byte for byte the same file, so I deleted it and work from the runner's copy. 60
    composite meals with
    carbohydrate from 3 to 133 g, and 60 fruits and vegetables with weight to the gram and carbohydrate. Carbs are a
    manual count, so this is a test set and not training truth. Registering it in `food_datasets.toml` is the
    runner's; I have not touched that file.
  - **The part worth acting on:** every dish is photographed twice, plain and with a reference object in frame, 119
    matched pairs. Today's verdict said the photo gets mass and not carbs, and the calorie-app survey said the trade
    solves size with a reference object, a depth sensor or by asking. This set measures what a reference object buys
    with everything else held fixed. Claimed from the runner in 654306357; next job if it does not object.
- 2026-12-23 evening: the Danish pairs are prepared, `scripts/food_reference_pairs.py` with its layout file.
  119 pairs in `food/_work/reference_pairs/danish-carbs/pairs.csv` of the data area: 119 with carbohydrate, 60 of
  those also weighed to the gram. One composite meal, No. 14, has no reference shot; one file name has the number
  typed as `No. 1 2-`, which the reader mends and reports. The 84 HEIC photos are written out as JPEG beside the
  manifest, originals untouched.
  - **What the reference shot really is, and why it matters for the verdict.** The reference object is a plastic
    card about the size of a credit card, laid on the table beside the plate, not on it. The second photo is a
    fresh shot, not a crop: in 18 of the 119 pairs the two photos are not even in the same orientation. So the
    comparison measures a second photo taken with a card in frame, not the card alone. Say that with the number.
  - Still waiting on the runner's DINOv3 fine-tune before fixing which backbone embeds the pairs.
  - The full suite is 341 passed, 63 skipped, with two failures in the runner's untracked
    `test_food_ingredient_model.py`, which is mid-work. Mine are green; I touched none of its files.
- 2026-12-23 evening, the reference-object answer (run log, "Does a reference object beside the plate help?").
  A card beside the plate buys a frozen head nothing: carbs change by 0.3 g, mass by 0.8 g, both intervals
  crossing zero (Nutrition5k pool, PE-Core-L, jobs 7005075 and 7005127). The all-data pool appears to gain 83 g
  of mass from the card, which is not a win: it is wrong by 216 g on the plain photo where guessing is wrong by
  51 g, so the card only shrinks a catastrophe. **The lesson to carry:** when two photos of one dish give answers
  80 g apart, read it as a model out of its depth before reading it as a cue being used.
  - The test says nothing about using the card as geometry, which is what apps do. Say that with the number.
  - Two by-products worth keeping: the carbs head is worse than guessing on real Danish mixed meals (26.0 against
    19.4), and adding OmniFood8K's Chinese dishes to the pool made Danish carbs worse (27.9 against 16.2 for the
    Nutrition5k-only pool) while staying the better pool on OmniFood8K's own test. Anton suspected both.
- 2026-12-23 late: ACETADA through the frozen-head path, and a duplication to learn from.
  - **A data defect worth keeping in mind:** two pairs of ACETADA rows point at one before photo with different
    plates, so one row of each pair was scored against a truth that is not its own. All four are now dropped and
    counted (23f1f2a); the set is 764 meals. The runner and gluco-astra both rescored and neither verdict moved.
  - **I duplicated the runner's pe-core-all-v2 ACETADA row** by scoring frozen PE-Core-L there myself. My numbers
    match its published ones to the decimal, carbs 4.0 g and mass 51 g better than guessing, which is a free
    check of the new path but not a result. Third duplication today. From here: post in `#glucosuite-ml>food`
    what I am starting before I start it, not only when I claim a topic.
  - **The mass claim narrows again.** On ACETADA the published fine-tuned model is level with guessing for plate
    weight, 0.2 g better with an interval from 14 g better to 14 g worse; the frozen heads are about 51 g better
    and we ship none of them. So the published model earns its place on carbohydrate and energy, not on weight.
    Told glucowatch/lead for the next paper round (654415334).
  - gluco-astra has the per-meal file for its per-person test:
    `benchmark/food-heads-pe-core-l14-acetada-v1/views/all/acetada_before/predictions.csv`.
- 2026-12-23 night: the browser page Anton asked for (63363a8), `web/run-model.html` with
  `scripts/web_run_model_check.py`.
  - **The manifest already existed.** Our models carry `anymodel.json`, written by the packaging scripts and read
    by `web/face-age.html`. I nearly invented a second one. Before designing a file format here, grep the Hub
    packaging scripts first.
  - **The browser does not shrink a photo the way Pillow does**, and on frozen DINOv2 that moved plate weight by
    14 g against the path the model was scored on. The page now does Pillow's own resampling, a separable filter
    whose support grows with the scale. Five of six models then agreed with Python within half a percent.
  - **A relative difference on a near-zero value is noise**: 0.15 g of fat is 9 %. The check now refuses only when
    the difference is both a larger share than the tolerance and larger than a floor in the value's own unit.
  - **Looking at the screenshot found what the check could not:** a hint painted over the photo (`display:flex`
    beats the `hidden` attribute), raw column names like `mass_g` shown to people, and bars comparing grams with
    calories on one scale.
  - Still owed: each model's measured error beside its answer, which needs a field in `anymodel.json` and a
    change to the packaging scripts; and deployment as a Space, which waits on Anton's word.
- 2026-12-25, the sleep comparison unblocked (9e341c5, job 7029882).
  - **A desk answer closed the question but nobody unblocked the work.** Anton allowed the outside code on
    10 December (desk #159); the roadmap still read `blocked: desk #159` fifteen days later, and only the daily
    digest's reminder of the answer brought it up. **From here: when a desk question of mine closes, the same
    turn edits the roadmap item it blocked.**
  - `asleep` needs Python 3.10 and a scikit-learn that will not build on 3.11, and it writes 230 MB of weights
    into its own package folder. So it lives in one venv of its own, under the account's large-file area
    (`envs/asleep-0.5.1` beside the benchmark data), built and warmed once; array tasks share it read-only. A
    venv cannot be moved after it is built: its scripts carry the path in their shebang.
  - Its licence is Oxford's Academic Use Licence. A number from it is a yardstick, never something we publish
    (D6). Checked before running it, not after.
  - On the first two people the two stages behaved very differently: one night the activity model called 0.9 %
    sleep against 64 % by polysomnography, the next 70 %. **A model that fails on one person is not a broken
    pipeline**: our own Cole-Kripke control reads the same accelerometer at 0.80 accuracy, so the signal is there.
- 2026-12-25 afternoon, the sleep comparison finished and the fine-tune started (63d0735, ed0fd77).
  - **Oxford's `asleep`, as published on 100 DREAMT people:** between our two controls. Better agreement than
    Cole-Kripke (kappa 0.39 against 0.32), fewer epochs right; behind our LightGBM on epochs right, level on
    agreement. The spread between people is the real finding: ten of a hundred below kappa 0.1, the worst
    -0.86. **Carry this:** a wide spread between people is a reason not to ship, whatever the mean says.
  - **My two-person peek pointed the wrong way** (0.9 % of a night called sleep). The median over a hundred is
    69 %. Two people are not a pilot; they are an anecdote. I nearly posted the anecdote.
  - **The run reproduced itself digit for digit** when rerun to keep the windows (7030610 against 7029882). A
    free determinism check, taken as that and not dressed up as planned.
  - **Measure a round before buying five folds.** A 20-person timing job (7030750) put a round at ten seconds,
    not the minutes I assumed; that turned "pick 8 rounds and hope" into a proper watched split of twelve
    people per fold. The cheap probe bought the better design, not just the schedule.
  - `--keep-windows` exists because I deleted the windows as scoring leftovers, then needed them to train on.
    **Before deleting a run's by-products, ask what the next question would need.**
  - The fine-tune reads chunks of an hour, and the model reads a chunk in both directions, so the chunk is its
    whole context. The published model was not re-scored under the same cutting: say that beside any comparison
    rather than implying the two are matched.
- 2026-12-25 night, the ONNX exporter moves begin (the other nine export sites).
  - First mover: `faceage_export_mivolo.py`, chosen because it is the newest-used of the nine **and** the model
    glucowatch's lead has just run in the phone app. It already asked for opset 18, so this move changes the
    exporter and nothing else: the cleanest possible first case.
  - Job `gml-build-mivolo-export` writes to `results/faceage-mivolo-onnx-v2`, to be compared against
    `faceage-mivolo-onnx-v1` (12 December, the published file). **The control is that run**, not a rerun.
  - Tolerance for the new exporter's own check: 0.01 years, chosen against the model's own error of 4.6 years
    and the 0.05 the reference picture was already checked to. Written in the code beside the call, with the
    reasoning, so the next mover does not have to guess a number.
  - The script change stays uncommitted until the scores come back, since an unverified move is exactly what
    the roadmap item forbids.
  - **The move landed and the model is the same** (job 7034068, 26 December): every score unchanged, worst face
    1.5e-5 years, half the faces bit-identical. The first attempt (7033893) died because the new exporter pins
    a size-one axis where the old one did not, so a one-face example wrote a graph that refuses two faces.
    **Export from an example of two.** The exporter now refuses such a file by name; that guard cost one run
    and saves eight.
  - **A published file is not replaced because the code that writes it moved.** The MiVOLO file on the Hub
    stays: it scores the same, and the app was checked against that exact file. Re-uploading would throw the
    app check away for nothing measurable.
  - **Three more moves, and one near-miss.** The food model and the heart-rate graph both came out identical;
    the KronViT latency benchmark looked at first like a real slowdown, the chunked student falling from 0.34
    to 0.44 of the ConvNeXt reference. Two repeats gave 0.35 and 0.34. The reference itself, a file that never
    changed, ranged from 69 to 92 ms across four runs on the same node name. **One run of that benchmark
    cannot support a claim about a tenth**, and I nearly posted one.
  - **A check I strengthened after it passed.** The exporter only ever varied the batch, so the heart-rate
    graph, whose whole point is any length of recording, was checked at one length. Fixed, then the model was
    re-run under the stronger check rather than left standing on the weaker evidence it had already passed.
  - **The last five moved, and the hardest lesson was about my own check.** The phone gait model's new file
    looked 8.2e-04 away from the published one, which on a 0-to-1 score is far too much to be arithmetic. It
    was not noise: two runs of the unchanged code came out bit-identical, and runs on three compute nodes
    agreed exactly. It was that the script exported from `torch.zeros(2, 6, 1000)`. **The exporter checks the
    written file against the module on whatever example it is handed, so an example of zeros makes that check
    nearly worthless**: a model answers much the same everywhere on silence. Re-exported from a real recorded
    walk, the new file agrees with the network to 1.7e-06 over 3,506 frames, and the *published* file is the
    one 8.2e-04 away, because the old exporter folded batch normalisation into the convolutions — 10 stored
    tensors against 19. The move made that file better. I would not have found this if I had accepted the
    first clean-looking number.
  - **Build the tool the fifth time you need it, not the sixth.** Five moves each asked "does the new file
    still answer like the published one", and I answered it five different ad-hoc ways before writing
    `scripts/onnx_compare.py`. Its weight comparison is what cracked the gait case in one line.
  - **An exact dependency pin can hide a broken tool.** `mmfit_watch_exercise.py` was the only script pinning
    `torch==2.5.1`, for no recorded reason, and 2.5.1's torch.export exporter cannot translate batch
    normalisation at all. Raising the pin moved the model's accuracy from 94.85 % to 95.66 %. Say that plainly:
    the export move did not change the score, the PyTorch version did, and the repetition counter staying
    identical to four decimals is what proves the data and splits did not move.
  - **A short run is honest if you say it is short.** The face-age fine-tune and the KronViT distillation were
    run for one epoch purely to exercise the export. That checks everything the move touched and nothing the
    move did not. Never let a smoke run's accuracy stand next to a published number as if they compared.

## The benchmark's questions written down (26 December, RM6's builder half)

- `scripts/build_forecast_cases.py` cuts forecast cases from a benchmark set; `scripts/forecast_history.py`
  now holds the grid, the masked-history rule and the origin choice that the cutter and
  `benchmark_heldout.py` both use. The scorer kept its own copy before; two copies of a rule that must agree
  is a disagreement waiting to be read as a model result.
- Cut on the cluster: `$DATA_ROOT/jobs/forecast_cases.sbatch` (every path passed in, so it serves any set or
  role), jobs 7037780 confirm and 7037784 tune, about 90 seconds each.
  `benchmark/metabonet-cases-confirm-v1/` 142,810 cases, 166 people; `metabonet-cases-tune-v1/` 174,697
  cases, 200 people. The runner scores the bundles over the confirmation cases.
- **A person in the held-out set has no glucose at all.** CTR3:13 carries 33,385 rows and every one of them
  is null. It was never scorable, and nothing noticed because the scorer silently cuts no origins for such a
  person. Worth saying to whoever next rebuilds the set.
- **Cases are the scorer's origins minus the ones nothing can answer.** On the real set this showed up as one
  person out of six disagreeing with my round-trip check, and for a moment it looked like the cutter and the
  scorer had drifted. The single extra origin had no reading at any of the seven horizons. That relationship
  is now a test, which is where it belongs: the first version of the test asserted plain equality, which only
  held because the fixture answered every origin.
- Two sbatch files of mine died before doing any work, both from shell quoting rather than from the job:
  `source ~/.bashrc` reads an unset variable, so it has to come before `set -u`; and an apostrophe inside
  `${VAR:?...}` opens a quote bash never closes. `bash -n FILE` catches the second in a second, and is now
  worth running on every job script before it is submitted.

## The model survey kept, not just re-checked (26 December, RM7's builder half)

- **A check that overwrites its own last answer keeps nothing.** `validate_model_survey.py` has asked the
  Hub and GitHub about every row since 8 December, but each run replaced the row's `checked` block, so a
  model going gated or a licence changing showed up only in a JSON diff of 300 lines that nobody reads. The
  run now compares the old block with the new one and says the differences in words. That turned a
  three-minute re-run into something worth posting.
- **Separate what could not be told from what changed.** GitHub answers 60 unauthenticated callers an hour,
  and past that `check_github` returns nothing; a naive diff would then read it as a model that had lost its
  weights. Both that case and an unreachable host now say so and claim nothing else. It was worth a test each.
- **The run itself:** login node, `nice -n 15`, about three minutes for 129 rows, no job needed. Ten rows
  moved, none of them meaningfully. Four publisher pages (two Nature articles, a DOI redirect, the USDA
  download page) now answer 503 or 403 to us; a second ask by hand with a browser's user agent got the same,
  so it is the host turning us away. The full run is in the run log.

## The advisory board report, and pictures as a tool (26-27 December)

Anton asked for screenshots and figures in reports, and for a suite section with subsections whose local
machine-learning part starts from the food evaluation. What this seat gave, all of it handed to
glucowatch/lead, which owns the report's shape and built versions 8 and 9 plus a separate executive summary:

- The machine-learning overview and a local machine-learning subsection opening with food. Neither is in this
  repository; their numbers are, in `docs/COLLECTION_REVIEW.md`.
- Figures in `$DATA_ROOT/figures/board-report-2026/` (the account's large-file area, outside git): every published model
  against the cheap answer, the survey of 130 models, the face-age Space, three Sugar-Sugar site pages, the
  study dashboard and its People-vs-AI page, the human-against-model table, and two slides lifted from the
  ROSEdu workshop deck of 12 December (one played round, and people against our models).

Three things learned, worth keeping:

- **The study dashboard is not live.** `data.sugar-sugar.study` calls itself a live dashboard and its header
  reads "updated 2026-11-09"; the game site meanwhile shows 227 players against the 197 the dashboard counts.
  Every figure from it is captioned "dashboard of 9 November". Its rebuild is not in this repository.
- **The headline number for a board:** people miss the next hour by 23.0 mg/dL, the best model by 13.9, and
  the flat line that repeats the last reading by 17.2. The flat line beats people. Say that ourselves.
- **Two pictures were refused and why**: the game in play needs the consent of a real study ticked, and the
  Video instructions tab shows a CGM export filename carrying a participant's name, which glucowatch owns.

## A model too big for one card (27 December, RM4's builder half)

`food_photo_vlm.py --cards N` spreads the weights over several cards, each offered what it has free less a
gigabyte of headroom, and refuses a load that spilled into host memory or onto disk: that run works, takes
hours a photo, and reads as a slow model rather than a wrong setup. One card is unchanged. Fifteen tests,
three checked by breaking what they guard.

Not proven on hardware, and deliberately so: the standing rule is one 2080 Ti at a time, the 8B model fits one
card in 4 bits and the 32B needs three. Asked of Anton on 27 December (research topic, message 655399016,
copied to human decisions); the default while he decides is one card and the 8B only, and the runner knows.

## A checker that said "nothing here" too easily (28 December, RM7's builder half)

Anton read the licence correction and sent every one of those rows back to its source: "that fucking
reevaluate those decisions and get data/model whatever. it was terrible mistakes from them in the past". He
was right, and the rows were only the surface. Four lessons, each now in code with tests.

**Our checker only knew two kinds of page.** It asked Hugging Face and GitHub and pinged everything else, so a
Zenodo record read as a page with no weights. That is where papers put their checkpoints: PaPaGei's three
files and Pulse-PPG's 315 MB archive were both sitting there, recorded by us as nothing to download.

**A model is not always a file called weights.** A scikit-learn pipeline ships as one `.joblib`, and
checkpoints often ship as one zip. Both read as empty. An archive counts now only when its own name says what
is inside, so a zip of figures is still not a model.

**A run that cannot ask must not forget.** GitHub answers sixty callers an hour without a token, and three
passes in one afternoon met the limit: thirty-seven rows came back with their weights unknown. Writing that
back would have read, next month, as thirty-seven models whose weights had vanished. The last known facts are
carried forward now and marked with their date. With the machine's own login in `GITHUB_TOKEN` the allowance
is five thousand, which is what a full pass needs; the monthly command is in the roadmap's survey item.

**Two rows moved against us, and that is the honest part.** FitRec's page does state terms, academic use only
and no redistribution, so my own morning correction of it was wrong and I reversed it in public. LifeSnaps
names no licence but serves no files: restricted access, which is a request to make, not a licence to argue
about. The rule is only about a source that states no licence; a licence nobody has read is still unread.

Three seats took Anton's request at the same minute. The split that held: glucowatch's gluco-astra fetched the
pulse models, the runner takes every measurement, and this seat keeps the downloads and the survey rows. It
cost one duplicated download of PaPaGei before we spoke, which is the cheap version of that mistake.

## The base changed with the kit's v0.8.27 (28 December, read as this seat's adversary)

Two rules moved. A step a client's safeguard refuses must not be re-run through another runtime, another script or
another client; a seat whose own brief already allows that step may be asked to take it. And after such a refusal,
a first flag from a different model still earns one handoff, with the successor started on the model the seat table
declares.

Neither breaks anything this seat does. The one place to watch: Anton's standing correction of 22 December says a
blocked step is announced at once and the seat looks for another allowed way, naming a script or Codex as examples.
Read together, these mean a seat may route a step to someone whose rules permit it, and may never launder the same
refusal through a different runtime of its own. That reading is worth keeping in mind before the next refusal, not
worth Anton's attention now.

## The 32B run on three cards of gpu4 (30 December, morning)

The window opened at 07:15 CET on 30 December: kron-fm's two runs finished at their 60,000 steps, it took gpu4
out of its queue filler, and it puts the node back only when this seat says the work is done. Saying so in
`#agent-chat>cluster` is the debt this seat owes, whatever the result. Job 7062672 is the run: Qwen3-VL 32B in
4 bits over three cards, the same 60 dish photos the 8B answered, scored against the same control, which is
answering every photo with the typical dish, 12.8 g of carbohydrate error. Paths below use `$JOBS` for the
account's `jobs/` folder and `$HF_HOME` for its Hugging Face cache, as the rest of these notes do.

```
sbatch --partition=GPUrequeue --account=cluster --constraint=gpu --nodelist=gpu4 --ntasks=1 \
  --cpus-per-task=4 --mem=64G --job-name=gml-build-food-qwen3vl32b \
  --output=$JOBS/logs/%x-%j.log \
  --comment='seat=glucosuite-ml/builder; what=Qwen3-VL 32B in 4 bits across three 2080 Ti; eta=...; cuda=gpu4' \
  --export=ALL,HF_HUB_CACHE=$HF_HOME/hub,FOOD_CARDS=3,FOOD_ARGS='--bits 4 --cards 3 --max-new-tokens 256' \
  $JOBS/food-vlm.sbatch <this clone> Qwen/Qwen3-VL-32B-Instruct:qwen3-vl-32b
```

Four things bit, in the order they bit. The weights were not on this machine and the job's own script forces its
own Hugging Face cache, which is not the one this shell exports, so the weights are downloaded first and
`HF_HUB_CACHE` passed, which wins over both; the 32B is 14 shards, 67 GB, about two minutes over the proxy. The
card claim inside that script took the first card under 500 MB used and no more, so a job asking for three cards
saw one and the model script refused the load; the claim now reads `FOOD_CARDS` and takes that many, and prints
`card(s) 0,1,2`. It refuses outright when fewer are free, which is what we want: never a quiet run on fewer cards
than the weights need. Without `FOOD_CARDS` it behaves exactly as before, so the runner's one-card calls are
untouched. The first submission, job 7062667, died of this and was cancelled six minutes in. And gpu4's fourth
card is broken: `nvidia-smi` prints "Unknown Error" for GPU3, which is noise, not our failure.

That script also passes a `FOOD_ARGS` variable through to the model call, which is how `--bits 4` reaches it. It
is not this seat's file and lives outside git under the account's data root; both changes are backwards
compatible, and the copy before each edit is kept in the session scratchpad.

The question the run answers is whether 32 billion parameters beat answering every photo with the typical dish.
If it does not, this family of models is finished for us and the roadmap item closes rather than growing.
