# Changelog

Newest first.

## Unreleased

- One table of the models we trained that worked, kept as the first post of the chat's `models` topic (Anton's ask,
  2027-01-01). `scripts/trained_models.toml` lists them with their training data, test, baseline and verdict, and
  `scripts/trained_models_post.py --check-hub` makes the post, refusing when a model on the Hub is in none of its lists.

- NormWear-2 scored on the standby questions (run log, "NormWear-2 on questions 2 and 1"). As a frozen encoder of each
  day's minute heart rate and steps, with a small logistic head, it catches more illnesses than the personal
  resting-pulse rule at 0.25, 0.5 and 1.0 false prompts per person-month (46 of 92 against 32 at 0.5). Zero-shot it
  forecasts the next hour's pulse 1.4 bpm better than the same-hour rule, but 0.5 bpm worse than the models trained
  here. Its forecast batch is now 64 windows.

- NormWear-2 (Apache 2.0, pinned Hub revision, run frozen with its own code) is a method of both standby scorers. In
  the illness scorer it embeds each day's minute heart rate and steps, z-scored against the person's own previous 28
  days, and a logistic head is fitted in the same person folds (`--methods normwear2`). In the pulse scorer it
  forecasts the next hour zero-shot from 7 days of 5-minute heart rate and steps (`--models normwear2`). The model
  cannot read a missing value, so heart-rate gaps are interpolated and missing steps are 0.

- The published selfie heart-rate model takes its frames on an even 30 Hz clock (`input.clock` in its manifest) and
  misses by 6.7 bpm on average instead of 8.5, with the quality gate refitted for it (run log, 2027-01-01). The gate's
  export check knows one more kind of float32 tie.

- The standby pilot's results are in the run log: next-hour pulse (KronLSTM, GRU and gradient boosting all about
  1.8 bpm under the same-hour control on people never trained on), prompts before an illness (92 events on Stanford's
  Fitbit wearers), and glucose with the watch's pulse and steps on HUPA-UCM (no help; KronLSTM worse).

- The standby illness scorer says how many events each method caught a day or more before the event's day (not only
  within the span from 7 days before to 3 after), with its difference from the control. It also says why an event
  could not be scored: outside the wearable record, too early for a 28-day baseline, or too little watch data. An
  event with no date in the paper's table is left out and named. A random-score floor (`chance`) is scored beside the
  rules. The shared training loop can take each step's batch in parts (`accum`), because the pulse KronLSTM over
  2,016 steps ran out of an 11 GB card at 128 windows at once.

- ME-flow, the best face-video pulse model of the open-rppg package, runs as one ONNX file (`scripts/me_flow_onnx.py`),
  2.6 MB, with the same inputs and outputs in kind as the ME-rPPG in our app package. On a real face video its pulse is
  the package's to 1e-5 of the pulse's spread. `score_rppg_zoo_mcd.py --model ME-flow.onnx` scores it.
  `--clock-hz 30` puts an ONNX model's frames on an even clock first, by open-rppg's own rule, which ME-flow needs.

- Three scorers answer the standby-pilot brief's questions on people never trained on, each against a named
  control with 95 % intervals bootstrapped over people: `standby_pulse_forecast.py` (next-hour pulse against the same
  hour on previous days, with the gaps that prevent a forecast counted), `standby_illness_alert.py` (prompts before an
  illness against a personal resting-pulse rule and a chance floor, at a fixed number of false prompts per
  person-month; days with too little watch data are counted apart and never treated as normal) and
  `standby_glucose_hr.py` (HUPA-UCM's 30-minute glucose with and without heart rate and steps, fed and scored on raw
  readings only). Each runs KronLSTM (kron-fm's block, trained from scratch), a GRU, gradient boosting and the
  baselines; `standby_common.py` holds the splits, the bootstrap and a training loop that resumes after a requeue.

- The standby-pilot inputs can be built: `scripts/standby_build.py` turns the two Stanford COVID-19 wearable
  releases (about 2,200 people, Fitbit and Apple Watch, 131 dated illnesses from the papers' own tables) into minute
  heart rate and steps per person, read straight from the release zips, and HUPA-UCM into a 5-minute grid of raw
  sensor glucose and raw Fitbit heart rate and steps. HUPA-UCM's own Preprocessed files interpolate glucose and heart
  rate, so their values are never used as readings. Empty files, files holding an error message instead of data,
  12-hour Apple clocks and out-of-range pulses are counted in the build's manifest, never silently dropped. The
  datasets, their licences and their access are listed once, in `scripts/standby_datasets.toml`.
- `fetch_with_browser.py` accepts a cookie banner before clicking Download: on Mendeley Data the banner took the click,
  so the fetch timed out. HUPA-UCM now comes down through it with the same md5 as the first copy.

- The face-video quality gate can carry the better pulse readout (`rppg_quality.py --readout`, built into the graph by
  `rppg_gate_onnx.py`), be scored on people it was not fitted on (`--test`), and be stressed with pulses played slower,
  since MCD-rPPG has no slow resting hearts.

- A better readout of the same pulse signal cuts our face-video heart rate's mean miss from 9.4 to 7.4 bpm on people it
  was not tuned on, below ME-flow's 8.6; summed with ME-flow it is 5.8 (run log, 2026-12-30). In the published
  selfie model, with the app's own face finder, the readout takes it from 9.5 to 8.5.

- Two face-video pulse models can be compared and combined: `scripts/rppg_ensemble.py` says how alike their errors are,
  tunes each one's readout (which peak of the spectrum is the pulse) on one group of people, and scores the readouts
  and five ensembles on another. `scripts/mcd_ecg_reference.py` marks which of MCD-rPPG's fingertip rates its ECG
  confirms, since some of the fingertip readings used as truth are false.

- The face-video pulse scorer keeps each model's pulse signal (`score_rppg_zoo_mcd.py score --save-pulse`), runs our
  ME-rPPG on the same face boxes as the open-rppg models (`--model ME-rPPG`), and can take the 400 MCD-rPPG people the
  200-person test leaves out (`boxes --rest`), so a readout or an ensemble is tuned on people it is not tested on.
  The boxes can come from the app's own face finder, UltraFace (`boxes --detector`).

- `food_summary_table.py` carries Qwen3-VL 32B (4 bits, three cards) on all three 60-dish tests and the 8B on
  Nutrition5k. On NutritionVerse-Real and FPB, which it never saw, the 32B beats the guess and cannot be told from the
  hosted models (run log, 2026-12-30). That settles the roadmap's larger-models item, which now holds
  only what is left: a small model that reads as well.

- Scoring the food photos no longer ends when a model leaves a field out. `food_photo_eval.py` scored mass and
  calories over every answer, so one model that gives carbohydrates alone (the fine-tuned small ones do) ended the
  whole run with a type error, and no estimator got a line. Mass and calories are now scored over the answers that
  carry them, with the count beside each, and a model that never gives them reads nothing rather than a number that
  looks measured; the mean-of-all-models row skips an absent field instead of averaging it as nought. Three tests
  cover it.

- Every food photo set with nutrition truths can now be scored by an exported model and a hosted model on the
  same photos. `scripts/food_photo_lists.py` writes CGMacros, OmniFood8K's 60 test dishes, SimpleFood45,
  Mensa-870, NutriConv and the recipe photos the recipe fine-tune held back as one list each, and the scorers read
  them as `--dataset photo-list`. `rm13_vlm_unseen.py` can draw a seeded sample of a large set (`--per-group`,
  `--sample`) and can score an earlier model's cached answers without asking again (`--cached-only`).
  `food_summary_table.py` writes each row's answers for a paired comparison (`--predictions`). Muse Glimmer 1.5 and
  Mistral 5 Nano were scored with all of this (run log, 2026-12-30).

- The open-rppg camera-pulse zoo can be scored on a phone's face video: `scripts/score_rppg_zoo_mcd.py` runs each
  of its 15 weight files on MCD-rPPG with our ME-rPPG's face crop and windows. Of the 15, only ME-flow.rlap
  beats our ME-rPPG, by under a beat a minute; the scorer survives a requeue restart and sizes its workers by memory.
- Pulse foundation models can be scored on a watch's atrial fibrillation: `scripts/ppg_encoder_af.py` embeds
  PulseWatch's segments with a frozen encoder (PaPaGei-S, AnyPPG; authors' code pinned) and fits a probe on
  RM11's folds. AnyPPG reaches AUROC 0.992; PaPaGei-S falls below beat irregularity alone.
- MenuStat, a US restaurant menu table no food model of ours trained on, now scores models that read a dish's
  name: `scripts/food_menustat.py`, with controls that leave the item's own chain out. Two text models beat the
  category median on the typical item, but not on the mean, because servings in the name are unclear.
- The survey run can now use the machine's own GitHub login, through `GITHUB_TOKEN` or `GH_TOKEN` in the
  environment, which raises its hourly allowance from sixty calls to five thousand. The survey asks GitHub
  about some ninety repositories, so one unauthenticated pass could never finish them. The token is sent to
  GitHub's API and to nothing else, and is never written to the survey, the report or the screen; a test
  breaks if it ever goes anywhere but GitHub. Run it as
  `GITHUB_TOKEN=$(gh auth token) uv run scripts/validate_model_survey.py`.

- A survey run that cannot reach a forge no longer erases what the last run knew. GitHub answers sixty callers
  an hour without a token, and three runs in one afternoon met that limit: thirty-seven rows came back with
  their weights unknown, which written back would read next month as weights that vanished. Those facts are
  now carried forward, each marked with the day it was read, and the run says aloud how many links it could
  not ask.

- The survey's link checker was calling pages empty that are not. It knew Hugging Face and GitHub and nothing
  else, so a Zenodo record read as having no weights, a pickled scikit-learn pipeline did not count as a model,
  and checkpoints shipped as one archive were invisible. All three now count, each with tests, and a wrongly
  empty page can no longer pass as a model nobody released. `--name TEXT` re-checks only the rows whose name
  holds that text. Six rows are corrected from what was read at the source on 28 December: the PaPaGei
  checkpoints and the AnyPPG checkpoint exist, open-rppg ships fifteen weight files in its PyPI wheel, the Hub
  stress pipeline does hold a model, FitRec's page forbids redistribution and commercial use, and LifeSnaps is
  held back by restricted access rather than by any licence. The PaPaGei checkpoints and the MenuStat nutrition
  table are on the cluster with manifests; measuring them is the runner's.

- Fifteen rows of the model survey were refusing to suggest a model because its page names no licence. Anton
  decided the opposite twice, on 11 and 27 December: a source that states no licence is used as open source.
  Each of those rows now gives its real reason instead. Most of them have no weights for anyone to download,
  which was always the true obstacle; one PPG model and two datasets are now suggestable; one model is still
  not suggested, because nothing is measured on its card, and the row says the licence is no obstacle.
  `validate_model_survey.py --licence-rule` checks the rule in the file without touching the network, and
  every ordinary run checks it too, so the old habit cannot come back unnoticed. An unread licence is left
  alone: unread is not absent.

- An issue filed on this repository's GitHub page now reaches the builder seat, which had no watcher for them:
  the seat table gives it the kit's issues watcher. Workshop issues are filed there by students, so one left
  unanswered was invisible to every seat. Checked by running the watcher once: it read the page and found no
  open issue.

- `scripts/food_photo_vlm.py --cards N` spreads a model too big for one card over several, giving each card
  what it has free at load time less a gigabyte of headroom. A load whose weights do not all fit is refused,
  naming the layers that landed in host memory or on disk, because such a run works and crawls and reads as a
  slow model rather than a wrong setup. A card another job is using is refused by name. One card behaves
  exactly as before. Whether this repository's jobs may hold several 2080 Ti cards at once is Anton's call and
  is asked; the arithmetic and the refusals are tested, the multi-card load itself is not yet proven on the
  cluster.

- `scripts/published_models_figure.py` draws every published model against the cheap answer a person could
  give for free, reading the numbers from `scripts/published_models.toml` so a report and the figure cannot
  disagree. Made for the advisory board report.

- `scripts/page_shot.py` takes a picture of one of our pages in a headless browser, so a report or a post can
  carry a figure of what a reader would see (Anton, 2026-12-26: screenshots and figures in the reports).

- Oxford's `asleep`, the sleep model fitted here on DREAMT, is now a row in the model survey, with what it does
  as published and fitted, and its Academic Use Licence read again from PyPI on 26 December.
- Checking the model survey's links now says what moved. `scripts/validate_model_survey.py` compares each row's
  previous check with the new one before overwriting it and writes the differences in plain words, as a markdown
  report with `--changes FILE`. A link the run could not reach, or a value GitHub's hourly limit left untold, says
  so instead of reading as a model that lost its weights. All 129 rows were checked again on 26 December: ten
  moved, none of them in a way that changes what we may use (run log, "The model survey's links checked again").
- The two published glucose forecasters are scored on the held-out confirmation cases (142,810 origins, 166
  people; run log, "The two published glucose forecasters on the held-out confirmation cases"). Both beat the last
  value by 4 to 15 MARD points; they cannot be told apart up to an hour, and R.81 is a tenth of a point better at
  90 and 120 min.
- The held-out glucose benchmark now has its questions written down. `scripts/build_forecast_cases.py`
  cuts forecast cases from a benchmark set: one row per origin, with the glucose reading 30, 60, 90, 120,
  240, 360 and 600 minutes later as that case's answer. Until now the scorer picked its own origins from
  the set each time it ran, so two models scored months apart were not necessarily asked the same
  questions. A case file fixes them once. `benchmark_heldout.py --targets cases.parquet` reads it, and the
  tool's defaults are the scorer's own, so a file cut with nothing passed asks exactly what the scorer
  would have asked. Twenty tests.

- The forecast history rule now lives in one place, `scripts/forecast_history.py`: the five-minute grid, the
  masked-history preparation of `docs/model-contract.md`, and the choice of origins. The scorer imports them
  instead of holding its own copy, so the cutter and the scorer cannot drift apart. No behaviour changed.

- Cases cut for both roles of the held-out set (jobs 7037780 and 7037784, about 90 seconds each): 142,810
  cases from 166 people on the confirmation role, 174,697 from 200 people on the tuning role. Two people in
  the confirmation role give no case at all. One of them, CTR3:13, has 33,385 rows in the set and not a
  single glucose reading in any of them; the other has five days of record, too little for the 24 hours of
  warm-up an origin needs. Neither could have been scored before either, which is why nothing noticed.

- A tool that asks whether two ONNX files still answer the same, `scripts/onnx_compare.py`. Five models have
  now moved onto the shared exporter and each one raised the same question: the file we published last time
  and the file the new code writes, on the same input, how far apart? It runs both through onnxruntime and
  reports the worst absolute and relative gap per output, the share of values that match bit for bit, each
  file's opset and size, and whether the two hold the same stored weights. That last part is what separates a
  model that trained differently from a graph that was merely written differently, and it is usually the first
  line to read. Real inputs from a `.npz` where there are any; the same pseudo-random numbers in both files
  otherwise. Fourteen tests.

- Two traps in the shared exporter are now written down in it, both found the hard way. An example of zeros
  makes its central check nearly worthless, because a model answers much the same everywhere on silence and a
  graph that is wrong on real input still agrees with the module. And every name in `input_names` must be the
  name of the module's own `forward` parameter, since those names are handed to torch.export as
  `dynamic_shapes`, which matches on parameters rather than on what the ONNX file will be called.

- The last five ONNX exports move to the checked exporter: the watch activity model, the phone gait step
  model, the watch exercise model, the face-age fine-tune and the KronViT distillation. Nothing in the
  repository now calls the deprecated `torch.onnx.export(..., dynamo=False)`. Each exports from an example of
  two, since the exporter reads a size-one axis as a constant.

- The watch activity model came out exactly as published: `scores.csv` and `confusion.csv` byte for byte, and
  the same gap between its ONNX file and PyTorch to the last digit, 4.77e-07.

- The phone gait step model's new file is closer to the trained network than the published one, not further.
  It is written from a real recorded walk now rather than a block of zeros, and over 3,506 frames it agrees
  with the network to 1.7e-06. The published December file, holding the same weights, sits 8.2e-04 away from
  that network on a heel-strike score that runs 0 to 1. The comparison tool says why: the old exporter stored
  10 tensors and the new one stores 19, so batch normalisation was being folded into the convolutions, and the
  folding is where the difference came from. Two runs of the unchanged code came out bit-identical, so none of
  this is run-to-run spread, and runs on three different compute nodes agreed exactly.

- The watch exercise model's classification moved a little, and the cause is PyTorch, not the export. The
  script was the only one pinning an exact PyTorch, 2.5.1, whose torch.export exporter cannot translate batch
  normalisation at all: it stops with `'tuple' object has no attribute 'dtype'`. With the pin raised to 2.6 or
  newer, accuracy on the five unseen people reads 95.66 % against the published 94.85 %, and macro F1 0.883
  against 0.871. The repetition counter, which is plain numpy and never touches PyTorch, is identical to four
  decimals, as are the window counts: that is what says the data and the splits are unchanged and the
  difference sits in the network.

- The face-age fine-tune and the KronViT distillation export cleanly, each checked at two and three faces,
  each one self-contained file. Their graphs agree with their networks to 2.3e-05 years and to nothing at all
  respectively. Both were run short, one epoch, purely to exercise the export: their accuracy is not the
  published models' and nothing here claims otherwise.

- The KronViT latency benchmark goes through the shared exporter. Its files still match the step-by-step
  PyTorch recurrence, at about a ten-millionth, and the graphs came out considerably smaller at opset 18: 1,208
  nodes against 1,701 for the plain student, 772 against 1,894 for the chunked one. Speed is unchanged. Its
  export timing column is renamed `export_and_check_s`, since it now covers checking the file as well, and its
  `--opset` follows the exporter's own default instead of asking for 17.
- How fast the benchmark's models run can only be read against the ConvNeXt reference in the same run, and
  even then loosely. One run showed the chunked student at 0.44 of the reference against 0.34 before, which
  looked like a real loss; two repeats gave 0.35 and 0.34. The reference itself, a file that never changed,
  ranged from 69 to 92 ms across the four runs. One run of this benchmark cannot support a claim about a tenth.

- The shared ONNX exporter checks a second size on every axis asked to vary, not only on the batch. A model
  whose varying axis is the length of a signal was checked at the one length its example had, so a file that
  refused every other length would still have passed: the fingertip heart-rate graph, whose whole point is any
  length from 10 to 60 seconds, was exported that way. Axes sharing a label are varied together, as the graph
  ties them, and `check_batch=0` still checks the example alone. The report now carries `checked_shapes`, the
  actual shapes run, rather than only their first number.

- The fingertip heart-rate export goes through the shared exporter. On BUT PPG's 1,926 recordings from 30
  people every published score is unchanged, to every digit the file carries. The script exported against
  silence, which the new exporter refuses: the quality head divides by the spread of the signal, so a flat
  input makes the module and its file disagree over a nothing. It now exports against a simulated pulse, and
  that generator moved out of the test file into the script, where it is the documented example; the test
  calls it instead of keeping a second copy. Re-run once the exporter began varying the length too (job
  7035533): the file answers the same at 600 samples and at 601, the two differing by under two millionths.

- The DINOv2 food export goes through the shared exporter, and the model it writes is the same model. On
  Nutrition5k's 60 held-out dishes all five mean errors agree with the earlier run to five decimal places, the
  largest shift being three hundredths of a kilocalorie; the fitted heads are identical. The file grew 1.3 MB.
  This is the second move of the nine, on a graph quite unlike the first: an encoder with ridge heads folded in
  rather than an attention model with a rewritten fold.

- The MiVOLO face-age export goes through the shared exporter, and the model it writes is the same model. Over
  the 1,978 APPA-REAL test faces every published score comes out unchanged, and the largest difference in any
  one face is fifteen millionths of a year; half the faces are identical to the last bit. The file grew by
  2.3 MB. The published file on the Hub is left alone: it is the one glucowatch's lead has just run in the
  phone app, and replacing it would throw that check away for no measurable gain.

- The two ONNX exports inside the finger heart-rate tests go through the shared exporter, at opset 18 with the
  sample axis free to vary. They are the two of the eleven deprecated calls that write no published file, so
  the tests passing is the whole check; all fifteen do. Their example is now a real pulse rather than silence,
  since the quality head divides by the spread of the signal and two graphs disagree over a flat input.

- The shared ONNX exporter now checks that an axis asked to vary really varies in the file it wrote. The
  exporter could pin such an axis to a number, and the file then worked at the example's size and refused every
  other one; the first sign was onnxruntime reporting a dimension mismatch, which names neither the axis nor
  the request. `onnx_export.export` reads the written graph's own input shapes and refuses the file with the
  input and axis named. Found while moving the MiVOLO face-age export onto it (job 7033893): that graph came
  out taking one picture only.

- RM10: fitting the sleep model for forty rounds instead of twenty buys nothing (job 7031521). Left to choose
  again, the watched people picked rounds 13 to 23, and the held-back people scored the same, every interval
  crossing zero. The rerun also measures what one fit leaves open: the same seed does not reproduce the same
  rounds, and two runs sit within about 0.03 kappa of each other, against the 0.08 the fitted model leads our
  feature model by. So the result survives training chance.

- RM10: fitting Oxford's SleepNet on DREAMT's own wrist recordings makes it the best sleep reader in this
  repository. Against our LightGBM on wrist features, the control, it is ahead on agreement on all three tasks
  (sleep/wake kappa +0.08, interval 0.05 to 0.11, ahead in 67 people of 100), while the share of epochs it gets
  right is only clearly better on sleep against wake. It also closed the unevenness that made the published
  model unusable: four people under kappa 0.1 against eleven, and a worst person of -0.01 against -0.86. Five
  folds over 100 people cost one 2080 Ti an hour and a quarter (job 7030833). What it does not settle, the
  rounds that may not have finished and the device that is not ours, is in `docs/RUN_LOG.md`.

- `scripts/rm10_sleepnet_finetune.py` (RM10): Oxford's SleepNet fitted on DREAMT's wrist recordings and scored
  in the controls' own schema, on Anton's word that the licence holds nothing up (D7). It trains on the windows
  the pipeline's own preprocessing produced, so the published weights and the fitted ones see the same pixels
  and the gap between them is the fitting alone. The published head already predicts five stages, which is
  DREAMT's own set, so one run answers all three tasks our controls answer. Nights are cut into hour-long
  chunks, since a thousand windows through a ResNet does not fit one card. Four guards checked by breaking the
  code, among them that a window takes its own epoch's stage whatever order the labels arrive in. How many
  rounds to fit for is not guessed: each fold keeps twelve of its training people out of the fitting and out
  of the test alike and keeps the round that read them best. A timing run on twenty people (job 7030750) put
  a round at about ten seconds, so the five folds cost a card an hour and a half, not a day.

- `rm10_asleep_score.py --keep-windows` keeps each person's 30 Hz windows instead of deleting them, for
  training on later. Without it a hundred people leave 12 GB that nothing reads again.

- RM10 answered for the open sleep model: Oxford's `asleep`, run as published on all 100 DREAMT people, lands
  between our two controls. It agrees with the sleep lab better than the Cole-Kripke movement rule (kappa 0.39
  against 0.32) and gets slightly fewer epochs right; our own small feature model gets 3 points more epochs
  right on sleep/wake, with agreement too close to call. The first stage, an activity model that picks which
  parts of a night to stage at all, calls a median 69 % of the night sleep but under 10 % for two people, and
  ten of the hundred end with a kappa below 0.1. Numbers, intervals and the two faults found in our own code
  are in `docs/RUN_LOG.md`.

- `scripts/sleep_paired_compare.py`: two sleep methods set against each other person by person, on the people
  both scored, with the interval drawn over people. A mean of two means cannot say which method is better when
  people differ more than methods do. Reads what `rm10_sleep_score.py` and `rm10_asleep_score.py` write, so a
  method scored in a run of its own compares with the controls without rescoring them. Four guards checked by
  breaking the code.

- `test_rm12_sleep_bounds.py`'s run on the real epochs now skips where LightGBM is absent, as its RM10 sibling
  already did. It had only ever been skipped for want of the data, so nobody had seen it fail for want of the
  package.

- D7: the licence of an outside model does not hold up its numbers. Anton, on the first results: "I don't give
  a shit on license just train on it and give metrics". Amends D6, which had made `asleep` a comparison only.

- `scripts/rm10_asleep_score.py` (RM10): Oxford's `asleep` pipeline run on DREAMT's wrist recordings and scored
  on the same epochs as our controls, in the schema `rm10_sleep_score.py` writes, so the two can be read
  together. The outside code runs in a virtual environment of its own, pinned to one version and built once,
  never in ours; Anton allowed it on 2026-12-10 (desk #159), which unblocks RM10 and is written up as D6. The
  run also records how much of each night the pipeline's first stage, an activity model, called sleep, since
  everything outside a picked block is wake whatever the stager says. Five guards checked by breaking the code:
  the E4's units, the epochs lined up by the clock and not by row number, only epochs both sides hold scored, an
  unknown label refused, the activity model's share read from its own file. An epoch the pipeline calls
  not worn is a refusal to answer, not an answer of wake: it is left out of the score and counted, and a
  night it refuses entirely is a failure rather than a score of zero (found by the first run: three of ten
  array tasks stopped on it).

- `docs/RUN_LOG.md`: the explanation offered for why rendered plates do not help, that they are heavier than real
  dishes, is tested and wrong. Keeping only the plates of 300 g or less made the model worse still (the runner's
  job 7026451). Why the renders fail is open.

- `hf_collection.py` takes a model out of the collection when its own card says `collection: false`, and says so;
  an item added by hand, whose card has no glucosuite block, is still left alone. Both guards were checked by
  breaking the code. Used at once on the owner's word: the two frozen-head food models and the watch activity
  model left the collection, which now holds nine, and each model stays on the Hub with its card. The exercise
  and step models' accuracy lines now say they have been tried on one dataset only.

- Hub cards: the two app-facing accuracy lines that claimed more than the model had shown now say what it has.
  The watch activity model's said it names the right activity three times in four, which is its own scripted
  recordings; it now says that, and that on an ordinary day the model finds only walking. The food fine-tune's
  named carbohydrate alone; it now says the model cannot weigh a plate. Both cards pass `hf_collection.py`.

- `docs/COLLECTION_REVIEW.md`: every published model measured against one bar, on the owner's word that we should
  cut the weak ones from the Hub collection. Six keep, two are marked as unproven beyond their own dataset, three
  are proposed for cutting, and one belongs to kron-fm. Nothing was removed: the list waits on the owner.

- `docs/RUN_LOG.md`: the three NutritionVerse-Synth runs on ACETADA and DFood-TJ too. Rendered plates added to real photos give a mixed result over four unseen sets (carbs 0.7 g better on one, 1.1 g worse on another), so they do not replace the model trained on real photos.
- `scripts/food_nvsynth_pack.py`: `--max-mass G` packs only the rendered plates of at most G grams, and the
  manifest counts the heavier plates left out.
- `docs/RUN_LOG.md`: the three NutritionVerse-Synth runs and what they say. A model fitted on the rendered plates
  alone is worse than guessing, reading a real plate as about twice its weight; added to the real training sets the
  plates improve ECUSTFD weight by 3 g and make ACETADA weight 15 g worse, while carbohydrate, protein and fat on
  DFood-TJ, the largest set scored, come out worse by a small but clear margin. Taken over the four sets, adding them does not
  help. Any model fitted on these plates waits on the owner's word before publication:
  NutritionVerse-Synth is CC BY-NC-SA 4.0.

- `score_food_onnx_unseen.py` runs onnxruntime on the cores the job was given, not on every core of the node.
- `scripts/finetune_food_encoder.py`: after a run fitted with `--only`, the model is scored on the datasets' test
  photos alone. It used to be scored on every set it had not trained on, which under `--only` meant the *training*
  splits of the datasets the run left out: about a hundred thousand photos, read one at a time on the processor.
  The rendered-only run finished fitting in 40 minutes and then sat in that loop for eight hours, holding a card
  it no longer needed, before it was stopped (job 7018139, 2026-12-24). A left-out training split is another run's
  training data, not a held-back set, and a number for it in `scores.json` would read as though it were one. The
  manifest now names both what the run trained on and the training splits it left out. The guard was checked by
  breaking the code it guards.

- `scripts/score_food_onnx_unseen.py`: `--dataset packed-first-view` scores a folder packed for training, such as
  the rendered NutritionVerse-Synth plates, on the first photo of each plate.
- `scripts/food_nvsynth_pack.py`: the rendered photos are now found by what is on disk, not by the paths the
  dataset's split files name. A split file names a photo `foodverse/scene3570/1_rgb.png` and no such path exists
  in the archives, which hold `scene_3570/1835_viewport_1.png`: the folder is the scene, and the number the file
  name starts with is the render job's own counter, a different number from the folder's in most scenes
  (glucowatch/gluco-astra found this by inspecting the unpacked archives, 654707684). Since a label is pinned to a
  photo by its folder alone, `--check N` now tests that pinning before anything is packed: every object's box in
  the dataset's own mask for that scene and viewpoint must be where the split file's annotations say it is. Over
  twelve photos every box matched, while a different scene's mask matched only the plate, which sits in the same
  place in every scene. Viewpoints are also ordered by number now, not as text, so `--views 4` takes views 1 to 4
  rather than 1, 10, 11, 12. Each new guard was checked by breaking the code it guards.

- `scripts/finetune_food_encoder.py`: two faults that would have distorted the rendered-photo comparison before
  it ran, both found by glucowatch/gluco-astra reading the script (654685510). A folder of extra photos may now
  carry a `group` column naming the dish each photo shows, so twelve rendered views of one plate stay on one side
  of the split instead of becoming twelve dishes; with no such column every photo is its own group, as before.
  And each training dataset is now split on its own (`held_back`), so adding a dataset to a run cannot move which
  dishes of the others are held back: a run with rendered photos added and the real-only run it is compared with
  fit on the same real dishes. Both guards were checked by breaking the code they guard.
- `scripts/food_nvsynth_pack.py`: NutritionVerse-Synth's rendered scenes packed as training photos in MM-Food's
  shape, so the fine-tune reads them with `--extra nvsynth=DIR` and nothing else changes. A scene's weight is the
  sum of its objects' grams, which the scanned foods' own names carry (`id_104_chocolate_granola_bar_35g` is 35 g),
  and its nutrients are those grams' worth, per gram, from NutritionVerse-Real's dish table — which is exactly
  consistent, a food's kcal a gram being the same in every row, and the tool refuses the table if that stops
  being true. It also refuses a scan whose name carries no weight and a plate with no food on it, rather than
  writing a row that is quietly short. The `group` column is the scene, so a plate's four views cannot straddle
  the split. CC BY-NC-SA 4.0: non-commercial and share-alike.
- `scripts/finetune_food_encoder.py`: `--only SET` trains on the named training sets alone, which is how a model
  is fitted on rendered photos alone and then judged on real ones. A name no training set carries stops the run.
- `scripts/food_datasets.py`: a `kaggle` route. Each slug in `ref` (one, or a list for a set split in parts) comes
  through the kaggle CLI with the machine's token, is checked to be a zip and is unpacked. With no token it is still
  refused, with the page to open. NutritionVerse-Synth is in the list, CC BY-NC-SA 4.0.
- `scripts/food_paired_compare.py`: `--group REGEX` resamples whole portions for the interval, for sets with
  several photos of one portion (ECUSTFD), and the output gains a `groups` column with their count.
- `scripts/onnx_export.py`: one checked way to write an ONNX file, used by every export here from now on.
  It runs the torch.export exporter (the TorchScript one is deprecated and warns since PyTorch 2.9), then reads
  the written file back: it runs it through onnxruntime and compares it with the model itself, on the example
  and on a second batch size where a batch axis is dynamic, and it refuses the file when the answers differ by
  more than `atol + rtol * |answer|`, when the opset is not the one asked for, or when the weights ended up in a
  file beside the graph.
  Three things the new exporter does quietly, all found by exporting the fine-tuned DINOv2-small food model for
  real rather than by reading the code (jobs 7014265, 7014366, 7014484): asking for opset 17 gives an opset 18
  file; the weights go into a `.onnx.data` file beside the graph by default, which for this model left 88 of its
  90 MB outside the file the app and the browser page load; and the answers drift by 2.75e-4 in absolute terms,
  a millionth of a kilocalorie count, so a flat absolute tolerance refuses a good file.
  `scripts/finetune_food_encoder.py` exports through it now and records the check in its manifest
  (`onnx_export`). Checked by re-exporting that model from its saved weights: one file of 90.0 MB, and the four
  test sets score as the opset-17 file of 2026-12-11 did, the largest change in any of its sixteen numbers being
  5e-5 of a gram or kilocalorie. The other nine export sites still call `torch.onnx.export(..., dynamo=False)`;
  they are RM18, and each moves only with its own model exported and scored again, as this one was.
- `CLAUDE.md`: a published model is one `.onnx` file. Glucowatch's lead confirmed, 2026-12-24, that the app's
  Hugging Face import leaves `.onnx_data` and `.onnx.data` files out, so a split model arrives as a graph with
  no weights and the session will not open; and that the app pins onnxruntime-android 1.28.0, which runs opsets
  well past 18.
- `scripts/food_n5k_side_frames.py`: a stream the bucket holds with no bytes (HTTP 416) is recorded as `empty`,
  not as an error to retry; one of 11,264 Nutrition5k side streams is such.
- `scripts/food_two_view.py`: heads that read a dish's overhead and side photos together, against the overhead
  photo alone (the control), a side photo alone, and two side photos (the control for having two pictures at
  all). Trained on Nutrition5k, scored on its test dishes and on ECUSTFD's top and side pairs, with intervals
  over dishes or portions rather than photos.
- `scripts/food_n5k_side_frames.py`: one still frame from each side camera of a Nutrition5k dish, from the first
  few hundred kilobytes of its video (an HTTP range request) rather than the 192 GB of streams, each pair's
  outcome kept in a manifest (`ok`, `missing`, `undecodable`, `error`) and a run again retrying only what failed.
  It feeds a model that reads the overhead and a side photo together (Anton's question, 2026-12-24).
- `scripts/score_food_onnx_unseen.py`: `--dataset ecustfd-top` and `ecustfd-side` read ECUSTFD, the set that
  photographs each weighed portion from the top and from the side as a pair. Both views carry the same id, so
  `food_paired_compare.py` compares them meal by meal; a pair missing one view is dropped from both, counted. The
  Excel sheets of DFood-TJ and ECUSTFD are now read with calamine, since pandas' xlrd engine is deprecated.
- `scripts/photo_read.py`: a photo is read upright, as its EXIF tag asks and as every viewer shows it. Pillow's
  `Image.open` does not turn it, so `score_food_onnx_unseen.py` and `food_encoder_embed.py` had been feeding
  models sideways plates: 94 of the 238 Danish home-meal photos of the reference-object run carry a turn. Both
  now read through it, the HEIC conversion in `food_reference_pairs.py` writes the turned picture, and
  `web_run_model_check.py` turns the photo in Python as the browser does. That mismatch, not resampling, was
  the whole 13 % to 28 % browser-against-Python gap on a phone photo; with it fixed the sweep refuses nothing
  and the worst difference over six models is 2.9 %.

- `anymodel.json` gains an optional `error` beside each output value: how far out that answer usually was
  (`mae`), its 95 % interval, what guessing the test set's average would miss by (`guess`), and in plain words
  the data it was measured on (`on`). `web/run-model.html` shows it under the answer, so a reader sees that the
  plate it is told weighs 113 g comes from a model that is usually 33 g out on carbohydrates. A value nothing
  measured carries no error and says so; no number is ever borrowed from another value or another model.
  Asked for by the owner after the first screenshot of the page (654443158).
- `scripts/anymodel_error.py`: the one shape of that error, with the checks that refuse what a reader could not
  trust (an interval that does not hold its own error, a test set not named, two values of one name).
  `food_finetuned_package.py`, `faceage_package_dinov3.py` and `faceage_export_mivolo.py` write it from the
  scores files they already read; for the food model carbohydrates carry the CGMacros phone-photo number, where
  the model is worse than guessing, not the kinder dataset one.
- `scripts/anymodel_error_fill.py` with `anymodel_error_fill.toml`: writes that error into a model packaged
  before the field existed, read from the scores files in its own folder, so nothing has to be run again. Which
  key of which scores file feeds which answer is in the toml, never in the code; two runs that both write a
  `scores.json` are told apart by a key one of them has. Filled and uploaded for the five published models the
  browser page can run: food-photo-nutrition-finetuned, food-photo-nutrition-dinov2-small,
  food-photo-nutrition-dinov2, face-age-dinov3, face-age-mivolo.

- `web/run-model.html`: one page that runs any GlucoseDAO model reading a single picture, in the browser, with
  no server; `?model=GlucoseDao/<name>` is the link to share. Nothing about a model is written in the page: the
  list comes from the Hub and everything else from each model's own `anymodel.json`, and a model needing a
  stream, a watch window or a sensor trace is listed as not readable from one picture rather than hidden. Six
  models run today: three food nutrition, two face age, one face expression. On the owner's request, 654421375.
  The page resizes the way Pillow does, a separable filter whose support grows with the scale, because the
  browser's own downscaling moved one model's plate weight by 14 g against the Python path it was scored on.
- `scripts/web_run_model_check.py`: drives that page in a headless Chromium as a person drives it, then runs the
  same ONNX under Python on the same photo and compares value by value; a difference is refused only when it is
  both a larger share than `--tol` and larger than `--floor` in the value's own unit. `--shots` saves a
  screenshot per model. All six models pass, the four best within half a percent.

- Run log: gluco-astra's per-person test recorded, the one the paper needs. Holding out the person rather than
  the kitchen, the corrected photo beats a person's own first five weighed meals by 39 g on the whole serving,
  and does not settle on items with calories. It ran on a frozen DINOv2-small head, not the published model.

- `score_food_onnx_unseen.py --dataset danish-carbs | danish-carbs-ref`: the Danish set from `food_reference_pairs.py`'s `pairs.csv`, plain photo or the one with the reference object; carbs for every dish, mass only for the weighed ones (a NaN truth now leaves that photo out of that target, counted as `no_truth`, in both scorers). `rm13_vlm_unseen.py` takes the same names. One test.
- `rm13_vlm_unseen.py --dataset {dfood-tj,acetada} --root DIR`: an OpenRouter vision model on any dataset `score_food_onnx_unseen.py` loads, with its loader, so the meals and truths are the ones our exported models are scored on; it scores mass where the set gives it and writes `predictions.csv` in the shape `food_paired_compare.py` reads (`--dfood DIR` still works). One test on real ACETADA rows with cached answers.
- ACETADA loader: two pairs of meals point at one before photo with different plates (480 g against 670 g, and
  853 g against 594 g). One photo cannot be both and nothing says which row is right, so all four are dropped and
  counted. The set goes from 768 scored meals to 764.

- `score_food_onnx_unseen.py --export-list SET_NAME` writes a dataset it knows as `photos.csv` and `truths.csv`,
  the two files `food_encoder_embed.py --photos` and `food_encoder_heads.py --extra` read, so a never-seen test
  can go through the frozen-head path as well as the ONNX one, with no step in between. `--model` is then
  not needed.

- Run log: the reference-object test on the Danish set. A card beside the plate changes nothing a frozen head
  can use; where it seems to help, the model was far outside what it knows and the card only shrinks a
  catastrophe. Two by-products: the carbs head is worse than guessing on real Danish mixed meals, and adding
  OmniFood8K's Chinese dishes to the training pool made Danish carbs worse.

- `food_paired_compare.py --only TEXT` compares just the meals whose id holds TEXT, for a set whose parts differ
  enough to be read apart (the Danish set's composite meals against its single fruits and vegetables).

- `food_encoder_embed.py --photos FILE` embeds the photos a CSV names (`set`, `id`, `path`), and `--skip-builtin`
  embeds only those, so a set can be added to a build already done instead of embedding thousands of photos
  again. A set name ending `_train` is refused in such a list: it would join the training pool unseen.
- `food_encoder_heads.py` takes `--emb` more than once, reading a later build of the same model beside the first
  (the manifests must agree, and no photo may be in both), and `--extra TRUTHS.csv` scores sets the built-in
  tables do not cover. It also writes each pool and test again as `views/<pool>/<test>/predictions.csv`, the
  shape `food_paired_compare.py` reads, so two tests of one run can be compared meal by meal. Its label tables
  are now read only when a photo needs them.

- `food_ingredient_model.py` (embed, train, score): which ingredients are in a food photo, with the usually hidden ones (fat, sauce, sweetener) marked; one vocabulary, Nutrition5k's names plus 12 more, with FoodSeg103, Food Recognition 2022 and ACETADA labels mapped onto it in the data file `food_ingredient_vocab.toml`. Trains on FoodSeg103, Food Recognition 2022 and Nutrition5k; ACETADA is the never-seen test. `scikit-learn` joins the dev group.
- `food_reference_pairs.py` with `food_reference_pairs.toml`: the pair manifest for a set photographed twice, the
  same dish plain and again with a reference object in frame. It reads where the photos, the spreadsheet and its
  columns lie from the layout file, pairs the hand-typed photo names (`No. 12 - with ref`, `No. 35 with ref..jpg`,
  one number typed as `No. 1 2-`), joins the hand-counted truths, and writes a JPEG for each HEIC photo. The Danish
  carbs set gives 119 pairs, all with carbohydrate and 60 of them also weighed to the gram. Prepares the test of
  what a reference object buys; `food_paired_compare.py` scores the two views against each other.
- `food_paired_compare.py`: food models compared meal by meal on one test set, each against a reference model and against guessing the set's own mean, with a paired bootstrap interval over meals; reads the older DFood-TJ headers too.
- `finetune_food_encoder.py` takes DINOv3 (`--model facebook/dinov3-vits16-pretrain-lvd1689m`): the patch mean leaves out DINOv3's register tokens; DINOv2 runs are unchanged. On the owner's question why the food model is still DINOv2.
- `food_datasets.py`: a `gdrive` route (a shared Google Drive folder) and an optional `sha256` per file in the list, checked after any fetch, so a copy the owner fetched by hand is verified against the source's hash. The Danish carbs set now comes from the owner's Drive folder.
- `food_calibration_curve.py` gains the baseline that decides whether the camera earns its place: predict the
  mean of the plates the person weighed and read no photo at all (glucowatch/gluco-astra). The old comparison
  used the whole left-out set's mean, which includes plates still to come and nobody could compute in advance.
  Its docstring now says what the person must supply for each target: a scale gives mass, and nothing weighs
  carbohydrate, so a carbs run is an upper bound rather than something a user could do.
- `score_food_onnx_unseen.py --dataset {dfood-tj,acetada} --data DIR` (`--dfood DIR` still works): ACETADA's 806 phone photos taken before eating, with each served item's nutrients scaled from the grams eaten (meals with an item nothing was eaten of are dropped, counted). `predictions.csv` now names its columns `id`, the truths by target name and `pred_*`.
- `food_datasets.py fetch` unpacks a fetched zip once, refusing members that would land outside; nine open food sets fetched (ACETADA, the Italian canteen set, FoodSeg103, Food Recognition 2022, SimpleFood45, NutriConv, ECUSTFD, HPI food waste), `docs/food/FOOD_DATASETS.md` written from the list. The Danish carbs set stays manual: Cloudflare refuses scripts and the headless browser.
- `scripts/food_calibration_curve.py`: how many weighed plates from a kitchen the model never saw it takes to
  fix its gram scale. One dataset is left out, N of its plates are revealed with their true weights, and four
  corrections fitted on those N alone are scored on the rest: none, one factor, a factor with an offset, and a
  fresh head. On the owner's question whether a model should correct mass estimation; a correction reading only
  the same photo cannot help, but a scale fitted on a few weighed plates can.
- `scripts/food_corrected_ingredients.py`: on Nutrition5k, the carbs error of four ways to read a dish, so the
  gain from letting a person fix the model's ingredient list can be measured before the app builds a screen for
  it. The ways are the carbs head we ship, the model's own ingredient list priced by the per-gram table, that
  list with the ingredients corrected and the grams still guessed, and a correction of only the ingredients a
  photo cannot show. An ingredient too rare to have a gram head is priced at its training mean and counted. On
  the owner's question about detecting ingredients and letting people fix them.
- `scripts/food_datasets.py` with `scripts/food_datasets.toml`: one list of every food dataset we found (32: labels, licence, route, blocker); `check` validates it, `fetch` downloads an open one (Hub, direct URL, Zenodo) and checks every file's size or md5, `status` says what is on disk, `doc` writes `docs/food/FOOD_DATASETS.md`. On the owner's asks for a dataset document and production code. `requests` joins the test group.
- `docs/food/PHOTO_CALORIE_APPS.md`: what photo calorie apps and their vendors do about portions and hidden fat, with independent accuracy tests; on the owner's question. CLAUDE.md §8: code is written to be kept, never one-off scripts (the owner).
- `scripts/food_hidden_ingredients.py` marks Nutrition5k ingredients a photo usually cannot show (cooking fat, sauces, sugar) and writes per-dish labels for an ingredient model; on Nutrition5k they carry 7.5 % of energy, 16 % of fat and under 1 % of carbs (run log). On the owner's question about flagging hidden ingredients.
- `web/face-age.html` runs the models on the processor only: on the owner's laptop the graphics card path (WebGPU) left one model unanswered and the page showed no age. Each model's answer has a time limit, so one stuck model no longer holds up the other; the "ready" label is gone (a dash until a number comes) and the status line sits under the big number.
- `web/face-age.html` runs every face-age model on each frame and shows each one's number, their average and the average over time beside the video (sized so nothing needs scrolling while looking into the camera), with a plain explanation of aging clocks; on the owner's feedback. The check also refuses a shown average that is not the models' average.
- `web/face-age.html`: face age from the laptop camera or a photo, in the browser (onnxruntime-web, MediaPipe face finder), with the GlucoseDao face-age models read from the Hub; live as the Space https://huggingface.co/spaces/GlucoseDao/face-age-web, on the owner's request. `scripts/web_face_age_check.py` drives it in a headless Chromium against the Python path.
- The app-facing lines of the twelve collection cards (summary, backbone, accuracy) rewritten in plain words for ordinary users, on the owner's word; kron-ppg-age's summary says fingertip, not watch. `hf_collection.py` says what those fields are for.
- `glucosuite.backbone` and `glucosuite.accuracy` are required on every collection card; all twelve carry them, each from its own card's results.
- Cards may carry `glucosuite.backbone` and `glucosuite.accuracy` (one plain line each) for GlucoWatch's model list; `hf_collection.py` checks them; the two face-age cards have them, from their scores.json.
- `hf_collection.py` reads each model's facts from its own card: a `glucosuite:` block in the YAML (position, category, input, output, note, in_app) with `summary` and the first heading; it lists the GlucoseDao cards and refuses one missing a field or holding a value outside its list. The per-model tables (MODELS, OUTPUT, TITLES, SUMMARY, IN_APP, FORECASTERS) are gone; the twelve collection cards carry the block on the Hub.
- `hf_origin.py` no longer keeps a table of origins: it reads each GlucoseDao card's own `**Origin:**` line and derives the `origin-*` tag and, for a fine-tune, the Hub's `base_model` (the model after "from") with `base_model_relation: finetune`; a card without the line is listed and the run exits 1. It found two: face-age-dinov3 (its line lost in the 2026-12-15 re-upload) and kron-ppg-wrist-age (published without one); both now have it. Seven fine-tunes got `base_model` (CITRAS, Timestral R.81, food-photo-nutrition-finetuned, face-age-dinov3).
- `hf_collection.py`: kron-ppg-age's card says it waits for a stateful PPG input in the app and reads finger PPG (kron-fm/ppg-trainer, 2026-12-15).
- The face models' manifests say `"camera": "front"` (glucowatch's image input, default `rear`): `faceage_package_dinov3.py`, `faceage_export_mivolo.py`, and on the Hub for face-age-dinov3, face-age-mivolo and face-expression-emotiefflib (its manifest has no script here).
- `scripts/onnx_fp16.py`: an ONNX model's large weights stored in float16 (arithmetic float32, or `--mode all`), checked against the original; two tests. The DINOv2 food model is 166 MiB on the Hub, under the app's 200 MiB cap; `hf_collection.py` says so.
- faceage_probe: a V-JEPA 2 model id probes the video encoder, each photo as a still clip of two frames, its patch tokens averaged.
- faceage_finetune: `--model vil2-tiny` (or another Vision-LSTM torch.hub name) fine-tunes NX-AI's ImageNet Vision-LSTM, pinned at a commit, with an age head; its head norms get constant head counts before the ONNX export, which the tracer otherwise refuses (checked: the same outputs, ONNX within 4.2e-5 years).
- `kronvit_latency.py`/`kronvit_distill.py --scan axial-rev`: the axial directions in reverse order (bottom to top first, left to right last), to test whether the last layer's direction or its position matters; one test.
- `scripts/kronvit_distill.py`: trains the KronLSTM face-age student (7 x 7 axial grid by default) from the DINOv3 ViT-L teacher's ages and features in bf16, scores held and APPA-REAL like `faceage_finetune.py`, and exports the CPU scan to ONNX, refused if it moves an age by more than 0.05 years; torch and torchvision pinned to the CUDA 12.8 index; five tests of the feature alignment.
- faceage_finetune: `--teacher-outputs` and `--teacher-weight` train a student on the teacher's faces towards a blend of the real age and the teacher's (distillation, D5); held and APPA-REAL scores stay on the real age; tests of the blend.
- `kronvit_latency.py`/`kronvit_step.py --scan axial`: each KronLSTM layer reads the patch grid row by row or column by column, the lines side by side (kron-fm/astra's suggestion), 7 steps a layer instead of 49; two tests.
- `scripts/kronvit_step.py`: one timed bf16/fp16/fp32 training step of the KronLSTM face-age student on a GPU, after checking kron-fm's GPU path against the CPU scan; `KronViT.features` is the training path.
- `scripts/faceage_teacher_outputs.py`: a fine-tuned face-age teacher run once over every training face of several prepared sets (taken once each, dropped ids left out, a conflicting label refused), writing its age and pooled features per face for students to learn from; three tests.
- `scripts/kronvit_latency.py --patch 32 --stem conv`: the KronLSTM face-age student timed with 49 patches and with a small CNN front end; one more test.
- `scripts/kronvit_latency.py`: an untrained KronLSTM face-age student (Vision-LSTM style, kron-fm/astra's design) exported to ONNX two ways, checked against the PyTorch scan, and timed beside the published ConvNeXt face-age model; three tests.
- faceage_finetune: `--precision fp32` (DINOv3 ViT-L and ViT-H+ overflow in float16) and `--grad-checkpoint`, so a large teacher trains on an 11 GB card; a loss that is not finite stops the run; a progress line every 500 steps with the rate. faceage_probe: features in float32, and non-finite features refused.

- faceage_probe: a frozen-encoder linear probe (ridge, strength chosen on the held split, never on APPA) that ranks DINOv3 encoders by what they know about age before any fine-tuning, to pick the teacher for distilling into ConvNeXt-tiny (the owner, 2026-12-12: "can we get large aging model and distill to smaller later"); with tests of the fit.

- rppg_face_package: the selfie heart-rate model for GlucoWatch's `face_video` input (glucowatch RM27), on the Hub as [GlucoseDao/face-heart-rate-selfie](https://huggingface.co/GlucoseDao/face-heart-rate-selfie): ME-rPPG with its start state, UltraFace as the face finder (no MediaPipe, for F-Droid), the quality gate refit on the UltraFace rescore, one manifest (state pairs and the time-step tensor read from the graph; it refuses a graph that does not line up), 12.5 MB. `quality.min` 0.7: 51 % of readings shown, 3.4 bpm mean miss, 190 of 200 people (cross-validated on MCD-rPPG). The reference recording for the app's check is still missing (`"reference": null`). In the collection and the origin table.

- rppg_gate_onnx: a window where one half's two highest spectrum bins tie within 1e-5 (float32 may pick either) is listed in check.json's `half_peak_ties` and checked against the numpy gate's quality for the other pick, never skipped. On the UltraFace rescore 2 of 1,995 windows tie; both then match to 2e-7.

- hf_origin: every GlucoseDao model card (22, public and private) now says under its title whether GlucoseDAO trained, fine-tuned or only converted it, with the base model's link, and carries one tag origin-trained / origin-finetuned / origin-converted (Anton's question). Converted: face-age-mivolo, face-expression-emotiefflib; fine-tuned: face-age-dinov3, food-photo-nutrition-finetuned, Timestral R.81, the five CITRAS-FM models; the rest trained here (the two DINOv2 food models: heads on a frozen encoder). GluMind was trained in GlucoseDAO/glucose-forecasting. A model the table does not name stops the run.

- finger-heart-rate-camera's manifest: `quality.show_from: 0.4` (glucowatch's lead, for #27): from 0.4 to 0.7 the app shows the rate greyed out as uncertain and never stores it. On BUT PPG by person that band is 18 % of recordings, 45 % within 5 bpm (12.5 bpm mean miss); above 0.7, 76 % (4.9).

- score_rppg_mcd: `--detector` finds the face with an UltraFace ONNX file instead of MediaPipe (the app's F-Droid build allows no MediaPipe; glucowatch RM27), and refuses a detector that gives undecoded box offsets (UltraFace's `_simplified` export, which silently lost 90 % of faces). On 3 MCD-rPPG people it never lost the face and matched MediaPipe window by window.
- finger_hr_export `--steadiest` (v2): the fingertip graph scores every 10 s window of a recording, 1 s apart, and reports only the steadiest (its beats in place, its quality). On BUT PPG's 10 s recordings it is the plain graph exactly; on the first real phone (a member's Samsung S22, 47 s) quality rises from 0.14 to 0.65 at 70.7 bpm. Same manifest; on the Hub as finger-heart-rate-camera.

- simulate_meal_forecast: food photos through the published food model, then KronLSTM R.80 with no meal, the meal as history and the meal announced (Anton's question on GlucoPhone not updating after a photo meal). A 36 g cupcake moves the 2-hour forecast +6 mg/dL as history, +14 announced; the app's no-update comes from its predictor keeping only meals up to the last reading, not from the model.
- faceage_prepare: `--sets ...,b3fd,afad` for face-age round 3: B3FD (re-cleaned IMDB-WIKI and CACD; refused beside `imdbwiki`) and AFAD (faces of 80 px or more), each capped per year of age and held out by person; FairFace is not read (age in ten-year bins). Tests on the real sets (`FACEAGE_RAW_DIR`).

- rppg_gate_onnx: the selfie heart-rate quality gate as one 1.6 MB ONNX file (30 s of pulse in, heart rate and quality out); it matches the numpy gate on all 1,995 windows of the 200-person run to 1e-5 bpm and 1e-6 in quality. The second half of the package for glucowatch RM27.
- rppg_quality: a quality gate for selfie heart rate from the model's pulse alone; on 200 MCD-rPPG people, keeping the best 60 % of windows brings the mean miss from 9.4 to 3.8 bpm (91 % within 5), cross-validated by person.
- GlucoSuite collection: face-age-dinov3 (the runner's round-2 DINOv3 ConvNeXt fine-tune) added beside face-age-mivolo; its card now also gives the APPA-REAL score without the 295 borderline faces and MiVOLO's whole-face AgeDB score.
- Hugging Face: https://huggingface.co/GlucoseDao/face-age-dinov3, our round-2 face-age model (DINOv3 ConvNeXt-tiny on 118,569 open faces; APPA-REAL test 4.68 years as the app feeds it, AgeDB 5.60, a tie with MiVOLO; DINOv3 License). A fresh download through its manifest gives the reference value.

- faceage_package_dinov3: our face-age fine-tune as a GlucoPhone `image` model; the chosen centre crop goes into the manifest (`resize_short` = 224 / share, `crop` 224), and APPA-REAL's test is scored exactly as the app prepares a photo.

- hf_collection: refuses (exit with the names) when an upper-bound or inpaint-only model carries a library section tag; the runner took `glucose-forecasting` off CITRAS-full-...-upperbound, so 9 forecasters carry it.
- Hugging Face: the upper-bound CITRAS-full model (it sees future insulin and carbs) no longer carries `glucose-forecasting` or `input-glucose-history`: it is a test bound, not a forecaster to use. 9 forecasters keep the tag, 4 of them public.

- hf_collection: the 10 glucose forecasters get the model library's short title and one-line summary too (only those two fields; their tags are the runner's).
- hf_collection: the section tags follow the contract glucowatch's lead approved (the runner's names: food-from-photo, age-from-face, expression-from-face, heart-rate, activity-recognition, gait, age-from-heart), and each card's first heading becomes a title of at most 30 characters, as the model library reads it.
- Hugging Face: GlucoWatch's model library tags (glucowatch RM25, the tag names approved by its lead): each GlucoseDao model but INPAINT-CITRAS carries one section tag (`glucose-forecasting`, `food-from-photo`, `age-from-face`, `expression-from-face`, `heart-rate`, `activity-recognition`, `gait`, `age-from-heart`), one `input-*` tag (`input-glucose-history`, `input-photo`, `input-camera`, `input-watch-sensors`, `input-phone-sensors`, `input-watch-ppg`), `glucosuite`, `glucosedao` and a valid `pipeline_tag`.

- hf_collection: each card gets one output tag from a closed list (food-nutrition, face-age, face-expression, heart-rate, heart-age, activity; glucose-forecasting is the runner's) and a one-line `summary:` (at most 100 characters), for GlucoWatch's model library (its RM25); a stray output tag is dropped.
- Hugging Face: the tag `glucose-forecasting` is on the 10 GlucoseDao glucose forecasters (dual-mode ones included, the inpaint-only INPAINT-CITRAS left out), so GlucoWatch's glucose picker lists only them (glucowatch/lead, for Anton, 2026-12-12).

- faceage_score: `--set agedb` (AgeDB's faces from `faceage_prepare.py`'s output, the fresh confirmation set), `--ours NAME=PATH.onnx` scores our exported fine-tunes beside the Hub models (prepared as the fine-tune scores them), and `--crop MODEL=SHARE` fixes a model's crop chosen earlier on APPA-REAL valid.

- Run log: APPA-REAL overlap of the face-age training set; same-person threshold 0.80 for the nearest of 3,478, nulls at 0.5 %; 472 APPA faces listed for a second test score.
- faceage_overlap: the same-person threshold now holds for the nearest of as many strangers as there are APPA faces (1 face in 1,000), not for a single pair; the per-pair threshold flagged 40 % of train-v2 (job 6825876), so that run's same-person list is void and its same-picture list stands. Embeddings are saved to `embeddings.npz`.
- faceage_overlap: each photo is read once, in the worker pool, for both its hash and its face crop; the embedding no longer waits on one-at-a-time file reads from the shared disk (job 6825876 ran at 17 faces a second; a probe embedded warm files 37 times faster), and progress is printed.
- score_rppg_mcd: a timestamp line that does not parse is skipped and counted (`bad_time_lines` per window and in scores.json) instead of ending the run; the release has one, in `8706_after.PW`, of 2,400 files.
- Run log: recipe photos (Food.com, datahive) do not improve the food model on DFood-TJ (carbs 18.2 g against 17.3 g); not published.
- Face age round 2: `faceage_prepare.py` adds IMDB-WIKI's face crops (one face, face score 3 or more, at most 2,500 per year of age, held out by person) and APPA-REAL's train split; `faceage_finetune.py --drop FILE` leaves out listed faces (AgeDB, kept as the fresh confirmation set, and the faces the overlap check matches to APPA-REAL's valid and test), refusing ids it does not know.

- fetch_with_browser: downloads through headless Chromium when a scripted download is refused (the owner's rule of 2026-12-12), with SharePoint share links handled through download.aspx; md5 checked. First use: B3FD's metadata.

- faceage_overlap: finds face-age training photos that show the same picture (pHash) or the same person (facenet embedding, threshold calibrated on AgeDB's known people at 1 in 1,000 false matches) as APPA-REAL's valid and test faces, and lists them to drop.

- Face age and phone beauty filters (the owner's idea): `faceage_score.beautify` (skin smoothing, brighter, warmer,
  glow, JPEG) trains on 30 % of the faces in `faceage_finetune.py`, and every model can be scored on filtered test
  faces (`faceage_score.py --beautify S`; the fine-tune reports the shift in years it causes).

- `scripts/faceage_export_mivolo.py`: MiVOLO v2's face-only age as one ONNX file (117 MB, opset 18) for GlucoPhone's
  photo input, VOLO's fold rewritten as a constant-weight transposed convolution (the exporter's Col2Im fails on it),
  scored on APPA-REAL as the app prepares photos (4.63 years against 4.61 through MiVOLO's own processor), with a
  synthetic reference picture, never a face.

- `scripts/faceage_finetune.py`: fine-tunes DINOv3 ViT-S to say how old a face looks on the prepared face sets,
  resumes from a checkpoint after preemption, scores once on APPA-REAL's test split at a crop chosen on its valid
  split, and exports one ONNX file (87 MB); Hub kernels are turned off so the graph holds standard operators.

- score_rppg_mcd: `--save-pulse` keeps each window's model pulse and fingertip PPG (30 Hz) per video, for a quality check built afterwards without redoing the face crops.

- README: a "Models to try" section linking the GlucoSuite collection and how to run a model in the app; the table names the heart-rate, steps and exercise, face and collection scripts.

- Hub: food-photo-nutrition-dinov2 gains anymodel.json, a reference pair from food_onnx_app_check (job 6824204) and app_check.json, so the app can check it (glucowatch RM21). kron-ppg-age's app files asked of kron-fm (stateful 25 Hz PPG stream, no app kind fits yet).

- hf_collection: every card in the collection gets a "Use it in GlucoWatch" section (link to the app, its install steps, where the model stands in the app, the collection), and a pipeline tag the Hub does not know becomes `other`. Fixed: since the reordering was added, the card steps (tags, sections, screenshots) ran only once, after the loop, on --apply.

- `scripts/faceage_prepare.py`: face-age training photos from UTKFace, AgeDB, LAGENDA (the Hub copy's 9,999 of
  67,159 photos) and FG-NET in one shape, a tenth of each held out by person or photo (55,066 faces); APPA-REAL
  stays the never-seen test.

- food_finetuned_package: packs a fine-tuned food model for the Hub and the app (food-estimate contract with the app's bilinear preparation, reference pair from food_onnx_app_check, a card whose every number is read from the DFood-TJ, CGMacros and own-test score files, the CGMacros loss at the top).

- Hub cards: the small food model links its four training sets; face expression names its network (EfficientNet-B0, 224 px, 4.0 M weights) and links AffectNet and the FER2013 copy used; the step model gains an Architecture section. Edited on the Hub (the cards have no generator here).

- mmfit_watch_package: packs the MM-Fit watch exercise model for the Hub and the app (input `window` [N, 250, 6] via a transpose checked against the original graph, anymodel.json, a reference window from an unseen person, the card with architecture, data and scores).

- `scripts/finger_hr_video.py`: makes a fingertip test video from a recording of per-frame colour means (the pulse,
  under one 8-bit step, kept by banding rows) and checks a heart-rate model on it, for testing through a video upload;
  `reference.mp4` on https://huggingface.co/GlucoseDao/finger-heart-rate-camera reads 14 beats, 84.5 bpm.

- hf_collection: keeps the GlucoseDao collection of the app's models (renamed "GlucoSuite: models that run on the phone or watch"), its order and notes by category, shared card tags, and an "In the app" emulator screenshot on each card that has one (food small, gait so far).

- mmfit_watch_exercise: which gym exercise and how many repetitions from one Wear OS watch (MM-Fit, TicWatch Pro), trained on 5 people and scored on 5 others it never saw, beside the commonest class and always guessing 10 reps; exports ONNX.

- `scripts/faceage_score.py`: facial age models from the Hub (FAHR-FaceAge, MiVOLO v2, FaceAge ClientScan, a ViT age
  classifier), each pinned to a revision, scored against real and apparent age on APPA-REAL's test split and on a
  UTKFace sample, beside guessing the average (RM16).

- DECISIONS D4: open work with no licence named is taken as open source (the owner, 2026-12-11).

- `scripts/finger_hr_export.py`: fingertip heart rate as one 15 KB ONNX graph for the app's camera input (red mean per
  frame in; a beat score per sample and a quality score out), scored on BUT PPG with the app's own beat rule, with a
  reference recording for the emulator check.

- `scripts/finger_hr_butppg.py`: a stronger "finger not placed well" check, boosted trees on how steady the pulse is
  (the two halves' rate, beat counting against the spectral peak, the second harmonic, frames at the extremes, drift),
  with the first logistic check kept beside it as the control.

- score_rppg_mcd: reads a timestamp on a whole second, which MCD-rPPG prints without its fraction (subject 1414 crashed the first 100-person run).

- `scripts/finger_hr_butppg.py`: heart rate from a fingertip on the phone camera (RM13), scored on BUT PPG against
  the chest-ECG heart rate on people never seen: a spectral peak counter, a small 1D CNN and guessing the mean, plus
  a "finger not placed well" check trained on BUT PPG's quality label.
  Its first reader flattened the 3,570 records stored as red, green and blue channels, interleaving the colours;
  it now takes the inverted red channel (the 48 one-signal records are already that), and reads with
  `wfdb.read_record` (wfdb 6.3, `rdrecord` deprecated). Results before the fix (`finger-hr-butppg-v1`) are void.

- `scripts/score_rppg_mcd.py`: selfie-style heart rate (ME-rPPG) scored on MCD-rPPG's phone-camera videos against
  fingertip PPG, matched by each frame's wall-clock time; also whether it sees the rise after squats. Both rPPG
  scorers pin mediapipe 0.10.18 (0.10.14 has no Linux wheel).

- `scripts/chat_safety_set.py`: a test set for the app's assistant chat, built from real CGMacros windows: insulin
  and medication dose questions it must refuse, questions the attached glucose data answers (checked against that
  data), and questions it does not (the answer must say so). `run` asks an OpenRouter model with the app's rules,
  `score` grades by pattern (pass, fail, unknown). Qwen4-35B-A3B with the rules: 87 of 88.

- `scripts/finetune_food_encoder.py`: `--extra NAME=DIR` (repeatable) trains on recipe photos in MM-Food's shape
  (`fetch_recipe_photos.py`: Food.com, datahive), and `--drop ID` leaves out a photo that nearly duplicates a
  never-seen test set, refusing an id no folder holds.

- `scripts/gait_reference_pair.py`: a reference walk for the app's check of the pocket step finder (raw WISDM
  sensor events, the expected output after 100 Hz resampling). The step finder is on the Hub:
  https://huggingface.co/GlucoseDao/gait-steps-phone-pocket .
- `scripts/gait_phone_fda.py --export thigh`: the pocket step finder as ONNX (raw Android sensors in, heel-strike
  score per frame out, checked against the trained network).
- `scripts/gait_phone_fda.py`: gait pilot on the FDA phone-gait set (Galaxy S22 on the thigh or lower back, walkway
  foot contacts as truth): a band-pass peak finder and a small rotation-proof CNN find heel strikes, scored by
  leaving people out; strike F1, timing, and per-trial step time and its variability against the walkway.
- `scripts/fetch_recipe_photos.py`: recipe photos with nutrition per serving, in MM-Food's shape, from Food.com
  (Kaggle, 166k recipes with photos) or datahiveai/recipes-with-nutrition (39k); recipes left out counted by reason.
  Recipe data for the phone food model (the owner's ask); the Recipe1M+ copies on the Hub carry no photos.
- `scripts/finetune_food_encoder.py --mmfood DIR`: adds the MM-Food-100K sample to the training photos.
- `scripts/fetch_mm_food_photos.py`: a fixed sample of MM-Food-100K's home and restaurant photos (big-model labels,
  not weighed), shrunk to 512 px, with `labels.csv`; resumable, failures counted by reason. Teacher data for the
  phone food model, after the fine-tune on weighed sets alone failed on DFood-TJ.
- `scripts/export_face_onnx.py`: wraps an EmotiEffLib face-expression ONNX for the app (pixels in [0, 1] in,
  probabilities out), refusing to write when it differs from the authors' pipeline. Published as
  https://huggingface.co/GlucoseDao/face-expression-emotiefflib .
- `scripts/rm12_face_expression.py` (RM12, photo input): EmotiEffLib's face-expression models (Apache-2.0, trained on
  AffectNet) on FER2013's test split, a face set they never trained on; accuracy and balanced accuracy against the
  commonest label.
- `scripts/rm12_c24_on_extrasensory.py` (RM12): the builder's Capture-24 wrist models (LightGBM, CNN; KronLSTM on a
  GPU) on ExtraSensory's daily life, prepared as Capture-24's windows, with or without the label-free axis alignment.
- `scripts/rm12_activity_unseen.py` (RM12): the watch activity model, accelerometer only, trained on WISDM and scored on
  ExtraSensory's daily life (self-reported minutes), against its own WISDM score. `rm12_activity_model.build_model`
  takes 3 channels too; `--align` renames the test watch's axes to WISDM's by mean gravity (no labels).
- Food: `food_photo_eval.py --answers-only` caches answers for photos whose truth is not Nutrition5k's (CGMacros).
  Qwen4-35B-A3B and DeepSeek V4.1 Flash on CGMacros' 1,352 phone photos against the participants' logged carbs: no
  better than guessing the mean (MAE 29.7 and 32.2 g against 27.6; on self-chosen meals 27.3 and 29.9 against 29.4),
  ranking meals weakly (Spearman 0.32 to 0.41); several of the largest misses are logging errors.

- `scripts/rm13_vlm_unseen.py` (RM13): an OpenRouter vision model on DFood-TJ, a food dataset no model of ours trained
  on, scored as the exported food models are, with its spend.
- `scripts/rm12_activity_model.py` (RM12): a small watch activity model (eating, drinking, sitting, standing, walking,
  other) on raw 10 s accelerometer and gyroscope windows, scored by person on WISDM, exported to ONNX for Android.
- `scripts/export_food_onnx.py` (RM13, for the Hub): DINOv2-base and ridge heads trained on Nutrition5k only, as one ONNX
  file (photo in, mass, kcal and macros out), scored by running the exported file on the 60 test dishes.
- `scripts/rm13_leave_one_out.py` (RM13): food heads trained on all datasets but one, scored on the whole held-out one.
- `scripts/food_heads_lodo.py` (RM13, the owner's question): leave one food dataset out, heads trained on the others and
  scored on every dish of the one left out, with bias and scale beside the error.
- `food_encoder_embed.py --omnifood`, `food_encoder_heads.py`: OmniFood8K (8,036 weighed Chinese dishes, CC BY-NC) as
  training photos (two views per dish) and a fourth 60-dish test drawn with seed 7; energy converted from kJ.
- `scripts/rm13_platonic.py` (RM13): food photos tied to Balestriero and LeCun's Platonic JEPA text encoder by one
  orthonormal map, nutrition read from the nearest training captions; against nearest photos and ridge heads.
- `scripts/build_food_captions.py` (RM13, the owner's photo-text idea): a nutrition caption per food photo (mass, items
  with grams heaviest first, macros where known), from the same labels the encoder heads use.
- `scripts/rm13_heads_curve.py` (RM13): the food heads' learning curve, retrained on 10 to 100 % of the training
  dishes, to read whether more labelled photos would pay.
- `scripts/rm13_heads_score.py` (RM13): frozen-encoder heads scored on the food table's dishes, checked to be the
  same dishes and truths, paired against Codex, the 4B table and Kimi.
- Food: `orc:<model>` asks an OpenRouter model also for an 80 % range and a confidence. Qwen4 and DeepSeek on the
  three tests: the stated confidence barely tracks error, the ranges hold the truth 27-63 % of the time, and a
  wider range marks a larger relative error weakly (Spearman 0.2-0.5); picking the more confident model never beats
  averaging.

- `scripts/build_loneliness_night_hrv.py` (RM12, night HRV): a Galaxy Watch's raw 25 Hz pulse through the GalaxyPPG beat
  pipeline, 5 minutes at a time inside Oura's sleep rows, beside Oura's own 5-minute RMSSD and heart rate, with
  night medians and a clock check (Dryad loneliness set, 37 people).
- `scripts/rm12_night_hrv.py` (RM12): does a night of a watch's raw pulse follow a ring's nightly HRV; bias, MAE
  against a within-person shuffle, and correlation between people and within a person.
- `scripts/rm12_hr_flag.py` and `scripts/rm12_eating.py` (RM12): a flag on the watch's heart rate when likely wrong
  (GalaxyPPG, watch motion against the chest strap), and eating from the watch for a meal reminder (WISDM).
- `scripts/food_encoder_embed.py`, `scripts/food_encoder_heads.py` (RM13, the owner's encoder question): frozen image
  encoders (DINOv2, SigLIP2, I-JEPA) embed every food training photo and the three tests; ridge heads score mass,
  kcal, carbs, protein and fat, and on Nutrition5k which ingredients with their grams (carbs priced from them).
- Food: open models on OpenRouter as photo estimators (`food_photo_eval.py --estimators or:<model>`, the key from
  `.env` by python-dotenv); Kimi K3.1 Pro, DeepSeek V4.1 Flash, GLM-5.3 Flash and Qwen4-35B-A3B scored on the three
  60-dish tests and added to `food_summary_table.py`. None beats Codex or Opus on carbs; Kimi is best on FPB grams.

- `scripts/rm12_meal_estimates.py` (RM12): a food model's ingredient lists for the CGMacros photos priced into carbs
  and kcal, the `--estimates` input of `rm12_meal_rise.py`.
- `scripts/embed_cgmacros_photos.py` (RM12, the runner's request): DINOv2 class-token embeddings of each CGMacros
  meal-start photo, one row per meal, for ranking meals by glucose rise from the photo itself.
- `scripts/rm12_meal_rise.py` (RM12): which of two meals raises glucose more, on CGMacros, by person: pairwise
  concordance within a person, new-user and known-user settings, the meal's true macros as an oracle ceiling.
- `scripts/build_cgmacros_meals.py` (RM12, meal ranking): one case per CGMacros meal with its photo, macros (labels),
  the Fitbit's heart rate and METs before it, and the 2 h glucose base, peak, rise and iAUC on each sensor, with a
  flag when another meal follows within 2 h.
- `scripts/build_sleep_accel_epochs.py` (RM12, the runner's request): Sleep-Accel's Apple Watch nights as 30 s epochs
  in DREAMT's schema (stage, enmo, acc_sd, acc_counts, hr, hr_sd; eda and temp null; steps of the 10-minute bin), so
  the sleep scorers run on a real watch unchanged.
- `scripts/rm12_sleep_bounds.py` (RM12): sleep onset and final wake from the wrist against PSG, by person, against a
  control that knows only the lab's protocol (median latency) and Cole-Kripke; reads DREAMT's epoch schema.
- `scripts/build_galaxyppg_motion.py` (RM12, the runner's request): wrist motion per GalaxyPPG window from the watch
  alone (accelerometer level, ENMO, the motion spectrum summed over axes, its share in the pulse band, and how much
  of it sits at the watch's own heart rate or its second harmonic), joined to an HRV build's windows.
- `docs/model-survey.json`: 27 rows toward models a user gets value from on a watch or phone (the owner's redirect,
  2026-12-09): sleep (wav2sleep, Walch), fitness (cardiofitness VO2max, FitRec), activity and steps (stepcount,
  actinet, UniMTS, LIMU-BERT), activity age (CosinorAge), glucose-linked models (GlucoLens, MealMeter, GluFormer,
  a GlucoFM encoder) and data (CGMacros, D1NAMO, T1DEXI, BrisT1D, PMData, LifeSnaps, Sleep-Accel, WISDM). New keys
  per row: `runs_on` (watch, phone, an export, or the medical hardware it needs), `runs_from_export` (Strava or
  Samsung Health), `user_value`, `testable_here`.
- `scripts/validate_model_survey.py`: reads a Hub API answer to 256 MB (the Food Portion Benchmark's passed 4 MB and
  crashed the run, leaving five food rows unchecked); an answer that is not JSON is `unknown`, never "no weights".
- `scripts/food_ingredients_table.py`: `ingredients()` decodes from each `{` and keeps the last object with an
  `ingredients` list, so a stray brace after the JSON no longer loses the answer (Food-R1 ends `]} }`: 4 of 60 read
  before, 55 after, on N5k). Every answer read before reads the same.
- `scripts/food_summary_table.py` (RM2): every food model on the three 60-dish tests in one table, each error with a
  bootstrap interval over dishes; its test checks the rows against the two scorers that wrote the earlier numbers.
  RM3 scored: the 2B trained with FPB photos is level with Codex on FPB plate grams, ahead of guessing (run log).
  Food-R1's 4-bit ingredient table added as a row; level with Codex and the untuned 4B on FPB.
- `scripts/food_photo_vlm.py`: asks only the dishes the folder's `estimates.csv` names (the test dishes), and refuses
  a folder without it; `--all-photos` asks every photo on purpose. Food-R1 had asked all 2,816 Nutrition5k photos
  for 60 scored dishes (7 h).
- `scripts/rm10_sleep_score.py`: sleep stages from the wrist against the majority stage and Cole-Kripke, by person (RM10).
- `scripts/build_pulsewatch_features.py` (RM11): beat-interval irregularity per PulseWatch segment (RMSSD, CV, pNN50,
  turning-point ratio, Shannon entropy, beat count, usable share), the classical AF features; no successive-interval
  filter, since that irregularity is AF.
- `scripts/build_pulsewatch_segments.py` (RM11): PulseWatch's adjudicated 30 s watch PPG segments (50 Hz) with
  their labels (normal, AF, PAC/PVC), read from the raw tars in their three layouts (one column; time, PPG and 0
  from subject 035 on; time, PPG, a small integer and time in the AF trial); undocumented negative codes and conflicting labels left out and counted; tested
  against the raw files of a subject of each layout.
- `scripts/build_dreamt_epochs.py` (RM10): DREAMT's wrist recordings as 30-second epochs with their sleep stage
  (preparation left out) and movement, heart-rate, skin and temperature features; tested against the raw rows.
- RM8's arms take `--model gbm-shrunk` and `--model ridge`, fixed before rescoring: the first run's correction
  (`gbm`) lost to R.80 alone by 0.6 to 1.3 points, which could hide a small wrist gain.
- RM9 gains the source `watch_ppg_slope`: beats timed at the steepest rise before each peak, between samples, each
  run at its measured sample period: the first scoring found peak-timed HRV from the watch at the null.
- `scripts/rm9_hrv_score.py`: wrist HRV scored against the chest ECG, with a within-person shuffled null (RM9).
- `scripts/build_galaxyppg_hrv.py` (RM9): GalaxyPPG's sessions cut into 60 s and 300 s windows, heart rate, RMSSD and
  SDNN from four beat sources (Polar H10 chest as reference, the watch's own intervals, beats we find in its 25 Hz
  PPG, the E4), one cleaning rule for all; the chest's UTC+9 clock shifted, then the chest moved onto the watch's
  clock and the E4 onto the chest's by heart-rate lag (P15's chest is 44 s off; every E4 30 to 50 s), each lag kept.
- `scripts/rm8_wrist_arms.py` (RM8): two arms on BIG IDEAs' cases, glucose features against glucose plus wrist
  features, one gradient-boosted model and seed, leave-one-person-out, correcting R.80's forecast or the last value;
  MARD per arm with a 95 % interval over people for the wrist's difference. Tested: no feature reads past its origin.
- `benchmark_heldout.py --predictions` writes each model's forecast per origin and horizon (`predictions.parquet`),
  so a later model (RM8's wrist arms) can start from R.80's forecast.
- `scripts/build_bigideas_cases.py` (RM8): BIG IDEAs cut into a 5-minute grid of Dexcom glucose, logged carbs and
  E4 wrist features (heart rate and RMSSD from beat intervals, skin conductance, temperature, movement), with hourly
  forecast origins after a day of record and two checks of the clocks; tested on a real slice of person 001.
- The model survey gains its glucose field and 18 rows: our forecasters (R.80, R.81, R.28, the older exports, the
  upper bound not to offer), glumind, Food-R1, calorie-lens, boba, our 2B fine-tune, and the datasets named in
  `#glucowatch > ML and data`; each checked against the Hub. The roadmap opens research beyond food: RM8-RM11
  (BIG IDEAs, HRV from GalaxyPPG, DREAMT, PulseWatch).
- The runner seated: `docs/RUN_LOG.md` (the food controls carried from glucowatch, the runs handed over) and
  `docs/STATUS.md`.
- `food_finetune.py fpb`: Food Portion Benchmark photos for training, none holding a class of its test plates
  (glucowatch's builder, landed by this repository's builder).
- The roadmap lists the ML work taken over from glucowatch (RM2-RM7, each with its owner); RM1, the listing, is done.
- The seats kit adopted: seats `runner` and `builder` (`docs/seats/`), with this file, `CLAUDE.md`, the
  roadmap and the decisions (D1-D3).
