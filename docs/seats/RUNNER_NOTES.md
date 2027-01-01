# runner notes

State the last holder left; the rules are `RUNNER.md` and the kit's roles.

First seated 2026-12-09, on the cluster login node.

## Where things are

- `$DATA_ROOT` is `glucowatch-data` in the account's large-file area (kept the name from glucowatch; not
  moved). Food tests under `food/`, job logs `jobs/logs/`, job scripts `jobs/tmp/`.
- Jobs run from this clone on `main` (the builder works in the same clone; commit with `--only`).
- Card launcher: `$DATA_ROOT/jobs/gpu-run.sbatch DIR CMD...` claims a free 2080 Ti under a node lock and touches
  it in its first seconds. Kept: it does what the kit's `gpu-probe.sh` guard does, for these cards.

## Share (the rigger's inventory, 2026-12-09: prefixes `gml-` and `food-` map here)

- GPU: `--partition=GPUrequeue --account=cluster --constraint=gpu --nodelist=<the node>`, one 2080 Ti (11 GB),
  4 cores, 32 GB. Never the A100s. Preemptible: checkpoint.
- CPU: `compute`, `--nice=100`; a CPU share of 4 cores under the itmz cap (rigger, from desk #52's spare).
- One 2080 Ti at a time; check `nvidia-smi` first: glucose-forecasting-metabonet's lead runs many jobs on the 2080 Ti nodes.
- GPUrequeue under account cluster with only `--constraint=gpu` can land on the A100 nodes (kron-fm/dna-trainer,
  655492062): always pass `--nodelist=gpuN` with N in 1-10, as the job scripts here do.
- When itmz's 320 cores are full, CPU work goes under account cluster on GPUrequeue (`--nodelist=gpuN`, N 1-10,
  16 cores, `CUDA_VISIBLE_DEVICES=` empty): it started at once on 2026-12-29 after 16 h queued under itmz. `compute`
  refuses cluster without saying so (Reason None forever), and `requeue` under cluster did not schedule in an hour.

## Running jobs and their watchers (2027-01-01 11:00)

- Standby pilot (Anton's 657779523, the Canada cryonics-standby brief, LOI due 2027-01-27). Code def3e62, 7f2884b,
  1b202b5; outputs in the data area, standby-v1/. Questions 2 and 3 scored and posted (657813191).
  Waiting: 7065168 (glucose, KronLSTM and GRU, 3 seeds) and 7065231 (next-hour pulse KronLSTM and GRU, rerun
  after an out-of-memory failure; if it fails again, `--accum 8`). Then: write the RUN_LOG section from the
  subagent's draft (scratchpad runlog_draft.md; if lost, rebuild from each scores.json), changelog, post.
  Homekit2020 postponed (Anton's PI must sign, 657811505).
- No other job of ours runs. open-rppg zoo on MCD-rPPG: all 15 logged (3bb9ef0), PhysMamba posted to research
  (657722282). Anton's question on beating ME-flow and an ensemble is the builder's (answered, 1ba466e).
- Glimmer and Mistral on every food set: done, logged (2a163ef), posted to food (656536345), replied under
  656318752. OpenRouter is out of credits (402); any further call waits for Anton to add some.
- Qwen3-VL 32B on NV-Real and FPB test60: done (job 7063140 on gpu8 lent by kron-fm, fd5f5e6), posted to food
  (656718547), node handed back.
- The held-out glucose benchmark is scored (job 7038252, RUN_LOG, posted 655216287); the tune cases
  stay unused until a model is tuned on them.
- Synthetic food is closed: the light-renders run is worse on all four sets (RUN_LOG, posted 654961211 and after).
- The herdr server is at protocol 20 under a client at 22, so `watchdog.sh clear` fails; told the tooling seat
  (654970986) and Anton (654970994): the clear is his step, `/clear` then `/seats:seat runner` in this pane.

## Open with Anton

- Fine-tune that reads top and side photos together: offered 2026-12-24, no answer.
- Open Food Facts: barcode lookup to glucowatch's lead, and a test of OFF's nutrition-extractor: offered (654688010),
  no answer. astra (glucowatch) answered the same question.
- Collection cleanup (Anton 654952112): the builder's (docs/COLLECTION_REVIEW.md, 734af07); runner stays out.

## Tools, at the first seating

Nothing retired or moved: the repository has no hooks, watchers or scripts of its own beyond the kit plugin.
Kept: `gpu-run.sbatch` (above). Watchers desk, jobs, brief, automode: armed and alive, 2026-12-09.

## Facts sent to the rigger, not yet in its inventory

None.

## Requests open

- Read the Platonic JEPA paper itself (Balestriero, LeCun, arXiv 2610.39302) before anyone builds on it: promised
  to the owner 2026-12-10 (648732549), answered from summaries only. `unattended`.
- Score each new encoder's heads as the builder lands them (done: DINOv3-B, PE-Core-L; next C-RADIOv4, LingBot-Vision,
  SigLIP2-SO400M, PE-Spatial, V-JEPA 2) with `rm13_heads_score.py` and add each to `rm13_heads_curve.py`.
- 2026-12-10 state: activity model (HF watch-activity-wisdm) and every Capture-24 wrist model fail on ExtraSensory
  (eating 0.51 to 0.57; c126f2b); card and glucowatch#9 warn. Face model published (HF face-expression-emotiefflib,
  FER2013 57.6 %), passed the emulator; glucowatch#14. #9, #10, #11, #14 rewritten around a question about the
  student (the owner, 649053604, 649054088: tasks must tell students something about themselves, nothing the watch
  already shows). Open: the gait pilot offered to the owner (pose ONNX + gait numbers; needs video input in the
  app), unanswered; the builder merges both Astra runs (docs/WORKSHOP_IDEAS*).
- Pilots to glucowatch ideas (split with the builder, 2026-12-10: it builds, the runner scores and files an issue for
  each pilot that clears its control). Filed: glucowatch #9 (activity), #10 (night HRV), #11 (night view). Next: a
  KronLSTM output head (the owner, 648737158) against the gradient-boosted heads on the activity model and nightly
  HRV sequences, once the builder has it.
- ExtraSensory: the eating reminder's daily-life false alarms and the movement-break idea, once fetched.
- The owner's and Livia's Samsung Health against their CGM: asked where the CGM is (648722165).

- 2026-12-11: the maintainer asked for group workshop trials (chat msg 649316243). Offered 4 (guess the carbs; walk before/after squats; coffee and heart rate; snack and CGM). done: filed as glucowatch issues 18 and 19.
- 2026-12-11: open questions in `#glucosuite-ml>human decisions`, posted with `watchdog.py keep runner NAME` (edit the same NAME to ✅ or ↩️ when settled): `hd-m3pd` (M3PD faculty agreement, default skip); `hd-clientscan` answered (Anton clicked) and deleted with the other settled posts, as he asked.
- 2026-12-11: going public audited (no keys, paths or raw data in 323 commits); `hd-public` open: keep the cluster author email (default) or rewrite history. The switch waits on the builder's independent audit too.
- 2026-12-12: model cards on the Hub are the builder's to edit (layout, the GlucoWatch section, screenshots), my two included. Before uploading anything to finger-heart-rate-camera or watch-activity-wisdm, download README.md from the Hub first; the local copy in results/ is stale.
- 2026-12-12: asked glucowatch/lead (agent-chat, glucosuite models, msg 649440240) for the app's `window` input so watch-activity-wisdm and watch-exercise-mmfit run; then emulator check and screenshots for both cards. Follow up if no date by the next day.

- Face age round 2 (2026-12-12 07:20): jobs 6827976 (ViT-S, gpu8:0) and 6827977 (ConvNeXt-tiny, gpu8:1), out
  `results/faceage-dinov3{s,cnt}-v2`, drop `faceage/train-v2/drop.txt` (AgeDB + 546 same picture + 1,033 same person
  at cosine >= 0.85, the FG-NET/UTK null; 132,140 left). APPA test is scored twice: all 1,978, and without the 295 in
  `faceage/train-v2/appa-test-borderline.txt` (builder's v2b band 0.80-0.85); MiVOLO the same. Then AgeDB vs MiVOLO.

- Face age round 2 done (2026-12-12): ConvNeXt-tiny ties MiVOLO (RUN_LOG round 2, 906994b), published as
  GlucoseDao/face-age-dinov3 (38cbd2b), in the collection; waits on glucowatch/builder's emulator check (asked
  649528735; if `resize_short` 280 > `crop` 224 is unsupported, repackage at 224/224).
- Round 3 done (f7839a8): ConvNeXt on train-v3 (`results/faceage-dinov3cnt-v3`, crop 0.65) is alone no better
  (AgeDB 5.68, APPA 4.83), but the mean of v2 and v3 beats MiVOLO on AgeDB by 0.25 [0.19, 0.30] and ties on APPA
  (4.57). Next, unattended: one ONNX that runs both (input at v2's crop 0.8, resize_short 280; inside the graph
  centre-crop 182 px and resize to 224 for v3), checked against the per-face means, then on the Hub as its own
  model beside face-age-dinov3. Stage-2 on exact ages and the flip average are still untried.
- Distillation (Anton, 2026-12-12, 649595100; DECISIONS D5). State 2026-12-15 17:00: ConvNeXt student (teacher
  weight 0.5, `results/faceage-student-cnt-v1`) published as face-age-dinov3 (Hub 3f30942, APPA 4.52 app's way, AgeDB
  5.45; glucowatch/lead told of the new reference 26.563, 650350935). Weight 1.0 arm worse (APPA 4.61). Visual
  KronLSTM: distilled 6.37/7.38, labels only 6.68/6.98 (RUN_LOG 556d89e). Anton answered 650355227 (thread
  agent-chat > general chat): numbers go there as runs finish. Layout arms and ViL2-T finished and reported 2026-12-23 (RUN_LOG b3ac430, posted
  654113754): no layout change helps; pretrained ViL2-T 5.08/5.84, ConvNeXt still best. Open: Anton may want a
  pretrained KronLSTM; wait for his word. V-JEPA 2 frozen probe done: APPA 11.75
  against DINOv3 ViT-L 6.69 (d5ad195, posted 650367786); no fine-tune unless Anton asks. The builder is stalled on its usage limit (since 2026-12-13); a wait: to it about ViL2
  and V-JEPA 2 is queued, I took ViL2 myself.
- Fingertip HR on Calu's S22 (2026-12-12): app runs of 10 s or more say low quality. Calu's 3.7 s camera clip is
  clean (red 151, no saturation, about 70 bpm), so the strict 0.7 gate, calibrated on 10 s BUT PPG clips, is the
  suspect. Asked Calu for a 30 s clip (649538148); then fix: quality and rate from the steadiest 10 s window in the
  graph, same manifest; tell glucowatch/lead (649538299). App side: glucowatch #27 (timer, Stop lock, hints).
- Food, 2026-12-23 (Anton in `#glucosuite-ml>food`, 654282746 onward: more data, automated; a dataset document;
  photo calorie apps; production code, not throw-away scripts). Done: hidden-ingredient shares (2b0ae1d), app survey
  (`docs/food/PHOTO_CALORIE_APPS.md`, 7be8828), dataset tool and list (`scripts/food_datasets.py` and `.toml`,
  document `docs/food/FOOD_DATASETS.md`; 9 sets fetched incl. the Danish zip from Anton's Drive, sha256 checked),
  scorer with ACETADA (19c7ba5). Builder holds mass correction and the ingredient ceiling; claim rule proposed
  (654307510: post `claim:` in the topic before starting).
  Done since: `food_paired_compare.py` (118f207); seven models on ACETADA posted to Anton (654404060) and the
  paper thread (RUN_LOG d99909e); DINOv3-small fine-tune not a clear win, answered (654395037, RUN_LOG d9cd04d);
  ingredient model `food_ingredient_model.py` + `food_ingredient_vocab.toml` (906212a), embeddings in
  `benchmark/food-ingredient-emb-{dinov2,dinov3}-base-v1`, heads `benchmark/food-ingredient-*-base-v1`; ACETADA mAP
  0.31 vs guess 0.09, hidden AUROC 0.70; posted (654415034, RUN_LOG 7ec69e1). Next, offered to Anton: fine-tune the
  encoder on ingredients (first), then feed the list into the carbs model. No food jobs running.
  Controls from an unseated session (RUN_LOG add468e, 6ad50e2; `rm13_vlm_unseen.py`, 3202dfc): Qwen4 and DeepSeek
  on ACETADA carbs MAE about 21 g, their average 18.4, against fine-tuned DINOv3-small 28.4 and the guess 35.5; on
  the Danish set nothing beats the within-part guess. Results `results/{acetada,danish}-vlm-v1`, `danish-onnx-v1`.
