# Roadmap

Open work only, in order. Each item is a section `## RMn — name` with a line saying its state and its
owner. A done item leaves this file; `docs/CHANGELOG.md` says what landed.

The food items come from glucowatch's RM14 (carbs from ingredients and a food table) and RM15 (our own small
model), the benchmark and the survey from its builder's notes; handed over by glucowatch's builder on 2026-12-09.
The three food tests (Nutrition5k test split, NutritionVerse-Real 60 dishes, Food Portion Benchmark 60 plates,
seed 7) and every number so far are in `#glucowatch > carbs and food`.

## RM4 — Larger open models: Qwen3-VL 8B or 32B in 4 bits over several 2080 Ti cards

State: `unattended`. Owner: `builder` (loading across cards), `runner` (the runs). Never the A100s.

## RM5 — Training labels from other kitchens

State: `blocked` on the owner (glucowatch's `human decisions`). Owner: `builder`.
Whether Claude or Codex may label photos for training (the account's terms, not a dataset licence), and whether
DFood-TJ (3,280 weighed hospital meals) is downloaded by hand: its site refused a scripted download as
unauthorised, and no other way round is tried.

## RM6 — The held-out glucose benchmark: forecast cases cut from the built set

State: `unattended`. Owner: `builder` (the cases), `runner` (scoring the bundles).
The set `benchmark/metabonet-heldout-v2/` under glucowatch's data folder is built (`scripts/build_benchmark_set.py`).
Next: cut forecast cases from it (origins, history, truth) in the form the scorer reads, and run the listed
bundles over them. Read where it lies on the cluster; nothing copied out or published.

## RM7 — The model survey kept

State: `unattended`. Owner: `builder` (rows checked against the Hub and GitHub), `runner` (the measured columns).
`docs/model-survey.json` and its page. The food numbers of the run log's three-test table go into it; glucowatch's lead
collects the trainers' best models by data type (its RM9) and hands the list here.

## Research beyond food

The owner, 2026-12-09: "start research not only on food models but also and HRV, PPG and others". What we hold is
in `docs/model-survey.json`; the datasets below already lie on the cluster in kron-fm's data folder
(`kron-fm/data/input/ppg/`), read there in place, nothing of them committed. Known before starting: no run of the
forecasting repository gains from heart rate, steps, sleep or exercise (the maintainer's records, MetaboNet), and
kron-ppg-age reads a wrist worse than guessing the median (kron-fm's ppg-trainer; that model stays theirs).

## RM12 — Models that give a user value from wearable or phone data

State: `unattended`. Owner: `builder` (step 1, the survey rows), `runner` (steps 2 and 3).
The owner, 2026-12-09, redirecting the research: "we need to train or get hf models that can use wearable or phone
data and produce useful health, sports, longevity or curiosity value for the user"; a link to glucose or diabetes is
a plus, not a must. RM8 to RM11 are scored and become building blocks (AF from the watch works, sleep/wake is
moderate; beat-to-beat HRV recomputed from a watch's raw 25 Hz PPG export does not track the chest, while the
HRV the watch itself reports, averaged over minutes at night, was not tested and is a valid input).

1. Survey open models (Hugging Face, GitHub) that take PPG, accelerometer, heart rate, sleep or steps and give a
   user-facing output: fitness (VO2max, recovery), sleep, activity, stress, biological age, rhythm. Licence and
   weights checked for each, into `docs/model-survey.json`. Candidates named before any check: PaPaGei, NormWear,
   Oxford's activity models, kron-ppg-age (licence open).
2. Run each usable one on the public data we hold, against a simple control; rank by what it gives the user.
3. Fine-tune the best foundation model on the outputs that matter, glucose-linked first where the data allow.

Glucose-linked candidates the builder named (survey, 2026-12-09), each still to be run:
- PAT (pretrained actigraphy transformer, CC BY 4.0 per its README): fine-tune on NHANES 2011-14 wrist
  accelerometry for HbA1c or prediabetes; control age and BMI. A hip-accelerometer benchmark found HbA1c R² 0.16.
- Insulin resistance from the watch (Jovanova 2026, MIT recipe, no saved model): HR and HRV plus BMI to HOMA-IR on
  AI-READI; needs AI-READI's wearable files, whose registered access is the owner's step (not asked yet: after
  the shortlist).
- Vascular age: AI-PPG Age (MIT, on the Hub) and kron-ppg-age (licence open).

Astra's ideas (outside adviser `gpt-6.2-astra` through Codex, public-only brief, 2026-12-09; datasets and links its
own, unverified until fetched), ranked by its judgment of value times chance on consumer devices:
1. walking bouts and cadence from the phone (WalkRec, 77 people);
2. photo-assisted meal logging, items to confirm (MyFoodRepo-273);
3. strength-workout set log from a watch (MM-Fit, TicWatch);
4. prolonged sitting and movement breaks from the phone (ExtraSensory);
5. a confidence flag on workout heart rate (GalaxyPPG, which we hold: 75 of 1,185 watch-PPG windows are off by more
   than 10 bpm, in 21 of 24 people, mostly running and jogging);
6. sleep onset and final wake from an Apple Watch (PhysioNet Sleep-Accel, against PSG);
7. a meal-log reminder from wrist eating gestures (WISDM, LG watch; ExtraSensory);
8. a personal finger-tapping trend on the phone (mPower, registered access).

The owner, 2026-12-09, widening the inputs: "Also as phone has audio, camera and other sensors take them into
account. Also take that we can combine stuff with strava or Samsung health import". Candidates to check: pulse from
a fingertip on the phone camera (HRV where the watch failed); fitness from Strava or Samsung Health workouts (VO2max
estimate, heart-rate recovery, training load, their trend; FitRec's Endomondo workouts to train on); voice and cough
models. The builder's Astra run on these (2026-12-09, 14 ideas; survey rows with `runs_on`, `runs_from_export`, 3fe2516):
rank two meals by likely 2 h glucose rise from a food photo and watch summaries (CGMacros, CC BY-NC-SA); a
diabetic-foot wound photo flagged for review (DFUC2021); which workouts lower glucose in youth with T1D (T1DEXIP,
Vivli); expected heart rate along a repeated run (FitRec/Endomondo); morning readiness from daily summaries
(PMData); commute modes (SHL); night breathing from bedside audio (HeAR); cough count (COUGHVID); wheeze (SMART-Ped);
voice steadiness (mPower); typing disruption (Mobile-Stress); mood from routine change (GLOBEM, weak); pulse and
low oxygen from face or fingertip video (MMPD, M3PD, UW).

Order taken (runner, 2026-12-09): Astra's 6, sleep onset and wake on an Apple Watch (Sleep-Accel fetched; epochs
in DREAMT's schema asked of the builder); 5, the heart-rate flag (motion features, job 6790692); the meal ranking by
2 h glucose rise (CGMacros, fetch asked); 7, the meal reminder (WISDM fetched); then PAT on NHANES and 3.

## RM13 — Heart rate from a fingertip on the phone camera

A member asked on 2026-12-11 for heart rate the way iCardiac-style apps measure it: a fingertip on the rear camera
with the flash on. The face-video version (ME-rPPG) stays the builder's. Runner's.

Scored on BUT PPG (`scripts/finger_hr_butppg.py`; RUN_LOG, RM13): a plain peak counter is within 5 bpm on 75 % of the
recordings a strict placement check accepts (13 % of them); a small CNN is worse.

1. On the Hub as https://huggingface.co/GlucoseDao/finger-heart-rate-camera (b34e5eb); passed GlucoPhone's emulator
   on 2026-12-11 with the reference recording and the reference video (Use a video); student task
   https://github.com/GlucoseDAO/glucowatch/issues/20. Waits on a release with the camera screen, then a real
   fingertip on a real phone.
2. A 30 s measurement against 10 s, and an outside test on other phones: M3PD (faculty-signed agreement).
3. (urgent, a member's phone fails) First real phone, a Samsung S22 (Calu, 2026-12-12): every app run says low quality.
   His clips are clean in light (red about 150 to 165, no saturation) and the pulse is visible (about 72 bpm). But slow
   waves of 3 to 4 s swing the red mean by 60 levels against a pulse of about 5, and no 10 s window passes the 0.7 gate
   (best 0.18). v2 shipped (2d703ae, Hub f7a0052): the steadiest 10 s window; his 47 s clip 0.14 -> 0.65 at 70.7 bpm;
   scale-free quality features did no better (RUN_LOG). Waits on his next app run (60 s, still) and glucowatch #27's
   exposure lock; open: whether the best of many windows passes more wrong rates (needs long labelled clips).
   The member's own count confirmed the rate (66 to 68 bpm read, 67 to 70 counted) at quality 0.56: the gate is too
   strict on that phone. Re-tune the quality score once about 10 paired camera and watch readings from two or three
   phones are in (glucowatch #20); until then the uncertain band shows them.
   `blocked:` the maintainer's go, asked 2026-12-11 in the research topic; default skip.

## RM16 — How old does my face look: facial age from a selfie

The maintainer asked on 2026-12-11 for facial aging clocks (RM14 and RM15 here name glucowatch's food items, so this
is RM16). Runner's.

Five Hub models and our own DINOv3 fine-tune scored on APPA-REAL's test split (RUN_LOG, RM16); MiVOLO v2 best (4.61
years, level with people). On the Hub as https://huggingface.co/GlucoseDao/face-age-mivolo (b0f8556; 117 MB ONNX,
4.63 years fed the app's way, CC BY-NC).

Round 2 done (RUN_LOG, round 2): our DINOv3 ConvNeXt-tiny fine-tune ties MiVOLO (APPA 4.68 the app's way, AgeDB
5.60 against 5.65) and moves less under a beauty filter; on the Hub as https://huggingface.co/GlucoseDao/face-age-dinov3
(38cbd2b; 111 MB, DINOv3 License).

1. Both models wait on the glucowatch builder's emulator check (MiVOLO asked 2026-12-12 early, DINOv3 at 10:00), then
   a student task.
2. Round 3 (unattended, after round 2): gluco-astra's plan aimed at the over-60s: B3FD (replacing raw IMDB-WIKI),
   AFAD and FairFace after the builder's overlap check; a second short pass on clean exact ages; a flip average.
   AgeDB stays the fresh confirmation set, APPA valid picks settings.
3. Also in round 3: V-JEPA 2 ViT-L (owner's idea; 300M, too big for the phone) frozen with a linear age head, to see whether it
   reads age better than MiVOLO and could teach the phone model. Methods and data from gluco-astra (asked) and the
   builder's data search.
4. Open: people over 60 are judged about 5 years young by every strong model. A fine-tune that fixes it would need
   more older faces (IMDB-WIKI's face crops, 336k, noisy ages) and a base-size backbone that still fits 128 MB.

## RM17 — Skin from a selfie

The owner asked on 2026-12-12 for photo models of other health signs, skin quality for one. Runner's, `waits until`
RM16's rounds are done. Fetch the 3,203-selfie cosmetic skin benchmark (Scientific Reports 16, 24546, 2026,
doi:10.1038/s41598-026-65514-4, CC BY 4.0; data location from its data-availability statement, headless browser if a
script is refused); score the Hub's skin models (glowlytics-skin-models, MIT; varun1505/face-characteristics; skin-type
classifiers) on it against guessing; the one that beats guessing on wrinkles or texture to ONNX for the photo input.

## RM8 — Glucose and the wrist together: BIG IDEAs

State: cases built (`bigideas-wrist-v1`, job 6778910, code `fb8d0aa`); the runs `unattended`, the runner's first research
item after its food queue. Owner: `builder` (the cases), `runner` (the runs).
Question: do wrist signals (Empatica E4: pulse 64 Hz, beat intervals, heart rate, skin conductance, temperature,
accelerometer) say anything about glucose that its own history does not, (a) for a 30 to 120 min forecast, (b) for
a rise after a logged meal? A different test from the forecasting repository's: denser signals, skin conductance and
beat intervals, which its data did not have. Data: BIG IDEAs glycemic-wearable 1.1.3, 16 people, about 10 days each,
Dexcom G6 and food logs; ODC-By (its `LICENSE.txt`, read 2026-12-09). Control: the same model without the wrist
features on the same origins, R.80 fed glucose only, and the last value; intervals by person (16 people make them
wide, and that is said). Person 015's food log (5 to 13 July 2020) does not overlap its Dexcom record (19 to 27
July) in the release, so 015 counts for (a) and not for (b).

## RM9 — HRV from a watch's pulse signal, against chest ECG: GalaxyPPG

State: windows built (`galaxyppg-hrv-v1`, job 6779296, code `9074e53`); the scoring `unattended`, the runner's.
Owner: `builder` (the beat-detection pipeline, an open library), `runner` (the scoring).
Question: does HRV (RMSSD, SDNN, over 1 to 5 min) from a Galaxy Watch5's 25 Hz green PPG agree with a Polar H10
chest ECG, at rest and in motion? It decides whether the suite can show HRV from a watch at all (the app reads no raw
PPG yet). Data: GalaxyPPG, 24 people aged 20 to 29, CC BY 4.0 (Zenodo 14635823), 442 MB. Control: the ECG's own
HRV as truth; the E4's 64 Hz pulse as a second wrist; the watch's own reported heart rate.

## RM10 — Sleep stages from the wrist: DREAMT

State: epochs built (`dreamt-epochs-v1`, job 6779396, code `11169e2`); the controls run and reported
(`dreamt-sleep-v1`, code `4480660`). Owner: `runner`, with `builder` for any survey model it wants wired in.
The one open model that fits, Oxford's `asleep`, runs outside code at load (a pickle, torch.hub); Anton allowed
it on 2026-12-10 ([desk #159](https://github.com/longevity-genie/desk/issues/159), "allow the outside code"), so
`scripts/rm10_asleep_score.py` runs it in an environment of its own and scores it on these epochs: `unattended`.
Its licence is Oxford's Academic Use Licence, not an open-source one. Anton, 2026-12-25: "I don't give a shit on
license just train on it and give metrics", so the licence holds nothing up here (D7); publishing anything built
on it is raised separately, when there is something to publish. Fitted on DREAMT it became the best sleep reader
here, ahead of our feature model on all three tasks and the most even of them between people (job 7030833, code
`ed0fd77`). Forty rounds were then tried and buy nothing (job 7031521), which also puts run-to-run
chance at about 0.03 kappa, well under the 0.08 the fitted model leads by. Open: whether any of this holds on a
Wear OS watch, which no dataset here answers.
Question: do the open sleep and actigraphy models of the survey beat a plain movement rule on laboratory sleep
stages from a wrist? Data: DREAMT 2.2.0 (37 GB on the cluster); its licence, read 2026-12-09, is the PhysioNet
Restricted Health Data License 1.5.0: research only, access never shared, no attempt to identify anyone; so it stays
on the cluster and only aggregates are reported. The release's beat intervals are forward-filled: no RMSSD. Control: the majority stage and an actigraphy rule (Cole-Kripke).

## RM11 — Heart rhythm from a watch: PulseWatch

State: segments built (`pulsewatch-segments-v3`, job 6779533, code `a77aaa1`); the runs `unattended`. Owner:
`runner`, with `builder` for any detector it wants wired in.
Question: does an open PPG atrial-fibrillation detector hold on Galaxy Watch PPG? Data: PulseWatch (538 GB, already
on the cluster; Samsung Gear S3 and Galaxy Watch 3, 50 Hz, 30 s segments, adjudicated NSR, AF and PAC/PVC labels, stroke
survivors over 50). Terms, read 2026-12-09 from kron-fm's `SOURCE.json`: shared by the authors on request, no data
licence in the folder (code MIT); so restricted: research only, never redistributed, aggregates only. Control: the detector's published numbers, quoted as not reproduced
here, and the majority class.

## RM18 — The other seven ONNX exports move to the checked exporter

State: `unattended`. Owner: `builder`.
`scripts/onnx_export.py` writes an ONNX file with the torch.export exporter and checks the written file against
the model before returning it; `scripts/finetune_food_encoder.py` uses it. These still call
`torch.onnx.export(..., dynamo=False)`, which is deprecated and warns from PyTorch 2.9:
`faceage_finetune.py`, `finger_hr_export.py`,
`gait_phone_fda.py`, `kronvit_distill.py`, `kronvit_latency.py`, `mmfit_watch_exercise.py` and
`rm12_activity_model.py`. The two exports inside `test_finger_hr_export.py` have moved: a test writes no
published file, so running the tests is the whole check.
Each move is only done when that model is exported again and its own scores come out as before, since the new
exporter gives opset 18 where these ask for 17: a model already published is re-exported with its card's runtime
line checked, not quietly. Do a model at a time, newest use first.
Opset 18 is no longer a risk in theory only: glucowatch's lead installed both face-age models, written at opset
18, in the phone app and ran them with no error from ONNX Runtime 1.28 (its job 7032585, emulator only, app
build `494d5d5`, 2026-12-25). So the exporter's opset is settled; what each move still has to show is that the
model's own scores come out as before.
The MiVOLO face-age export has moved (26 December): every score over the 1,978 test faces came out unchanged,
the worst single face differing by fifteen millionths of a year. Two lessons for the eight that remain. The
exporter can pin an axis that was asked to vary when the example has only one along it, so export from an
example of two; `onnx_export.export` now refuses such a file by name rather than leaving onnxruntime to report
a dimension mismatch. And a model already on the Hub is not replaced merely because the code that writes it
moved: the published MiVOLO file stays, since the app has been checked against that file and the new one scores
the same.
The DINOv2 food export has moved too (26 December): on Nutrition5k's 60 test dishes all five mean errors agree
to five decimal places and the fitted heads are identical. Worth knowing for the rest: its worst single answer
moved by 5e-4, over the absolute tolerance, and passed on the relative one, which is why the exporter needs
both. Its model, food-photo-nutrition-dinov2, is one of the three the collection review cut, so this move keeps
the code current rather than a recommended model.
