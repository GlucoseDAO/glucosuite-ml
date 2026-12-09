# Roadmap

Open work only, in order. Each item is a section `## RMn — name` with a line saying its state and its
owner. A done item leaves this file; `docs/CHANGELOG.md` says what landed.

The food items come from glucowatch's RM14 (carbs from ingredients and a food table) and RM15 (our own small
model), the benchmark and the survey from its builder's notes; handed over by glucowatch's builder on 2026-12-09.
The three food tests (Nutrition5k test split, NutritionVerse-Real 60 dishes, Food Portion Benchmark 60 plates,
seed 7) and every number so far are in `#glucowatch > carbs and food`.

## RM2 — One table of all three food tests, Food-R1 included

State: `urgent` (the job runs). Owner: `runner`, with `builder` for the scoring scripts.
Food-R1 (zy12123/Food-R1, Qwen3-VL 8B in 8 bits) runs on all three tests, direct and as an ingredient list
(job `food-r1`, submitted by glucowatch's builder). Then one table for the owner: Opus, Sonnet, Haiku, Codex,
the open models, ours, carbs on the first two tests and plate grams on the third, with intervals. Opus, Sonnet
and Haiku have not run on the third test: held by glucowatch's lead for the account's weekly window.

## RM3 — The 2B fine-tune with Food Portion Benchmark photos, scored on all three tests

State: `unattended`, after RM2's job. Owner: `runner`.
Job `food-ft-fpb` (LoRA on Qwen3-VL 2B, Nutrition5k plus 3,000 FPB photos with the 16 test classes left out,
`food_finetune.py fpb`), then answers on the three tests with `--repetition-penalty 1.1`. Its point: whether
plates from elsewhere teach portions rather than a menu (so far our fine-tunes learn the menu: 3.7 g on
Nutrition5k, but 198 g plate error on FPB against 191 g for guessing the mean plate).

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
`docs/model-survey.json` and its page. The food numbers of RM2 and RM3 go into it once read; glucowatch's lead
collects the trainers' best models by data type (its RM9) and hands the list here.

## Research beyond food

The owner, 2026-12-09: "start research not only on food models but also and HRV, PPG and others". What we hold is
in `docs/model-survey.json`; the datasets below already lie on the cluster in kron-fm's data folder
(`kron-fm/data/input/ppg/`), read there in place, nothing of them committed. Known before starting: no run of the
forecasting repository gains from heart rate, steps, sleep or exercise (the maintainer's records, MetaboNet), and
kron-ppg-age reads a wrist worse than guessing the median (kron-fm's ppg-trainer; that model stays theirs).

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

State: epochs built (`dreamt-epochs-v1`, job 6779396, code `11169e2`); the runs `unattended`. Owner: `runner`, with
`builder` for any survey model it wants wired in. The one open model that fits, Oxford's `asleep`, runs outside
code at load (a pickle, torch.hub): `blocked: desk #159`, default skip, its published numbers quoted.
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
