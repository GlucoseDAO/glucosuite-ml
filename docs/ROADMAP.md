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
