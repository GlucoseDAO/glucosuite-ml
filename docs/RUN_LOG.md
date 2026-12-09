# Run log

One entry per run: inputs, code revision, job ids, result or failure and its cause. Newest first within each
section. Results live under the data folder the runner's notes name, never in git. Clock: the scheduler's (CET).

## Food: carbs from a photo (RM1; glucowatch's RM14 and RM15)

Three tests, 60 dishes each; the error is the mean absolute error over the dishes, in grams.

- **N5k**: Nutrition5k's test split, one cafeteria, overhead photos (`food/nutrition5k`). Carbs.
- **NV**: NutritionVerse-Real, 60 home-style dishes from other kitchens (`food/nutritionverse-real/test60`). Carbs.
- **FPB**: Food Portion Benchmark, 60 weighed multi-item test plates, seed 7 (`food/fpb/test60`). Plate grams, since
  only 2 of 60 plates get carbs from a table.

"Table" means the model lists items and grams and a food table does the arithmetic (`food_ingredients_table.py`).

### Controls carried from glucowatch (before the split, 2026-12-08)

Read from glucowatch's roadmap RM14/RM15 (`83d156d`) and its builder's handoff of 2026-12-09; run by
glucowatch/builder. Not re-run here. Job ids are from the job logs under the data folder where one was found;
the endpoints (Opus, Sonnet, Haiku, Codex) ran through `food_photo_eval.py` on the login node, no job. No interval
was computed for any of them: each is a point estimate on 60 dishes.

| Model | N5k carbs | NV carbs | FPB grams | Jobs |
|---|---|---|---|---|
| mean guess | 12.8 | 30.6 | 191 | - |
| Opus | 6.6 | 18.1 | not run | - |
| Sonnet | 7.0 | 19.2 | not run | - |
| Haiku | 8.7 | 22.1 | not run | - |
| Codex | 4.0 | 17.9 | 142 | - |
| Qwen3-VL 4B untuned, direct | 30.7 | - | 142 | 6768940 (NV) |
| Qwen3-VL 4B untuned, table | 6.8 (USDA 8.2) | 23.6 | 131 | 6767919, 6769139, 6772386 |
| 2B LoRA on N5k (`qwen3-vl-2b-lora`) | 3.7 (USDA 8.0) | 25 (rp 1.1, 54 of 60) | 220 | 6770575 train, 6770576, 6771169 |
| 2B LoRA on N5k + 165 NV dishes (`-mix`) | 3.8 | 15.3 with NV table | 198 | 6771328 train, 6771511 |
| calorie-lens (pinned) | 3.6 | 32.4 | 320 | - |
| boba-0.8b | 3.3 (54 dishes) | 27.4 | - | 6772315 |

Caveats as written there: the `-mix` model's 15.3 g on NV is a closed menu (all 41 NV test foods are in its training
dishes); boba's training split may hold N5k test dishes; Nutrition5k's official split leaks a few re-scanned plates.
Conclusion carried: the fine-tunes learn a menu, not portions; only FPB, with foods no model trained on, shows it.

### Runs of this seat

| Started | Run | Job | Code | State |
|---|---|---|---|---|
| 2026-12-09 00:07 | Food-R1 (Qwen3-VL 8B, 8 bits) on all three tests, direct and table, answers `food-r1` | 6778293 (glucowatch/builder's, handed over) | `builder` worktree | running |
| queued | 2B LoRA on N5k + 3,000 FPB photos, 16 test classes left out, run `qwen3-vl-2b-lora-fpb`, 2 epochs | 6778294 (handed over; afterany 6778293) | `21de07e` | pending |
| queued | that run answering N5k, NV and FPB, rp 1.1, answers `qwen3-vl-2b-ftfpb-rp1.1` | 6778495 `gml-run-fpb-answer` (afterok 6778294) | `21de07e` | pending |

## RM8: glucose and the wrist (BIG IDEAs)

Cases: `benchmark/bigideas-wrist-v1/` under the data folder (builder, code `fb8d0aa`, job 6778910): 16 people,
2,708 hourly origins after 24 h of record.

| Started | Run | Job | Code | State |
|---|---|---|---|---|
| 2026-12-09 01:20 | control: R.80 (`dce2aea1`) fed glucose only (insulin, carbs, heart rate missing) and the last value, on the given origins; `benchmark_heldout.py --targets` over the cases converted to its MetaboNet layout (`jobs/tmp/gml-run-bigideas-control.sh`) | 6779022 `gml-run-bigideas-control`, compute, 4 cores, 1.5 min | `cf7018f` | done |

Result (`results/bigideas-r80-control-v1/`, `intervals.txt`): 16 people, 2,646 to 2,691 origins by horizon, no
invalid output, no given origin unusable. Pooled MARD %, 95 % bootstrap interval over people (5,000 draws):

| Horizon | R.80 glucose only | last value | difference | R.80 better |
|---|---|---|---|---|
| 30 min | 7.28 [6.74, 7.87] | 8.88 [8.22, 9.62] | -1.60 [-1.89, -1.32] | 16 of 16 people |
| 60 min | 9.62 [9.02, 10.22] | 12.29 [11.33, 13.32] | -2.67 [-3.24, -2.16] | 16 of 16 |
| 90 min | 10.68 [9.84, 11.56] | 14.04 [12.67, 15.45] | -3.35 [-4.07, -2.65] | 16 of 16 |
| 120 min | 10.96 [10.19, 11.79] | 15.51 [14.04, 17.06] | -4.55 [-5.41, -3.77] | 16 of 16 |

This is the control the wrist features must beat. R.80 trained on people with type 1 diabetes; these are
non-diabetic and prediabetic, with no insulin, so the MARD is lower than on MetaboNet (flatter glucose). The
scorer's rows at 240 to 600 min are not a designed result: the cases carry truth to 120 min only, and those rows
read neighbouring origins' answers. Ignore them.

| Started | Run | Job | Code | State |
|---|---|---|---|---|
| 2026-12-09 01:50 | the control again with `--predictions` (`results/bigideas-r80-control-v2/`), then `rm8_wrist_arms.py`: LightGBM correcting R.80, leave one person out, arm `glucose` against `glucose+wrist` (`results/bigideas-wrist-arms-v1/`) | 6779198 failed: `--predictions` wrote minute-unit times polars refuses; fixed in 491e932. Rerun 6779295 | `2bef0ae`, then `491e932` | running |
