# Run log

One entry per run: inputs, code revision, job ids, result or failure and its cause. Newest first within each
section. Results live under the data folder the runner's notes name, never in git. Clock: the scheduler's (CET).

## Food: carbs from a photo (RM1; glucowatch's RM14 and RM15)

### Qwen3-VL 32B in 4 bits on three borrowed 2080 Ti cards (builder, 2026-12-30; Anton's 655872437)

An open model we can run on our own cards finally reads a dish's carbohydrates better than guessing, and it reads
them about as well as the best hosted models we pay for. Qwen3-VL 32B, quantized to 4 bits and spread over three
2080 Ti cards of gpu4, misses by 8.6 g of carbohydrate on average over Nutrition5k's 60 test dishes. The control,
answering every photo with the typical dish of that test, misses by 12.8 g.

| Model | Carbohydrate error, grams | Within 10 g |
|---|---|---|
| Qwen4-35B-A3B, hosted | 7.5 | 73 % |
| Muse Glimmer 1.5, hosted | 7.9 | 70 % |
| DeepSeek V4.1 Flash, hosted | 8.0 | 67 % |
| **Qwen3-VL 32B, 4 bits, our cards** | **8.6** | **63 %** |
| GLM-5.3-flash, hosted | 8.9 | 68 % |
| Always the typical dish (the control) | 12.8 | 0 % |
| Qwen3-VL 8B, 4 bits, our cards | 14.5 | 47 % |
| Qwen3-VL 4B, 4 bits, our cards | 30.7 | 33 % |

Paired over the same dishes, with 10,000 bootstrap draws and seed 7, the 32B beats the control by 4.2 g, and the
range that holds the true gap runs from 1.6 to 6.8 g, so the gap is real. It beats its own 8B twin by 6.0 g, from
2.5 to 10.2 g. Against the two best hosted models it cannot be told apart: the gap to Muse Glimmer is 0.7 g with
a range from 1.4 g better to 2.7 g worse, and the gap to Qwen4-35B is 1.1 g over a similar range. The 8B, scored
again here, still cannot be told apart from the control.

The run is job 7062672 on gpu4, 25 minutes in all: the weights load and quantize onto the three cards, then each
photo takes seven to nine seconds. The weights are 14 shards, 67 GB, downloaded first because the job script
forces a cache of its own. A first submission, job 7062667, was cancelled six minutes in: the script claimed one
card and the model needs three, so the load refused. The claim now takes as many cards as it is asked for, and
refuses when fewer are free rather than running on fewer.

Every estimator with a full set of answers was rescored, not only the model of the day, which is the lesson from
the Muse Glimmer correction of 29 December. Two older entries, calorie-lens at 3.6 g and codex at 4.0 g, sit above
every model here; they are not photo readers of the same kind and are not the comparison this run is about. The
models that answer with an ingredient list instead of carbohydrates, the fine-tuned small ones among them, are
scored by the ingredient pipeline and do not appear in this table.

What it means for the roadmap: the larger-open-model item does not close. The reason to keep going is that this
is the first model of ours, running on hardware we have, that matches what we pay for.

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
| 2026-12-09 00:07 | Food-R1 (Qwen3-VL 8B, 8 bits) on all three tests, direct and table, answers `food-r1` | 6778293 (glucowatch/builder's, handed over) | `21de07e` (`builder` worktree) | direct done; table failed: out of GPU memory on the third dish of each test, 07:10 |
| queued | 2B LoRA on N5k + 3,000 FPB photos, 16 test classes left out, run `qwen3-vl-2b-lora-fpb`, 2 epochs | 6778294 (handed over; afterany 6778293) | `21de07e` | done 08:28, 11,510 steps in 1 h 18 min, final loss 0.24 |
| queued | that run answering N5k, NV and FPB, rp 1.1, answers `qwen3-vl-2b-ftfpb-rp1.1` | 6778495 `gml-run-fpb-answer` (afterok 6778294) | `21de07e` | done 08:40, 60 of 60 answers on each test |
| queued | Food-R1 table again, 4 bits, `expandable_segments`, answers `food-r1-4bit` (`jobs/tmp/gml-run-foodr1-table.sh`) | 6782053 `gml-run-foodr1-table` (afterany 6778495) | main | done 09:44, 60 of 60 answers each test and way, no memory error; most not read by the parser |

Food-R1 direct (6778293): the photo step asked every photo in the N5k folder (2,816), not the 60 test dishes, so
it ran 7 h against an estimate of 2.5 h; only the 60 are scored. Carbs MAE in grams, 95 % bootstrap over dishes:
N5k 7.3 [4.6, 11.0], bias +4.6, 60 of 60 answers parsed; NV 21.6 [12.6, 35.8], bias -14.4, 57 of 60 parsed. FPB
plate grams 167.9 on 59 of 60 plates (`food_fpb_score.py`, which gave the earlier rows' 142.4, 131.1, 198.4,
220.3 and 319.9 again, so the numbers compare). Against the controls: no better than Opus on carbs (6.6, 18.1),
and on FPB under the mean guess (190.7) but behind Codex (142.4) and the untuned 4B table (131.1). The 8-bit
table step held 10.5 of 10.6 GB and stopped on the third dish; it runs again at 4 bits as its own answers.

### The three tests in one table (RM2)

`scripts/food_summary_table.py --food DIR` (written to `summary_table.csv` in the food folder), 2026-12-09 09:00.
Mean absolute error, 95 % percentile bootstrap over the dishes (2,000 draws); a count where answers are missing or
did not parse. Table rows price the listed foods with Nutrition5k's table plus the NutritionVerse one, as the
earlier rows were scored; every earlier number is reproduced (the test checks them against the two scorers).

| Model | N5k carbs g | NV carbs g | FPB plate g |
|---|---|---|---|
| mean guess | 12.8 [10.7, 15.0] | 30.6 [22.4, 42.2] | 190.7 [154.3, 231.8] |
| Opus | 6.6 [4.7, 8.6] | 18.1 [10.2, 31.1] | not run |
| Sonnet | 7.0 [5.5, 8.7] | 19.2 [11.2, 32.2] | not run |
| Haiku | 8.7 [6.7, 11.0] | 22.1 [13.6, 35.2] | not run |
| Codex | 4.0 [3.0, 5.1] | 17.9 [10.2, 30.9] | 142.4 [107.5, 180.3] |
| Food-R1 8B, 8 bits, direct | 7.3 [4.4, 10.8] | 21.6 [12.8, 35.0] (57 of 60) | 167.9 [127.6, 213.7] (59 of 60) |
| Qwen3-VL 4B, direct | 30.7 [22.8, 39.5] | 42.8 [32.0, 56.9] | 141.9 [103.9, 182.5] |
| Qwen3-VL 4B, table | 6.8 [5.1, 8.9] | 23.6 [15.2, 36.9] | 131.1 [95.0, 170.1] |
| 2B LoRA on N5k | 3.7 [2.5, 5.1] | 24.7 [14.6, 40.1] (54 of 60) | 220.3 [182.5, 264.8] (59 of 60) |
| 2B LoRA on N5k + NV | 3.8 [2.6, 5.3] | 15.3 [8.5, 23.7] | 198.4 [160.1, 239.6] |
| 2B LoRA on N5k + FPB | 4.2 [2.7, 5.9] | 21.6 [12.9, 35.4] | 147.1 [122.8, 178.3] |
| calorie-lens | 3.6 [2.3, 5.1] | 32.4 [22.8, 45.3] | 319.9 [263.5, 381.5] |
| boba-0.8b, table | 3.3 [1.5, 5.6] (54 of 60) | 27.4 [15.6, 46.3] (39 of 60) | not run |

How to read it: the NV intervals are wide (a few large dishes), so most NV rows do not differ from each other; the
N5k-trained rows learn that cafeteria's menu (3.6 to 4.2 g) and lose it on NV; on FPB, with foods no model trained
on, the lowest errors are the untuned 4B (131 table, 142 direct), Codex (142) and the FPB-trained 2B (147); of
these only the last was compared with the mean guess on paired plates (below). Opus, Sonnet and Haiku have not
run on FPB.

Food-R1's table (6782053, 4 bits) is read since the builder's reader fix (`0fdc86d`; before it a stray `}` after
the JSON lost most answers): N5k 5.7 [4.1, 7.6] on 54 dishes, NV 29.3 [18.2, 44.6] on 50, FPB 120.4 [79.1, 172.1] on
52 plates. The fix moved one earlier row, boba's N5k, from 3.3 on 54 dishes to 3.8 [2.0, 6.4] on 56. Paired on its 52
FPB plates (5,000 draws), Food-R1's table minus: the mean guess -72.3 [-102.2, -42.7]; the 4B table -1.8 [-25.1,
+20.9]; Codex -11.5 [-39.8, +16.7]; the FPB-trained 2B -28.0 [-76.5, +24.4]. It ranks plates well (Spearman 0.77)
but lists too little (bias -72 g). Verdict: Food-R1 8B lists portions as well as the untuned 4B and Codex; no gain
over them shown, and its carbs on N5k and NV are no better than Opus.

### Open models on OpenRouter (Anton's ask, 2026-12-09)

Run by the adoption session glucosuite-ml-e0 on Anton's word (`4130679`): `food_photo_eval.py` estimators
`or:<model id>`, the same prompt and parsing as the endpoints; answers `answers/<dish>.or_<model>.txt` with a USAGE
line; run folders `food/openrouter/{n5k,nv,fpb}`. 744 calls, about 4 USD (Kimi 3.39, DeepSeek 0.50, GLM 0.04,
Qwen 0.04). Logged here by the runner, 2026-12-10; the table rebuilt with `food_summary_table.py`:

| Model | N5k carbs g | NV carbs g | FPB plate g |
|---|---|---|---|
| mean guess | 12.8 [10.7, 15.0] | 30.6 [22.4, 42.2] | 190.7 [154.3, 231.8] |
| Opus | 6.6 [4.7, 8.6] | 18.1 [10.2, 31.1] | not run |
| Sonnet | 7.0 [5.5, 8.7] | 19.2 [11.2, 32.2] | not run |
| Haiku | 8.7 [6.7, 11.0] | 22.1 [13.6, 35.2] | not run |
| Codex | 4.0 [3.0, 5.1] | 17.9 [10.2, 30.9] | 142.4 [107.5, 180.3] |
| Food-R1 8B, 8 bits, direct | 7.3 [4.4, 10.8] | 21.6 [12.8, 35.0] (57 of 60) | 167.9 [127.6, 213.7] (59 of 60) |
| Qwen3-VL 4B, direct | 30.7 [22.8, 39.5] | 42.8 [32.0, 56.9] | 141.9 [103.9, 182.5] |
| Qwen3-VL 4B, table | 6.8 [5.1, 8.9] | 23.6 [15.2, 36.9] | 131.1 [95.0, 170.1] |
| 2B LoRA on N5k | 3.7 [2.5, 5.1] | 24.7 [14.6, 40.1] (54 of 60) | 220.3 [182.5, 264.8] (59 of 60) |
| 2B LoRA on N5k + NV | 3.8 [2.6, 5.3] | 15.3 [8.5, 23.7] | 198.4 [160.1, 239.6] |
| 2B LoRA on N5k + FPB | 4.2 [2.7, 5.9] | 21.6 [12.9, 35.4] | 147.1 [122.8, 178.3] |
| calorie-lens | 3.6 [2.3, 5.1] | 32.4 [22.8, 45.3] | 319.9 [263.5, 381.5] |
| boba-0.8b, table | 3.8 [2.0, 6.4] (56 of 60) | 27.4 [15.6, 46.3] (39 of 60) | not run |
| Food-R1 8B, 4 bits, table | 5.7 [4.1, 7.6] (54 of 60) | 29.3 [18.2, 44.6] (50 of 60) | 120.4 [79.1, 172.1] (52 of 60) |
| Kimi K3.1 Pro (OpenRouter) | 13.3 [10.5, 16.3] | 23.7 [15.5, 37.1] | 112.9 [89.1, 137.7] |
| DeepSeek V4.1 Flash (OpenRouter) | 8.0 [6.2, 10.3] | 21.8 [13.3, 35.1] (59 of 60) | 130.0 [100.2, 161.1] |
| GLM-5.3 Flash (OpenRouter) | 8.9 [6.6, 11.5] | 21.7 [13.2, 35.4] | 133.7 [105.8, 162.3] |
| Qwen4-35B-A3B (OpenRouter) | 7.5 [5.8, 9.4] | 20.9 [13.0, 33.2] | 143.6 [109.3, 180.5] |

Reading: on N5k and NV the open models sit with Opus and Haiku (7.5 to 13.3 g; 20.9 to 23.7 g), none near Codex
(4.0, 17.9). On FPB, foods no model trained on, Kimi K3.1 Pro has the lowest point error of any model, 112.9 g
[89.1, 137.7], with Food-R1's table 120.4 and the untuned 4B table 131.1 next. Paired on the same plates (5,000
draws), Kimi minus: Codex -29.4 [-56.6, -4.2], the FPB-trained 2B -34.2 [-69.8, -2.7], the mean guess -77.8 [-118.6,
-39.4]; the untuned 4B table -18.2 [-49.1, +9.8] and Food-R1's table -19.4 [-53.9, +9.4] (52 plates), no difference
shown. So on unseen plates an open model beats Codex on weight; it does not beat the open 4B listing ingredients.
N5k mass MAE: Kimi 89.0, DeepSeek 55.0, GLM 76.6, Qwen 56.5 (Codex 39.0, Opus 56.0).

Does a model's stated confidence tell which answer is right? (Anton's question; run by glucosuite-ml-e0,
`7b3a1a7`, about 0.6 USD.) Qwen4-35B-A3B and DeepSeek V4.1 Flash asked again on the three tests for an 80 % range
and a confidence (`orc:`, answers `<dish>.orc_<model>.txt`; logs `food/openrouter/{n5k,nv,fpb}/conf.log`; the
analysis script kept at `food/openrouter/analysis/conf_an.py` in the data folder). Spearman of stated confidence
against error, Qwen / DeepSeek: N5k -0.01 / -0.07, NV -0.09 / +0.06, FPB -0.18 / -0.39 (relative error, Qwen on FPB:
-0.53). The 80 % ranges held the truth 35 / 63 % (N5k), 38 / 32 % (NV), 37 / 35 % (FPB). Range width against relative
error +0.22 to +0.47. Picking each dish's answer by the more confident model: N5k 8.9 g against 6.8 for the average,
NV 21.4 against 22.2, FPB 133.1 against 132.8. Reading: stated confidence carries little (only on FPB, weakly), the
ranges are far too narrow (35 % where 80 % was claimed), and choosing by confidence does no better than averaging.
Asking for confidence alone moved Qwen's carbs MAE (N5k 7.5 to 6.6, NV 20.9 to 25.0): the wording of a prompt shifts
a model by a few grams. No intervals over dishes were computed.

### Frozen image encoders with small heads (RM13; Anton's JEPA question)

The builder's heads (`c8d4028`): DINOv2-base, SigLIP2-base and I-JEPA-H embeddings of the photos, ridge heads per
target, trained either on Nutrition5k alone (`n5k`) or on Nutrition5k plus NutritionVerse and FPB training photos
(`all`; the test dishes and FPB's 16 test classes left out). Scored by the runner with `rm13_heads_score.py` on the
food table's own dishes (checked: same dishes, same truths), 2026-12-10; paired against Codex, the untuned 4B's
table and Kimi K3.1 Pro (head minus control; below zero the head is better). MAE, 95 % bootstrap over dishes:

| Test, measure | Pool | DINOv2 | SigLIP2 | I-JEPA | best head against Codex |
|---|---|---|---|---|---|
| N5k carbs g | n5k | 5.8 [4.5, 7.1] | 6.1 [4.9, 7.6] | 8.3 [6.6, 9.9] | +1.7 [+0.3, +3.3] |
| N5k carbs g | all | 9.6 | 10.9 | 11.3 | +5.6 [+3.5, +7.6] |
| NV carbs g | n5k | 32.6 | 29.3 | 30.5 | +11.3 [+7.0, +15.8] |
| NV carbs g | all | 20.6 [15.6, 26.1] | 27.3 | 35.4 | +2.7 [-10.2, +12.3] |
| FPB plate g | n5k | 260.6 | 226.6 | 172.2 | +29.8 [+3.3, +55.7] |
| FPB plate g | all | 155.6 | 114.2 [92.5, 137.8] | 166.8 | -28.1 [-71.5, +12.4] |

Against the others, the best head of each row: N5k (n5k pool) level with the 4B table (DINOv2 -1.1 [-3.4, +1.1]) and
better than Kimi (-7.6); FPB (all pool, SigLIP2) level with Kimi (+1.3 [-23.7, +26.5]) and the 4B table (-16.9
[-62.6, +24.7]). Reading: a head on a frozen encoder learns the source it is trained on. Trained on Nutrition5k it
is close to Codex there and no better than the mean guess on other kitchens (NV 29 to 33 g against 30.6; FPB worse
than guessing). Trained with photos from the other two sources it comes level with the best VLMs on them, never past
Codex. The same pattern as our fine-tunes (RM3). What it adds is size: an 86M-parameter encoder and a ridge head
could run on a phone, where a VLM cannot; mass, kcal, protein and fat come out too (in `results/` beside it).
Composition (DINOv2, n5k): ingredient precision 0.69, recall 0.53 over 133 modelled ingredients, 11.9 g error on the
matched ones; carbs summed from the predicted parts 9.6 to 11.7 g, worse than predicting carbs directly.

DINOv3 ViT-B/16 (the builder's heads, timm's copy of the weights, job 6795486; scored the same way, 2026-12-10):
N5k carbs 6.3 [5.1, 7.7] (n5k pool), NV carbs 20.8 [16.3, 25.7] (all), FPB plate 140.6 [114.7, 171.3] (all); against
DINOv2-B 5.8, 20.6, 155.6 and SigLIP2's 114.2 on FPB. Paired against Codex: N5k +2.3 [+1.2, +3.5], NV +2.8 [-10.1, +12.0],
FPB -1.8 [-48.1, +45.8]. No step up from DINOv2 at base size.

PE-Core-L/14 (Meta Perception Encoder, 2025, Apache-2.0; job 6795548): N5k carbs 6.4 [5.0, 8.1] (n5k), NV carbs
19.0 [14.7, 23.7] (all), the lowest NV head yet, level with Codex (+1.1 [-11.8, +10.9]) and Opus (18.1); FPB plate 133.7
[115.2, 154.6] (all), no difference from Codex (-8.7 [-46.2, +26.3]).

Platonic JEPA route (`rm13_platonic.py`, job 6795647, `5eacea9`, `results/food-platonic-dinov2-v1/`), the paper's
method as its authors apply it: DINOv2-B photo embeddings tied by one orthonormal map (Procrustes, fitted on the
training photos and their builder-written nutrition captions, `food-captions-v1`) to the Platonic JEPA BERT-L text
space; a test photo's nutrition is the mean of its 10 nearest training captions' labels. Controls on the same photos:
the 10 nearest training photos in DINOv2's own space (`image-knn`) and a ridge head (centred, not scaled, so a little
weaker than the builder's heads on FPB). MAE, 95 % bootstrap over dishes:

| Pool, test | Platonic | image-knn | ridge |
|---|---|---|---|
| n5k, N5k carbs | 7.4 [5.7, 9.1] | 5.9 [4.6, 7.4] | 5.6 [4.5, 6.8] |
| n5k, NV carbs | 29.6 | 26.7 | 26.8 |
| n5k, FPB plate | 240.5 | 227.4 | 260.5 |
| all, N5k carbs | 8.3 | 5.9 | 9.6 |
| all, NV carbs | 37.0 [24.5, 51.9] | 19.4 [13.7, 26.8] | 19.4 |
| all, FPB plate | 124.7 [99.6, 151.2] | 119.0 [96.9, 141.0] | 171.2 |

Alignment on the Nutrition5k test, mutual 10-NN between mapped photos and their own captions: 0.35, against chance
0.17. Reading: the photo and caption spaces do align (twice chance), but reading nutrition through the text side is
never better than the nearest photos in the image space itself, and worse on NutritionVerse (+17.6 g). The text JEPA was
trained on Wikipedia sentences and reads a caption's numbers poorly; the paper tied it to DINOv2-g, we to DINOv2-B.
Verdict: on our tests the Platonic route adds nothing over nearest-neighbour search in the photo space. A by-product:
nearest photos (`image-knn`) is a strong, simple head, the best FPB number among the heads (119.0 g) with no fitting.

Leave one dataset out (`rm13_leave_one_out.py`, job 6795697, `results/food-leave-one-out-v1.csv`; the owner's
question: does training help on a whole dataset never seen?). Ridge heads trained on the other sources, scored on every
dish of the held-out one (Nutrition5k 2,815 dishes, NutritionVerse 225, FPB 3,060 plates). MAE, 95 % bootstrap over dishes:

| Held out, target | DINOv2 | SigLIP2 | DINOv3 | training sources' mean | held-out set's own mean |
|---|---|---|---|---|---|
| Nutrition5k, mass g | 145.8 | 321.0 | 334.2 | 302.4 | 123.8 |
| NutritionVerse, mass g | 147.8 [120.8, 179.3] | 206.7 | 227.4 | 210.2 | 216.9 |
| FPB, mass g | 355.9 | 276.7 [267.5, 286.0] | 332.2 | 344.3 | 319.0 |
| Nutrition5k, carbs g (trained on NV only) | 83.0 | 61.3 | 97.0 | 50.3 | 12.8 |
| NutritionVerse, carbs g (trained on N5k only) | 49.1 | 48.8 | 45.8 | 50.1 | 56.6 |

Reading: on a whole dataset never seen, the heads mostly do no better than guessing the training sets' mean, and
carbs (only two sources carry them, so each is trained on one) are no better or worse. Mass carries in part: DINOv2 on
Nutrition5k and NutritionVerse, SigLIP2 on FPB, each beating the training mean clearly, but no encoder carries on all
three. Verdict: with three sources, a frozen-encoder head does not generalise to a new dataset; the five-source run
(with OmniFood8K and DFood-TJ, the builder's) and an end-to-end fine-tune are the next readings.

PE-Spatial-L/14 (job 6795550) and SigLIP2-SO400M (job 6795552), scored the same way: PE-Spatial's `all` head gives
the lowest FPB plate error of any head, 108.2 [88.8, 129.4] (against Codex -34.2 [-75.4, +6.7], no difference shown),
NV carbs 20.3, N5k carbs 7.6 (n5k pool). SigLIP2-SO400M trained on Nutrition5k alone carries further than the others
to NutritionVerse, 22.6 [13.8, 35.0] where the other n5k-pool heads sit at 26 to 33 g; N5k carbs 6.5; FPB 192.4 (all).

C-RADIOv4-SO400M (NVIDIA, 2026; job 6798475), scored the same way: the best head yet on both carbs tests, N5k 5.0
[4.0, 6.1] (n5k pool; against Codex +1.0 [-0.3, +2.3], no difference shown) and NV 18.4 [14.0, 22.9] (all; against Codex
+0.4 [-13.6, +10.3]); FPB 148.1 (all). Trained on Nutrition5k alone it still fails NV (32.0) and FPB (217.8). Leave one
dataset out for it, PE-Core and PE-Spatial: job 6798777.

Leave one dataset out for the newer encoders (job 6798777, `results/food-leave-one-out-v2.csv`), MAE on the whole
held-out set, against guessing the training sets' mean:

| Held out, target | C-RADIOv4 | PE-Core-L | PE-Spatial-L | training mean |
|---|---|---|---|---|
| Nutrition5k, mass g | 359.6 | 169.5 [164.2, 175.1] | 138.6 | 302.4 |
| NutritionVerse, mass g | 233.9 | 174.5 [144.6, 208.1] | 258.5 | 210.2 |
| FPB, mass g | 268.8 | 271.4 [262.0, 281.6] | 271.0 | 344.3 |
| Nutrition5k, carbs g | 46.9 | 45.2 [43.8, 46.6] | 63.8 | 50.3 |
| NutritionVerse, carbs g | 51.9 | 46.0 [35.0, 58.2] | 52.9 | 50.1 |

Reading: PE-Core-L is the one encoder that beats guessing on all five held-out readings, clearly on mass (by 35 to 133 g),
narrowly on carbs. C-RADIOv4, best inside the sources it trained on, fails on two of the five datasets it never saw.
Under the owner's rule (scored on datasets never seen), PE-Core-L is the encoder to build the published food model on
(Apache-2.0, it can ship); a model with seen-source numbers alone would have picked C-RADIOv4.

Learning curve (`rm13_heads_curve.py`, job 6795471, `results/food-heads-curve-v1.csv`): the `all` heads retrained
on 10, 25, 50 and 100 % of the training dishes of every source, three draws each below 100 %. MAE, mean of the draws:

| Encoder, test | 10 % | 25 % | 50 % | 100 % |
|---|---|---|---|---|
| DINOv2, N5k carbs g | 8.5 | 9.0 | 8.4 | 9.6 |
| DINOv2, NV carbs g | 35.6 | 26.6 | 25.5 | 20.6 |
| DINOv2, FPB plate g | 130.3 | 151.7 | 144.4 | 155.6 |
| SigLIP2, N5k carbs g | 11.2 | 10.9 | 11.2 | 10.9 |
| SigLIP2, NV carbs g | 35.9 | 29.5 | 29.8 | 27.3 |
| SigLIP2, FPB plate g | 108.2 | 124.5 | 119.0 | 114.2 |
| I-JEPA, N5k carbs g | 11.9 | 11.2 | 10.2 | 11.3 |
| I-JEPA, NV carbs g | 49.3 | 38.1 | 39.0 | 35.4 |
| I-JEPA, FPB plate g | 153.2 | 131.6 | 152.6 | 166.8 |

Reading: flat on N5k and FPB from a tenth of the data to all of it (the draws vary by more than the trend), and
falling only on NV, whose test is served by its own 160 dishes' photos (35.6 to 20.6 for DINOv2). So for a linear head
on a frozen encoder, more labelled photos of the kinds we hold buy little; what moved NV was adding photos of that
source. Pooling sources even costs on N5k (9.6 g pooled against 5.8 g from Nutrition5k alone). The limit is the head
and the frozen features, not the amount of data: the builder's next steps (MLP heads, fine-tuning the encoder end to
end) are the ones this curve points to, and new labelled data pays mainly where it brings a new kind of kitchen.

### RM3 verdict: the 2B trained with FPB photos

Paired on the same FPB plates (5,000 draws), plate-gram error of the FPB-trained 2B minus another's:

| Against | Difference g | Better on |
|---|---|---|
| mean guess | -43.6 [-86.1, -3.3] | 37 of 60 |
| 2B on N5k + NV | -51.2 [-92.1, -10.6] | 37 of 60 |
| 2B on N5k | -74.1 [-118.9, -29.6] | 42 of 59 |
| 4B untuned, table | +16.0 [-24.2, +56.5] | 23 of 60 |
| Codex | +4.8 [-34.5, +44.3] | 31 of 60 |

Training on FPB plates (test classes left out) brings the 2B from worse than guessing to level with Codex and the
untuned 4B; no difference from those two is shown. It ranks plates by weight less well than they do (Spearman
0.59, against 0.68 Codex, 0.84 the 4B table, 0.67 and 0.77 the earlier fine-tunes), so the gain is mostly the
plate size it learned, not a better reading of each plate. It names few test foods as the class file does (12 of
146 items matched), as expected with those classes left out. N5k stays at 4.2 g; on NV 26 of its 177 listed names
match no table food and count 0 g, so its 21.6 g there is not a fair carbs number. Verdict: plates from elsewhere
teach plate size; a gain in reading portions is not shown.

## RM8: glucose and the wrist (BIG IDEAs)

Cases: `benchmark/bigideas-wrist-v1/` under the data folder (builder, code `fb8d0aa`, job 6778910): 16 people,
2,708 hourly origins after 24 h of record.

| Started | Run | Job | Code | State |
|---|---|---|---|---|
| 2026-12-09 01:10 | control: R.80 (`dce2aea1`) fed glucose only (insulin, carbs, heart rate missing) and the last value, on the given origins; `benchmark_heldout.py --targets` over the cases converted to its MetaboNet layout (`jobs/tmp/gml-run-bigideas-control.sh`) | 6779022 `gml-run-bigideas-control`, compute, 4 cores, 1.5 min | `cf7018f` | done |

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
| 2026-12-09 01:22 | the control again with `--predictions` (`results/bigideas-r80-control-v2/`), then `rm8_wrist_arms.py`: LightGBM correcting R.80, leave one person out, arm `glucose` against `glucose+wrist` (`results/bigideas-wrist-arms-v1/`) | 6779198 failed: `--predictions` wrote minute-unit times polars refuses; fixed in 491e932. Rerun 6779295, 2 min | `2bef0ae`, then `491e932` | done |

Result of the arms (`results/bigideas-wrist-arms-v1/summary.csv`): MARD %, 16 people, leave one person out;
difference with a 95 % interval over people.

| Horizon | R.80 alone | arm glucose | arm glucose+wrist | wrist minus glucose | glucose arm minus R.80 |
|---|---|---|---|---|---|
| 30 min | 7.28 | 7.45 | 7.43 | -0.02 [-0.14, 0.10] | +0.17 [-0.04, 0.40] |
| 60 min | 9.62 | 10.25 | 10.35 | +0.10 [-0.09, 0.31] | +0.63 [0.40, 0.87] |
| 90 min | 10.68 | 11.82 | 11.89 | +0.07 [-0.29, 0.47] | +1.14 [0.72, 1.59] |
| 120 min | 10.96 | 12.29 | 12.35 | +0.06 [-0.26, 0.37] | +1.33 [0.92, 1.75] |

The wrist adds nothing measurable: every interval spans zero, and no gain larger than about 0.3 MARD points
fits the data. But the correction layer itself makes R.80 worse by 0.6 to 1.3 points from 60 min on (fitted on
15 people each time, it learns noise), so this design could hide a small wrist gain under its own loss. The
design is the builder's to change (a stronger shrinkage of the correction, or the wrist arm against R.80 alone);
until then the reading is "no gain shown", not "no gain".

| Started | Run | Job | Code | State |
|---|---|---|---|---|
| 2026-12-09 01:33 | the arms again with `--model gbm-shrunk` and `--model ridge` (settings fixed in the script before any rescoring), on the same R.80 predictions; `results/bigideas-wrist-arms-<model>-v1/` | 6779342 `gml-run-bigideas-arms2`, 6 s | `348259e` | done |

Result of the shrunk and ridge corrections (MARD %; differences with 95 % intervals over people):

| Horizon | R.80 | shrunk: glucose arm minus R.80 | shrunk: wrist minus glucose | ridge: glucose arm minus R.80 | ridge: wrist minus glucose |
|---|---|---|---|---|---|
| 30 min | 7.28 | -0.05 [-0.21, 0.12] | +0.01 [-0.01, 0.03] | +0.14 [-0.03, 0.31] | +0.07 [0.03, 0.13] |
| 60 min | 9.62 | +0.31 [0.14, 0.48] | +0.00 [-0.04, 0.04] | +0.47 [0.30, 0.64] | +0.08 [-0.02, 0.18] |
| 90 min | 10.68 | +0.68 [0.42, 0.94] | +0.05 [0.00, 0.10] | +0.71 [0.50, 0.93] | +0.10 [-0.04, 0.23] |
| 120 min | 10.96 | +0.90 [0.64, 1.17] | -0.10 [-0.20, -0.01] | +0.87 [0.59, 1.15] | +0.04 [-0.13, 0.24] |

**Verdict on RM8 (runner, 2026-12-09):** no wrist gain shown. Only at 30 min does a correction keep R.80's level
(the shrunk one), and there the wrist adds nothing, within +-0.03 points. From 60 min on every correction loses
0.3 to 1.3 points to R.80 alone, so a gain smaller than that loss cannot be seen; the one interval below zero
(shrunk, 120 min, -0.10) is one of 16 comparisons and sits inside an arm 0.9 points worse than R.80. Three
correction models were tried, fixed before scoring; no fourth is tuned on this test.

## RM9: HRV from the wrist against chest ECG (GalaxyPPG)

Windows: `benchmark/galaxyppg-hrv-v1/` (builder, code `9074e53`, job 6779296): 24 people, 1,044 windows of 60 s,
47 of 300 s; the Polar H10 chest ECG is the reference.

| Started | Run | Job | Code | State |
|---|---|---|---|---|
| 2026-12-09 01:30 | `rm9_hrv_score.py`: each source against the chest, same window; bias, MAE with 95 % bootstrap interval over people, limits of agreement, and a null (pairing shuffled within person) | login node, `nice`, seconds | `7cb5968` | done |

Result, 60 s windows (`results/galaxyppg-hrv-agreement-v1/agreement.csv`). Still = every session but walking,
jogging and running. Yield = the share of the chest's valid windows the source also answers.

| Source, still | Yield | HR MAE bpm | RMSSD bias / MAE ms | RMSSD null MAE | SDNN MAE ms | SDNN null MAE |
|---|---|---|---|---|---|---|
| E4 beat intervals | 0.7 | 0.7 [0.5, 0.8] | +6.3 / 7.4 [6.3, 8.6] | 11.2 | 4.5 [3.9, 5.1] | 16.8 |
| watch PPG, our beats (25 Hz) | 0.7 | 2.2 [1.9, 2.7] | +43.3 / 43.8 [34.2, 54.8] | 46.0 | 27.8 [21.6, 34.9] | 35.9 |
| watch's own intervals | 0.1 | 6.5 [5.1, 8.3] | +19.0 / 20.6 [17.2, 23.8] | 21.1 | 21.3 [17.4, 25.4] | 26.6 |

In motion: the E4 answers 1 window; our watch beats answer half, with heart rate 50 bpm low (MAE 52.4) and RMSSD
off by 121 ms; the watch's own intervals answer 9. What it shows, at rest: heart rate from the watch's PPG is close
(2.2 bpm); HRV from it is not: its RMSSD error is at the null's (43.8 against 46.0 ms), so window to window it
carries nothing of the chest's RMSSD, and it reads about 43 ms high, as beat jitter would at 25 Hz (40 ms per
sample). The E4's 64 Hz intervals do track the chest's at rest (RMSSD MAE 7.4 against a null of 11.2; SDNN 4.5
against 16.8). Not checked: whether a finer beat detector (interpolated peaks) closes the gap; that is the builder's
pipeline. 300 s windows (47) are too few to read.

Rescored on `galaxyppg-hrv-v2` (builder, code `b65c5ff`, job 6779331; `results/galaxyppg-hrv-agreement-v2/`). Two
PPG sources there: `watch_ppg`, now timed at each run's measured sample period, and `watch_ppg_slope`, beats at the
steepest rise between samples. At rest, 60 s:

| Source | Windows | HR MAE bpm | RMSSD bias / MAE ms | RMSSD null | SDNN MAE ms | SDNN null |
|---|---|---|---|---|---|---|
| watch_ppg | 629 | 1.9 [1.5, 2.3] | +44.1 / 44.4 [33.6, 56.1] | 46.7 | 26.8 [19.9, 34.7] | 36.9 |
| watch_ppg_slope | 535 | 1.5 [1.2, 1.8] | +44.0 / 44.1 [34.8, 54.7] | 45.5 | 23.1 [17.1, 30.0] | 31.3 |

The steepest-rise timing gives slightly better heart rate and does not close the HRV gap: RMSSD from the 25 Hz
PPG stays at the null, about 44 ms high.

**Verdict on RM9 (runner, 2026-12-09):** at rest the Galaxy Watch5's 25 Hz PPG gives heart rate (1.5 to 1.9 bpm
from the chest) and not HRV: with two beat timings fixed in advance, RMSSD from it is no closer to the chest than
the same person's other windows are (44 ms against a null of 46), reading about 44 ms high. The E4's 64 Hz
intervals do track the chest at rest (RMSSD 7.4 ms against 11.2). In motion no wrist source gives either. The
builder stops tuning the pipeline on this test (a third timing picked by score would be a fork).
Scope (2026-12-09, after the owner's question): this is HRV recomputed from the raw 25 Hz export over 60 s. The
HRV a watch's firmware reports (sampled faster, averaged over minutes, mostly at night) was not tested here, and
nothing here speaks against it.

## RM10: sleep stages from the wrist (DREAMT)

Epochs: `benchmark/dreamt-epochs-v1/` (builder, code `11169e2`, job 6779396): 100 people, 80,247 epochs of 30 s.
Sleep-clinic patients, many with apnea: every number here is for them. PhysioNet Restricted licence: aggregates only.

| Started | Run | Job | Code | State |
|---|---|---|---|---|
| 2026-12-09 02:05 | `rm10_sleep_score.py` (with its tests on the real epochs first): majority, Cole-Kripke (scale fitted on the training people), LightGBM on wrist features; 5 folds grouped by person; tasks 2, 3, 4 classes | 6779586 `gml-run-dreamt-sleep`, 1 min, 6 tests passed | `4480660` | done |

Note: a first try ran the scorer's real-data test on the login node, where LightGBM took 5 cores for 18 min; it was
stopped and the test moved into the job.

Result (`results/dreamt-sleep-v1/summary.csv`): mean over 100 people, 95 % bootstrap interval over people.

| Task | Method | Accuracy | Cohen's kappa | Macro F1 |
|---|---|---|---|---|
| sleep / wake | majority | 0.748 [0.713, 0.782] | 0 | 0.421 |
| sleep / wake | Cole-Kripke | 0.798 [0.766, 0.825] | 0.321 [0.284, 0.359] | 0.632 [0.605, 0.658] |
| sleep / wake | features | 0.807 [0.781, 0.832] | 0.414 [0.377, 0.451] | 0.690 [0.666, 0.713] |
| wake / NREM / REM | majority | 0.644 [0.614, 0.672] | 0 | 0.273 |
| wake / NREM / REM | features | 0.700 [0.678, 0.720] | 0.298 [0.267, 0.330] | 0.491 [0.470, 0.513] |
| wake / light / deep / REM | majority | 0.611 [0.583, 0.638] | 0 | 0.227 |
| wake / light / deep / REM | features | 0.666 [0.644, 0.687] | 0.273 [0.242, 0.303] | 0.420 [0.398, 0.442] |

Paired, sleep/wake, features minus Cole-Kripke: kappa +0.093 [0.066, 0.120], better in 81 of 100 people; accuracy
+0.010 [0.000, 0.019]. So wrist heart rate, skin conductance and temperature add to movement for telling wake from
sleep, but only modestly (kappa 0.41, "moderate"), and staging beyond sleep/wake is weak (kappa 0.27 to 0.30). These are
the controls and a plain reference; the roadmap's question, whether the survey's open sleep models beat the movement
rule, waits on one wired in (builder's, on request). The test's polars deprecation (`is_in` with a Series) fixed in the
next commit.

### Oxford's `asleep` on DREAMT, run as published (2026-12-25)

**The open model lands between our two controls: it agrees with the sleep lab better than the old movement rule
and gets slightly fewer epochs right.** Anton allowed the outside code on 2026-12-10
([desk #159](https://github.com/longevity-genie/desk/issues/159)); it had stayed skipped until now. Run with
`scripts/rm10_asleep_score.py` (code `a58e4ac`), `asleep` 0.5.1 in a virtual environment of its own, on all 100
people of `dreamt-epochs-v1`, jobs 7029882, 7029972 and 7029999, about five minutes a task of ten people.
Results in `results/dreamt-asleep-v1/`.

Mean over 100 people, 95 % bootstrap interval over people. The control is our own run of 2026-12-09 above
(`dreamt-sleep-v1`, code `4480660`): the same epochs, the same people, the same measures.

| Task | Method | Epochs right | Kappa |
|---|---|---|---|
| sleep / wake | majority | 0.748 | 0 |
| sleep / wake | Cole-Kripke | 0.798 [0.766, 0.825] | 0.321 [0.284, 0.359] |
| sleep / wake | `asleep`, as published | 0.772 [0.738, 0.803] | 0.392 [0.342, 0.439] |
| sleep / wake | features (LightGBM) | 0.807 [0.781, 0.832] | 0.414 [0.377, 0.451] |
| wake / NREM / REM | majority | 0.644 | 0 |
| wake / NREM / REM | `asleep`, as published | 0.633 [0.605, 0.660] | 0.279 [0.237, 0.319] |
| wake / NREM / REM | features (LightGBM) | 0.700 [0.678, 0.720] | 0.298 [0.267, 0.328] |

Person by person, against `asleep` on the same nights (`scripts/sleep_paired_compare.py`, `paired.csv`; a
positive number means the control came out ahead, and the interval is the bootstrap over people):

| Task | Control | Epochs right | Kappa | Ahead in |
|---|---|---|---|---|
| sleep / wake | Cole-Kripke | +0.025 [-0.002, +0.054] | -0.071 [-0.119, -0.023] | 35 of 100 |
| sleep / wake | features | +0.035 [+0.010, +0.061] | +0.022 [-0.021, +0.065] | 52 of 100 |
| wake / NREM / REM | features | +0.066 [+0.039, +0.095] | +0.018 [-0.021, +0.059] | 51 of 100 |

So our own small model on wrist features gets more epochs right than the published model, by 3 points on
sleep/wake and 7 on staging, while on agreement the two cannot be told apart. The movement rule is the mirror
image: more epochs right, worse agreement. All three are far above guessing the commonest stage on agreement,
and the published model is level with guessing on staging accuracy.

The pipeline works in two stages, and the first one carries the result: an activity model picks the parts of the
night that look like sleep, and everything outside them is wake whatever the stager says. Over 100 people that
first stage called a median 69 % of the night sleep (quartiles 52 % and 74 %), but two people under 10 % and
five under 25 %. The spread per person is wide: eleven people have a sleep/wake kappa below 0.1, and the worst is
-0.86. A model this uneven between people is not one to put in front of a user as it stands.

Faults found and fixed along the way, both in our code, not the pipeline's:

- `non_wear` is a third label the pipeline writes, and it means it declined to read that epoch. Four of ten
  array tasks stopped on it. Those epochs are now left out and counted (1,308 epochs over 4 of 100 people),
  since scoring them as wake would credit the model for a refusal.
- Two array tasks unpacked the same torch download into the shared home cache at the same moment and left each
  other a half-written folder, which killed S004 and S006. Torch now reads the weights each installation already
  holds. Both people then ran clean, which is the check on the diagnosis.

The whole run was then repeated to keep each person's windows for the fine-tune (job 7030610), and every number
above came out the same to the last digit. That was not the point of the rerun, but it is a free check that the
pipeline is deterministic and that our side of it does not drift.

Its licence is Oxford's Academic Use Licence. Anton, 2026-12-25: "I don't give a shit on license just train on
it and give metrics" (D7), so it was then fitted on DREAMT, below.

### SleepNet fitted on DREAMT (2026-12-25)

**Fitting the open model on our own wrist recordings makes it the best sleep reader we have: it beats our
feature model on all three tasks and is the most even of them between people.** Run with
`scripts/rm10_sleepnet_finetune.py` (code `ed0fd77`), job 7030833, one 2080 Ti, 1 h 12 min for five folds over
100 people. Results in `results/dreamt-sleepnet-v1/`.

Five folds grouped by person, 68 people fitted, 12 watched and 20 held back in each. The watched people choose
how many rounds to fit for, and are in neither the fitting nor the test, so that choice borrows nothing from
the people the numbers are read off; the rounds kept were 13, 16, 17, 19 and 19 of 20.

| Task | Method | Epochs right | Kappa |
|---|---|---|---|
| sleep / wake | Cole-Kripke | 0.798 | 0.321 |
| sleep / wake | `asleep`, as published | 0.772 | 0.392 |
| sleep / wake | features (LightGBM) | 0.807 | 0.414 |
| sleep / wake | SleepNet fitted here | 0.832 [0.809, 0.853] | 0.496 [0.449, 0.542] |
| wake / NREM / REM | `asleep`, as published | 0.633 | 0.279 |
| wake / NREM / REM | features (LightGBM) | 0.700 | 0.298 |
| wake / NREM / REM | SleepNet fitted here | 0.713 [0.692, 0.732] | 0.372 [0.335, 0.410] |
| wake / light / deep / REM | features (LightGBM) | 0.666 | 0.273 |
| wake / light / deep / REM | SleepNet fitted here | 0.682 [0.662, 0.701] | 0.342 [0.307, 0.379] |

Person by person against the feature model, the control, on the same nights (`paired.csv`; positive means the
fitted model came out ahead):

| Task | Epochs right | Kappa | Ahead in |
|---|---|---|---|
| sleep / wake | +0.025 [+0.004, +0.047] | +0.082 [+0.050, +0.114] | 67 of 100 |
| wake / NREM / REM | +0.013 [-0.010, +0.037] | +0.074 [+0.042, +0.108] | 68 of 100 |
| wake / light / deep / REM | +0.016 [-0.007, +0.039] | +0.069 [+0.037, +0.101] | 68 of 100 |

So the gain is in agreement rather than in raw epochs: on the two harder tasks the share of epochs it gets
right is not clearly better, while the agreement measures are, on every task, with the interval well above
zero. It also closed the unevenness that made the published model unusable. Sleep against wake, per person:

| Method | Median kappa | Worst person | People under 0.1 |
|---|---|---|---|
| Cole-Kripke | 0.311 | -0.01 | 14 of 100 |
| `asleep`, as published | 0.416 | -0.86 | 11 of 100 |
| features (LightGBM) | 0.437 | -0.02 | 6 of 100 |
| SleepNet fitted here | 0.509 | -0.01 | 4 of 100 |

What this does not settle:

- **More rounds buy nothing, and that is now tested** (job 7031521, 2 h 23 min, `dreamt-sleepnet-rounds40/`).
  Two of five folds had kept round 19 of 20, so the cap was raised to forty and the watched people were left to
  choose again. They chose 13, 15, 15, 21 and 23, and the held-back people scored the same: sleep/wake accuracy
  -0.005 [-0.014, +0.005] and kappa -0.007 [-0.027, +0.012] against the twenty-round run, every interval across
  every task crossing zero. Twenty rounds was already enough.
- **That rerun also measures the training chance the single fit leaves open.** The two runs differ only in the
  cap and in what the card does differently each time: the same seed did not reproduce the same rounds, so the
  fitting is not bit-exact (cuDNN). Person by person the two runs sit within about 0.01 of each other on
  accuracy and 0.03 on kappa, which is much smaller than the 0.08 kappa the fitted model is ahead of the
  feature model by. The headline survives training chance; it is still one fit a fold.
- **The published model was not re-scored under this run's cutting.** The fitted model reads an hour at a time
  and the published one read whole nights, so the two differ in context as well as in weights. The comparison
  that is clean is fitted against our feature model, which saw the same epochs.
- **The device is not one of ours.** DREAMT is an Empatica E4 on sleep-clinic patients, not a Wear OS watch on
  an ordinary night. This says the signal carries the stages and that fitting helps; it does not say what the
  app would get.

Its published numbers, not reproduced here, quoted from Yuan et al., npj Digital Medicine 2024 (doi 10.1038/s41746-024-01065-0;
read from the abstract, not checked against its tables): macro F1 0.75 +- 0.10 sleep/wake and 0.57 +- 0.11
wake/NREM/REM on 1,373 internal PSG nights; 0.67 +- 0.11 sleep/wake on 53 external nights. Ours on DREAMT: 0.69
and 0.49. Different people (a general cohort against sleep-clinic patients), different devices (wrist accelerometer
alone against the E4's four signals), and their F1 may be pooled differently: not comparable as a ranking.

## RM11: atrial fibrillation from a watch's PPG (PulseWatch)

Features: `benchmark/pulsewatch-features-v1/` (builder, code `0f86285`, job 6779554): beat irregularity per 30 s
segment of 50 Hz watch PPG; 106 subjects; AF in about 13 subjects, nearly all of their segments. Shared by the
authors on request, no data licence: aggregates only.

| Started | Run | Job | Code | State |
|---|---|---|---|---|
| 2026-12-09 02:22 | `rm11_af_score.py` (its tests first): never-AF, nRMSSD, Shannon entropy and turning-point ratio alone, LightGBM on all features; AF against the rest; 5 folds by subject; intervals over subjects | 6779741 `gml-run-pulsewatch-af`, 1 min, 5 tests passed | `eb0f7df` | done |

Result (`results/pulsewatch-af-v1/`): 158,029 segments with usable beats (coverage 93 % normal, 99 % AF, 97 %
PAC/PVC), 106 subjects, 24,267 AF segments in 34 subjects. AF against the rest; 95 % intervals over subjects.

| Method | AUROC | Sensitivity | Specificity | PAC/PVC called AF |
|---|---|---|---|---|
| never AF | 0.500 | 0 | 1 | 0 |
| turning-point ratio alone | 0.798 [0.762, 0.830] | 0.857 | 0.639 | 0.62 |
| nRMSSD alone | 0.843 [0.766, 0.899] | 0.940 | 0.668 | 0.91 |
| Shannon entropy alone | 0.944 [0.921, 0.963] | 0.926 [0.892, 0.965] | 0.842 [0.790, 0.882] | 0.24 |
| LightGBM, all features | 0.982 [0.973, 0.990] | 0.946 [0.913, 0.978] | 0.944 [0.923, 0.959] | 0.18 |

Null check, since AF sits in one trial's subjects (4xx: 23,951 of 24,267 AF segments) and a score could tell trials
apart rather than rhythms. Within each trial that has both classes, Shannon entropy alone, fitted on nothing, still
separates AF: AUROC 0.962 in trial 0xx (168 AF segments), 0.929 in 3xx (148), 0.902 in 4xx. Features that carry no
rhythm do not: usable share 0.506 and mean interval 0.406 over all. So beat irregularity carries AF on this watch.
The LightGBM's extra over Shannon may partly read trial differences (mean interval is 0.03 within 4xx, a fast rate in
AF), so Shannon's 0.944 is the safer number. PAC/PVC is as irregular as AF by RMSSD (91 % called AF by it) but not by
entropy (24 %), as the builder saw. Control not reproduced here: the authors' published numbers, from
their papers on the same 106 subjects (read from the abstracts, 2026-12-09; not the ICASSP paper, whose numbers
were not found): a multimodal deep model on PPG and motion, three classes (normal, AF, PAC/PVC), 97.31 % accuracy
on AF and 83 % sensitivity on PAC/PVC (medRxiv 10.1101/2024.12.03.24318445), and macro AUROC 96.22 % and 94.17 % on
two outside datasets, another watch and a fingertip sensor (IEEE TBME, 10.1109/TBME.2025.3613471). Not comparable
with ours as a number: three classes against two, their split and not ours, and outside data we do not hold.

## RM12: models that give a user value from watch or phone data

### Sleep onset and final wake (Astra's idea 6)

| Started | Run | Job | Code | State |
|---|---|---|---|---|
| 2026-12-09 18:40 | DREAMT (E4) epochs, onset and final wake: latency control, Cole-Kripke, features without hours (`jobs/tmp/gml-run-dreamt-bounds.sh`) | 6790735 `gml-run-dreamt-bounds`, compute, 4 cores, 28 s | `9f63d0c` | done; real-data test passed |
| 2026-12-09 19:15 | Sleep-Accel (Apple Watch, `sleep-accel-epochs-v1`, builder `1da2851`): RM10's stages and the bounds (`jobs/tmp/gml-run-sleepaccel.sh`) | 6790831 `gml-run-sleepaccel`, compute, 4 cores | `b9f2e62` | done |

Result (`results/dreamt-bounds-v1/`): 100 people, an onset found for all by every method. Mean absolute error in
minutes, 95 % bootstrap over people (median in brackets):

| Method | Onset | Final wake | Sleep time error | Sleep/wake kappa |
|---|---|---|---|---|
| latency (no wrist) | 16.1 [13.0, 19.5] (12.2) | 6.8 [2.3, 12.5] (0) | - | - |
| Cole-Kripke | 18.4 [14.1, 23.1] (9.5) | 6.5 [2.2, 12.4] (0) | +55.8 [42.8, 69.2] | 0.33 |
| features, no hours | 26.6 [18.5, 37.6] (12.8) | 9.8 [5.3, 15.8] (0.8) | +30.4 [17.6, 44.1] | 0.41 |

Paired against latency (wrist minus latency, 5,000 draws): onset Cole-Kripke +2.3 [-0.8, 5.8], features +10.6
[1.8, 21.8]; final wake Cole-Kripke -0.2 [-1.6, 0.9], features +3.0 [0.8, 5.2]. On DREAMT the E4 wrist does not
beat knowing the lab's protocol: no gain shown for onset, and the feature model is worse. Final wake cannot be
tested here: the records stop at or near the last sleep (the latency control is exact for 61 of 100 people), so a
lab night says nothing about waking. Sleep-Accel (Apple Watch) runs next, with the same caution; a home-recorded
night with a reference would be needed to test the times as a user lives them.

Apple Watch (Sleep-Accel, 31 healthy adults, one lab night each, PSG; `results/sleepaccel-sleep-v1/`,
`sleepaccel-bounds-v1/`). Stages, kappa by person, 95 % bootstrap over people:

| Task | Cole-Kripke | features | DREAMT's E4, features (RM10) |
|---|---|---|---|
| sleep / wake | 0.334 [0.272, 0.398] | 0.496 [0.432, 0.556] | 0.414 [0.377, 0.451] |
| wake / NREM / REM | - | 0.363 [0.309, 0.417] | 0.298 |
| wake / light / deep / REM | - | 0.327 [0.274, 0.383] | 0.273 |

Onset and final wake, minutes: latency (no wrist) 6.3 [4.1, 9.0] and 5.7 [1.3, 12.1]; Cole-Kripke 8.4 [5.4, 12.2]
and 5.5; features 8.5 [6.0, 11.3] and 6.5. Paired against latency, onset: Cole-Kripke +2.1 [0.3, 4.1], features +2.1
[0.5, 3.8]; final wake: no difference shown. Total sleep time: features +18.9 min [10.4, 28.0], Cole-Kripke +27.5.

Reading: the consumer watch stages sleep at least as well as the research band (sleep/wake kappa 0.50 here against
0.41 on DREAMT; the two differ in people too, healthy adults here, sleep-clinic patients there, so the gap is not the
device alone). For the two times a user sees, a lab night again favours the protocol: knowing the lab's latency
beats the watch by about 2 minutes, and final wake cannot be tested because the record ends at waking. Verdict:
sleep/wake staging from an Apple Watch works to kappa 0.5; onset and wake times are not testable on lab nights.

### Which meal raises glucose more (CGMacros; builder's pick 1)

| Started | Run | Job | Code | State |
|---|---|---|---|---|
| 2026-12-09 19:25 | `rm12_meal_rise.py` on `cgmacros-meals-v1` (builder `a150dc6`), Dexcom and Libre rise, new and known user, median, watch + profile, macros oracle (`jobs/tmp/gml-run-cgmacros-rise.sh`) | 6790843 `gml-run-cgmacros-rise`, compute, 4 cores, 16 s | `7698260` | done; real-data test passed |

Result (`results/cgmacros-rise-v1/`, Dexcom; `-libre-v1`): 44 people with 3 or more clean meals scored. Pairwise
concordance within a person (0.5 = a coin; the median guesses one value, so 0.5 exactly), 95 % bootstrap over people,
and the paired gain over the median:

| Setting | Method | Concordance | Gain | MAE mg/dL |
|---|---|---|---|---|
| new user | watch + profile | 0.565 [0.542, 0.588] | +0.065 [0.042, 0.088] | 33.5 (median 33.5) |
| new user | macros (oracle) | 0.659 [0.640, 0.678] | +0.159 [0.140, 0.178] | 31.0 |
| known user | watch + profile | 0.559 [0.530, 0.590] | +0.059 [0.030, 0.090] | 29.3 (median 29.6) |
| known user | macros (oracle) | 0.649 [0.621, 0.677] | +0.149 [0.121, 0.177] | 26.9 |

On Libre the same order: watch + profile 0.579 and 0.588, the oracle 0.677 and 0.660. Reading: even the meal's
true macros put two of a person's meals in the right order only about two times in three; that is the ceiling for
any photo reader built on macros. The watch and the time of day alone get a small, real part of it (+0.06, the
profile is constant within a person). Next: the photo itself (an image embedding) and the macros our food models
read from the photo, between these two rows.

| Started | Run | Job | Code | State |
|---|---|---|---|---|
| 2026-12-09 19:55 | Qwen3-VL 4B untuned lists ingredients on the 1,352 clean CGMacros meal photos (resized to 640 px on the long side, as the food tests were; `food/cgmacros/`), priced into carbs for `--estimates` (`jobs/tmp/gml-run-cgmacros-4b.sh`) | 6791033 `gml-run-cgmacros-4b`, one 2080 Ti, after the builder's embedding job 6790914 (one card at a time) | `3474ef9` | pending |

| Started | Run | Job | Code | State |
|---|---|---|---|---|
| 2026-12-09 20:10 | the same with the builder's photo embeddings (`cgmacros-photo-dinov2-base-v1`, DINOv2-base) | 6791066 | `27cf7bf` | done, superseded by the next |
| 2026-12-09 20:25 | again, each method scored on all meals and on free meals only (set meals marked: exact macros shared by 3 or more people; 833 of 1,352) | 6791067, real-data test passed | `4dbee57` | done |

Result (`results/cgmacros-rise-photo-v2/`, Dexcom). Concordance, 95 % bootstrap over people:

| Meals scored | Setting | watch + profile | photo | macros (oracle) |
|---|---|---|---|---|
| all | new user | 0.565 [0.543, 0.588] | 0.636 [0.613, 0.658] | 0.659 [0.640, 0.677] |
| all | known user | 0.559 [0.530, 0.589] | 0.629 [0.599, 0.656] | 0.649 [0.621, 0.677] |
| free (519 meals, 42 people) | new user | 0.482 [0.439, 0.523] | 0.531 [0.493, 0.570] | 0.521 [0.472, 0.568] |
| free (265, 41) | known user | 0.452 [0.395, 0.509] | 0.544 [0.471, 0.615] | 0.504 [0.441, 0.561] |

The whole signal is in the set meals. The study's fixed breakfasts and lunches differ by design in carbs, protein and
fat, every participant ate them, and a photo recognises them; scored on them, the photo comes close to the macros. On
the meals people chose themselves, nothing orders two meals by glucose rise: not the watch, not the photo, not even
the meal's own logged macros (every interval holds 0.5). Two cautions: the free meals' macros are logged by the
participants and may be rough, and 6 to 12 free meals per person make wide intervals. Verdict: on CGMacros, no
method shown to rank a person's own free meals by glucose rise; the earlier 0.66 was the set meals. The 4B macros
route (6791033) is scored the same way when it lands.

The 4B's carbs from the CGMacros photos (6791033, 2 h 40 min on a 2080 Ti; `rm12_meal_estimates.py`, then
`rm12_meal_rise.py --estimates`, job 6795051, `results/cgmacros-rise-4b-v1/`): the 4B gave a list for 967 of 1,352
photos (385 without one, left out and counted). Concordance: all meals 0.594 [0.569, 0.618] new user; free meals
0.533 [0.492, 0.574] new user, 0.511 known user. Like the photo embedding and the true macros, no ranking of free
meals shown.

Carbs from the CGMacros photos by open models (run by glucosuite-ml-e0, `b461d12`, 4.17 USD; logged by the runner,
2026-12-10; scorer and output `results/cgmacros-photo-carbs-openrouter-v1/`): Qwen4-35B-A3B and DeepSeek V4.1 Flash on all
1,352 clean meal photos against the participants' logged carbs. MAE 29.7 [28.2, 31.6] and 32.2 [30.7, 34.2] g against
guessing the mean 27.6 [26.4, 29.2]; on the 516 self-chosen meals 27.3 [24.2, 30.9] and 29.9 against 29.4; Spearman with
the logged carbs 0.32 to 0.41. The untuned 4B's table route above, scored the same way: 36.2 (967 meals). On these
phone photos of real meals no VLM beats guessing the mean; several of the largest misses are the logs, not the photos
(761 g carbs for one dinner, a whole pizza logged under a two-slice photo), so the logged carbs are a rough truth. The
four exported food models on the same photos: e0's job 6805599.

Our four exported food models on the same CGMacros photos (glucosuite-ml-e0, job 6805599, nothing fitted; output
`results/cgmacros-photo-carbs-onnx-v1/`), carbs MAE against the logged carbs, same scorer:

| Model | All meals (1,352) | Spearman | Self-chosen (516) | Spearman |
|---|---|---|---|---|
| guess the mean | 27.6 [26.4, 29.2] | | 29.4 [26.4, 33.0] | |
| dinov2-n5k-v1 | 34.7 | -0.07 | 28.5 (bias -17.8) | 0.19 |
| dinov2-small-all-v2 (on the Hub) | 32.9 [31.4, 34.8] | 0.19 | 37.7 [34.4, 41.5] | 0.13 |
| dinov2-base-all-v2 | 34.3 | 0.23 | 39.8 | 0.15 |
| pe-core-l-all-v2 | 32.7 [31.1, 34.5] | 0.24 | 40.5 | 0.15 |
| Qwen4-35B-A3B | 29.7 [28.2, 31.6] | 0.33 | 27.3 [24.2, 30.9] | 0.41 |

Reading: on real phone photos every one of our encoder models is worse than guessing the mean and ranks meals more
weakly than Qwen4; dinov2-n5k-v1's lower self-chosen error comes from predicting small numbers, not skill. Our models
carry neither to Chinese dishes on protein and fat (DFood-TJ) nor to phone photos (here): Qwen4 stays the reference.

The builder's two newer fine-tunes on the same photos (runner, 2026-12-12, jobs 6827461 and 6827462, same scorer, nothing
fitted; output `results/cgmacros-photo-carbs-recipes-v1/`). Neither trained on CGMacros (the recipe-photo overlap check
found 0 CGMacros near-duplicates). Carbs MAE against the logged carbs:

| Model | All meals (1,352) | Spearman | Self-chosen (516) | Spearman |
|---|---|---|---|---|
| guess the mean | 27.6 [26.4, 29.2] | | 29.4 [26.4, 33.0] | |
| food-photo-nutrition-finetuned (82k, on the Hub) | 33.1 [31.6, 34.9], bias -17.1 | 0.04 | 26.4 [23.4, 30.2] | 0.35 |
| dinov2-small-recipes-v1 (not published) | 32.7 [31.2, 34.5], bias -20.4 | 0.10 | 27.3 [24.2, 31.2] | 0.25 |
| Qwen4-35B-A3B | 29.7 [28.2, 31.6] | 0.33 | 27.3 [24.2, 30.9] | 0.41 |

Reading: on all meals both are still worse than guessing the mean; they predict too little for the large set meals
(bias about -20 g). On the self-chosen meals the 82k model ties Qwen4 (26.4 against 27.3, intervals overlapping) and
ranks them nearly as well (0.35 against 0.41); the recipe photos add nothing here either, which agrees with the
builder's DFood-TJ verdict (649503106).

### DFood-TJ: Qwen4 on a whole dataset no model of ours trained on (the owner's ask)

| Started | Run | Job | Code | State |
|---|---|---|---|---|
| 2026-12-10 13:30 | `rm13_vlm_unseen.py`, Qwen4-35B-A3B (OpenRouter) on all 3,280 DFood-TJ F-Nutr photos, scored as `score_food_onnx_unseen.py` scores the exported models | 6803714, 1 h 8 min, 1.02 USD | `1cfe5cd` | done |

Result (`results/dfood-qwen4-v1/`): all 3,280 answered. MAE, 95 % bootstrap over photos, against guessing DFood-TJ's own
mean: carbs 17.4 [15.8, 19.2] g (guess 27.7), protein 7.2 (9.1), fat 8.4 (10.9), kcal 142 (196); bias small (carbs +2.1,
median ratio 0.94). Beside the builder's exported models on the same photos (its post 648837904): carbs v2 base 17.4,
v2 small 23.8, v1 24.4; protein and fat 16 to 23 g for those models, about twice the truth, where Qwen4 gives 7 and 8.
So on new food Qwen4 matches our best head on carbs and is far better on protein, fat and kcal.

### A flag on the watch's heart rate when it is likely wrong (Astra's idea 5)

| Started | Run | Job | Code | State |
|---|---|---|---|---|
| 2026-12-10 02:15 | `rm12_hr_flag.py` on `galaxyppg-motion-v1` (builder, watch-only motion features) and the chest strap of `galaxyppg-hrv-v2`: wrong = the watch's own heart rate more than 10 bpm from the chest's | 6795087, compute, real-data test passed | local | done |

Result (`results/galaxyppg-hr-flag-v1/`): 974 windows of 21 people with both heart rates; 48 wrong (4.9 %), in 17
people, mostly jogging, walking and running. Out of fold, person-grouped folds, AUROC with 95 % bootstrap over people:

| Score | AUROC | Wrong left after flagging the top 10 % | MAE left, bpm |
|---|---|---|---|
| none | - | 4.9 % | 2.27 |
| wrist movement alone (enmo) | 0.892 [0.848, 0.941] | 1.6 % | 1.32 |
| logistic, all watch features | 0.752 [0.626, 0.877] | 2.2 % | 1.43 |
| LightGBM, all watch features | 0.806 [0.743, 0.872] | 2.7 % | 1.51 |

Reading: how much the wrist moves is the flag; the spectral features (motion at the heart's rate) add nothing and
the fitted models do worse than the single score, with 48 wrong windows to learn from. Verdict: a "heart rate
uncertain while moving" mark from wrist movement alone works on the Galaxy Watch (AUROC 0.89); one device, 21
people, lab sessions.

### Eating from the watch, for a "log a meal?" reminder (Astra's idea 7)

| Started | Run | Job | Code | State |
|---|---|---|---|---|
| 2026-12-10 02:25 | `rm12_eating.py` on WISDM's watch (51 people, 18 scripted activities, 10 s windows) | 6795090, compute, 42 s | `ce20a33` | done |

Result (`results/wisdm-eating-v1/`): 17,032 windows, 3,757 eating, 51 people; out of fold, person-grouped folds,
AUROC with 95 % bootstrap over people: LightGBM on the watch's accelerometer and gyroscope 0.952 [0.930, 0.970];
movement alone 0.258 [0.243, 0.275] (eating moves the wrist less than the average activity, so read reversed it is
0.74). At the threshold that catches 80 % of eating windows, the share of other activities flagged: drinking 37.5 %,
sitting 13.0 %, standing 12.0 %, writing 8.7 %, typing 8.0 %, brushing teeth 4.2 %, the sports and walking under 2 %.

Reading: in clean 3-minute blocks the watch tells eating from the other activities well. A reminder in daily life
would meet sitting and standing for hours, where 12 to 13 % of 10-second windows look like eating; it needs to wait
for a run of eating windows (a meal lasts minutes) before asking, and drinking stays the main confusion. Verdict:
eating gestures are detectable from a consumer watch (AUROC 0.95, scripted); a daily-life false-alarm rate is not
measured and needs free-living data with meal times (ExtraSensory's self-reports are the next check).

### A night of a watch's raw pulse against a ring's nightly HRV (Finnish loneliness set, Dryad)

The builder's `loneliness-night-hrv-v1` (`0206161`, `6e677de`): Galaxy Watch Active 2 raw PPG (about 25 Hz) through the
GalaxyPPG beat pipeline inside Oura's 5-minute sleep windows, night medians over 3 or more windows with both RMSSDs; the
watch records about 10 minutes in every 2 hours. Scored by the runner, 2026-12-10, `rm12_night_hrv.py` (`86993c5`), on
the login node in seconds, `results/loneliness-night-hrv-v1/`: 151 nights of 23 people, none left out. A check fixed
before scoring, a person dropped if the watch's night heart rate sits more than 10 bpm from Oura's (watch off the
wrist): no one fell under it at night level (the builder's four off-wrist people are off at window level only), so
the two readings are the same. 95 % bootstrap over people (1,000 draws):

| Pair | Bias | MAE | Null MAE (nights shuffled within person) | Between people r | Within a person r |
|---|---|---|---|---|---|
| RMSSD, ms | +15.7 [11.3, 20.5] | 16.2 [12.3, 20.7] | 20.8 [17.2, 25.5] | 0.73 [0.38, 0.97] | 0.53 [0.36, 0.75] |
| heart rate, bpm | +0.0 [-0.1, 0.1] | 0.6 [0.5, 0.9] | 3.8 [2.9, 4.9] | 0.999 | 0.98 [0.95, 0.99] |

Reading: averaged over a night, the watch's raw 25 Hz pulse does carry HRV, unlike over 60 s by day (RM9): its MAE is
below the shuffled null, and it follows a person's own good and bad nights (within-person r 0.53) as well as telling
people apart (0.73). It reads about 16 ms high, as beat jitter would, so a user would read the trend, not the number.
Oura is the reference here, not an ECG; Oura's nightly RMSSD has ECG validations behind it. Verdict: nightly HRV
trends from a Galaxy Watch's raw PPG are usable, with a fixed offset; 23 people, 151 nights.

### The watch activity model, published (the owner's ask for models on Hugging Face)

| Started | Run | Job | Code | State |
|---|---|---|---|---|
| 2026-12-10 03:50 | `rm12_activity_model.py` on WISDM's watch (51 people, 17,032 windows of 10 s): six classes from raw accelerometer and gyroscope, person-grouped folds, then one model on all people exported to ONNX | 6795905, compute, 4 cores, 5 min | `3f68d4c` | done |

Result (`results/watch-activity-wisdm-v1/`), out of fold, AUROC with 95 % bootstrap over people: eating 0.948 [0.926,
0.965] (the feature model of `rm12_eating.py` gave 0.952), drinking 0.956, sitting 0.912 [0.862, 0.953], standing 0.945,
walking 0.962, other 0.948; balanced accuracy 0.752. Eating is mostly confused with drinking, sitting and standing. The
ONNX export (130 KB, 32,550 weights) matches PyTorch within 5e-7. Not yet scored on a dataset it never saw (ExtraSensory,
Capture-24): the card says so. Published, public, CC BY 4.0 as WISDM:
https://huggingface.co/GlucoseDao/watch-activity-wisdm (its Python example run from the Hub before announcing).
glucowatch #9 rewritten as a student task around it.

### The watch activity model on a dataset it never saw (ExtraSensory)

| Started | Run | Job | Code | State |
|---|---|---|---|---|
| 2026-12-10 18:45 | `rm12_activity_unseen.py`: the activity model with the accelerometer alone, trained on all of WISDM, scored on ExtraSensory's self-labelled daily-life minutes (55 people, 137,296 minutes) | 6806450, 47 min | `a1779fc` | done |
| 2026-12-10 20:50 | the same with `--align`: ExtraSensory's axes renamed to WISDM's by mean gravity, no labels used | 6807772, 44 min | `b7f1827` | done |

Result (`results/watch-activity-extrasensory-v1/`), AUROC, 95 % bootstrap over people:

| Class | ExtraSensory (never seen) | WISDM, unseen people, same model |
|---|---|---|
| eating (11,259 min) | 0.52 [0.49, 0.55] | 0.91 [0.89, 0.94] |
| sitting (86,586) | 0.56 [0.54, 0.58] | 0.88 |
| standing (24,850) | 0.51 [0.49, 0.53] | 0.92 |
| walking (14,601) | 0.71 [0.69, 0.74] | 0.98 |

Reading: in daily life on another watch the model detects nothing but walking, and walking only moderately; eating is
at chance. Two causes are mixed here and not yet separated: (1) the watches name their axes differently (WISDM's mean
gravity lies on +x, ExtraSensory's Pebble on +y and -z; units checked, |a| 10.0 m/s²), and the model leans on wrist
orientation; (2) WISDM's 3-minute scripted activities are not daily life, and self-reports are noisy. The aligned run
tests (1). Until then the published model's card must not suggest it works in daily life.

Every wrist model on ExtraSensory (jobs 6807772; 6808171 and 6808172 on CPU; 6808213 KronLSTM on gpu10; code `7f31830`),
AUROC, 95 % bootstrap over 55 people, axes as recorded / aligned to the training data by gravity:

| Model (trained on) | eating | sitting | standing | walking |
|---|---|---|---|---|
| CNN (WISDM, the published one) | 0.52 / 0.52 | 0.56 / 0.60 | 0.51 / 0.47 | 0.71 / 0.72 |
| LightGBM features (Capture-24) | 0.53 / 0.57 [0.53, 0.60] | 0.63 / 0.68 | 0.49 / 0.54 | 0.73 / 0.77 [0.75, 0.80] |
| CNN (Capture-24) | 0.54 / 0.57 | 0.59 / 0.64 | 0.40 / 0.50 | 0.71 / 0.76 |
| KronLSTM (Capture-24) | 0.51 / 0.56 | 0.58 / 0.61 | 0.48 / 0.53 | 0.69 / 0.76 |

Same models on held-out people of their own dataset: eating 0.82 to 0.91, walking 0.89 to 0.98.

Reading: no wrist model we have finds eating on ExtraSensory (best 0.57), whatever it was trained on, and the axis
alignment explains only a few points. Walking carries (0.76 to 0.77 aligned); sitting and standing barely. So the drop
is not WISDM's scripted blocks alone: Capture-24's daily-life model fails the same way. Open causes, not separated:
ExtraSensory records 20 s of each minute and its labels are the person's own taps (an eating minute may hold no hand
movement); its Pebble's wrist (dominant or not) is not known; and a model may learn the training watch's own signal.
Until a model passes a dataset it never saw, no eating detector of ours is fit to prompt a user.

### Face expression from one photo: EmotiEffLib on FER2013, then published

| Started | Run | Job | Code | State |
|---|---|---|---|---|
| 2026-12-10 22:35 | `rm12_face_expression.py`: three EmotiEffLib ONNX models (Apache-2.0, trained on AffectNet; fetched at 8de2d590c5d6, sha256 in `models/emotiefflib/SOURCE.txt`) on FER2013's 7,178 test faces, never trained on | 6808779, 4 min | `40558c4` | done |

Result (`results/face-expression-fer2013-v1/`), 7 expressions (contempt dropped), 95 % bootstrap over photos:

| Model | Size | Accuracy | Balanced accuracy |
|---|---|---|---|
| enet_b0_8_va_mtl | 16 MB | 57.6 % [56.4, 58.7] | 56.9 % [55.3, 58.5] |
| mbf_va_mtl | 8 MB | 55.0 % [53.8, 56.1] | 55.5 % [54.0, 57.1] |
| enet_b2_8 | 30 MB | 54.6 % [53.5, 55.7] | 55.3 % [53.8, 56.7] |
| always "happy" | | 24.7 % | 14.3 % |

By expression (enet_b0): happy 85 %, disgust 72 %, angry 55 %, surprise 55 %, neutral 53 %, sad 47 %, fear 33 %. It reads
expressions on a face set it never saw, well above the commonest answer. Not measured: phone selfies (no open labelled
set exists; FER2013 is small grey web faces), valence and arousal. enet_b0 wrapped by `export_face_onnx.py` (input
pixels in [0, 1], softmax out; matches the authors' pipeline within 1.5e-8 on three FER faces) and published:
https://huggingface.co/GlucoseDao/face-expression-emotiefflib (Apache-2.0 as the authors', AffectNet's research terms
named; `anymodel.json`; reference pair on a fictional face drawn by an image model; the card's example run from the
Hub, unauthenticated). The card says it reads expressions, not feelings, and is no mood measure. The cards now say the
code repository is private. Emulator: passed (glucowatch builder, all ten values within 0.02 of the reference, 2026-12-10,
649047655); student task https://github.com/GlucoseDAO/glucowatch/issues/14 (14 selfies of one's own face).

### The builder's fine-tuned food models on CGMacros phone photos, and a check for leaked test photos

| Started | Run | Job | Code | State |
|---|---|---|---|---|
| 2026-12-11 06:50 | the two fine-tuned DINOv2-small models (4 weighed sets; + 19,998 MM-Food-100K photos, builder `aecf881`) on the 1,352 CGMacros meal photos, scored as the four ONNX models above (`results/cgmacros-photo-carbs-onnx-v2/`) | 6814321, compute, 50 min | `aecf881` | done |
| 2026-12-11 06:52 | near-duplicate photos (pHash, Hamming distance at most 6) between the MM-Food sample and DFood-TJ and CGMacros (`results/mmfood-overlap-v1/overlap.py`) | 6814323, compute, 6 min | | done |

No leak: 0 of 3,280 DFood-TJ photos and 0 of 1,352 CGMacros photos have a near-duplicate among the 19,998 MM-Food
photos (all read). Not checked: that the hash would catch a known duplicate. Carbs MAE in g against the logged carbs:

| Model | All meals (1,352) | Spearman | Self-chosen (516) | Spearman |
|---|---|---|---|---|
| guess the mean | 27.6 [26.4, 29.2] | | 29.4 [26.4, 33.0] | |
| finetune-small-v1 (4 weighed sets) | 38.5 [36.9, 40.5] | -0.09 | 31.0 [27.7, 34.9] | 0.21 |
| finetune-small-mm-v1 (+ MM-Food) | 32.8 [31.4, 34.6] | 0.06 | 26.6 [23.5, 30.2] | 0.36 |
| Qwen4-35B-A3B | 29.7 [28.2, 31.6] | 0.33 | 27.3 [24.2, 30.9] | 0.41 |

Reading: MM-Food's big-model labels help on phone photos (38.5 to 32.8 on all meals; on the self-chosen meals 26.6,
level with Qwen4 and ranking meals nearly as well, 0.36 against 0.41). Still no model beats guessing the mean beyond its
interval, and on all meals the MM model ranks meals no better than chance (0.06) and guesses 17 g too few.

All 81,998 MM-Food home and restaurant photos (builder's `food-finetune-dinov2-small-mm-all-v1`), same two checks
(jobs 6816909, 2.5 min with onnxruntime held to 4 threads, `results/cgmacros-photo-carbs-onnx-v3/`; 6816910, 12 min,
`results/mmfood-overlap-v2/`): no near-duplicate of any DFood-TJ or CGMacros photo among the 81,998. Carbs MAE on
CGMacros: all meals 33.1 [31.6, 34.9], Spearman 0.04; self-chosen 26.4 [23.4, 30.2], Spearman 0.35. Four times the
MM-Food photos changed nothing here. The all-meals loss comes from the 836 standard study meals (256 of them 66 g
carbs): guessing the mean misses them by 24.0 g, the model by 37.1 g (24.4 g too low), Qwen4 by 31.2 g (22.4 g too
low). Both read those fixed meals as smaller than logged; on the meals people chose, the model is level with Qwen4.

### Recipe photos for food training (Food.com and datahive), and a check for leaked test photos

Fetched with `scripts/fetch_recipe_photos.py` (jobs 6818677, 6818678) into `food/recipes/foodcom-v1/` and
`food/recipes/datahive-v1/` of the data area: Food.com (Kaggle original; the Hub copies stop at Excel's row limit)
101,014 photos with per-serving kcal, carbs, protein and fat, 169 failed (158 gone, 9 refused, 1 server error,
1 unreadable); datahiveai recipes-with-nutrition 36,759 photos with per-serving labels and mass, none failed.
pHash check (job 6818720, `results/recipes-overlap-v1/`, Hamming distance at most 6): no CGMacros photo of 1,352 has a
near-duplicate among the 137,773; 2 of 3,280 DFood-TJ photos do, both at distance 6 (the limit), to Food.com
fc326907 and fc519021. Those two recipes are left out of training, so DFood-TJ stays never-seen.

Trained on them (builder's `food-finetune-dinov2-small-recipes-v1`, job 6819900, 13 h 22 min on one 2080 Ti): the 82k
model's data plus 101,012 Food.com and 36,759 datahive photos, 217,942 to fit. Scored on DFood-TJ, never seen (job
6819901, `benchmark/food-unseen-dfood-finetune-small-recipes-v1/`), mean absolute error per photo:

| Model | Carbs g | Protein g | Fat g | kcal |
|---|---|---|---|---|
| recipes-v1 | 18.2 | 6.1 | 7.9 | 104.6 |
| mm-all-v1 (published, job 6814834) | 17.3 | 6.2 | 8.1 | 103.9 |
| Qwen4-35B-A3B (job 6803714) | 17.4 | 7.2 | 8.4 | 142.4 |
| guess the training mean | 27.7 | 9.1 | 10.9 | 196.0 |

Reading: 0.9 g worse on carbs and within 0.2 g on the rest; recipe photos with per-serving labels do not help on
plated photos from elsewhere. Not published; the CGMacros check is the runner's (job 6827461).

### What a person fixing the ingredient list is worth (Nutrition5k, 60 weighed test dishes)

`scripts/food_corrected_ingredients.py` (a6687d9, job 7001452). Carbs error in grams with a 95 % bootstrap over
dishes, lower is better:

| Way to the carbs | DINOv2-base | PE-Core-L (published) |
|---|---|---|
| the carbs head, what we ship | 5.71 [4.62, 6.98] | 5.51 [4.38, 6.84] |
| the model's own ingredient list, priced | 7.14 [4.93, 9.72] | 8.89 [6.16, 12.15] |
| the person corrects the list, grams still guessed | 5.38 [3.82, 7.18] | 6.24 [4.66, 7.90] |
| only the ingredients a photo cannot show corrected | 7.15 | 8.88 |
| guess the training mean | 13.28 [11.32, 15.36] | 13.28 |

Reading: routing carbs through an ingredient list costs accuracy on both encoders. Letting the person correct the
list wins that loss back on DINOv2 but not on PE-Core-L, where it stays worse than simply asking for carbs. The two
encoders disagree on the sign, so the gain is not there. Correcting only the hidden ingredients changes nothing,
which agrees with the hidden-ingredient shares (under 1 % of carbs). Verdict: no ingredient-correction screen for
carbs; the case for one is calories and fat, where hidden fat carries 16 %.

### How many weighed plates from a new kitchen fix the gram scale

`scripts/food_calibration_curve.py` (af04d01, job 7001504, PE-Core-L/14 with OmniFood,
`benchmark/food-calibration-pe-core-l14-mass-v1/`). The owner asked on 2026-12-23 whether a model should correct
mass estimation, after our food models did badly on real meals. A correction reading only the same photo cannot
help, being fitted on what the head already saw; a scale fitted on a few weighed plates of the new kitchen can,
since `food_heads_lodo.py` showed the cross-kitchen error is close to a constant factor. Each dataset is left out,
ridge heads are trained on the others, N of the left-out dishes are revealed with their true mass, a correction is
fitted on those N alone and scored on the rest. Median over 20 draws of which N dishes are revealed. Mass error in
grams, lower is better:

| Left out | No correction | 5 plates | 10 | 20 | 100 | Best way | Guess its own mean |
|---|---|---|---|---|---|---|---|
| Nutrition5k | 125 | 88 | 85 | 82 | 80 | one factor, then affine | 124 |
| OmniFood8K | 98 | 65 | 61 | 58 | 57 | affine | 70 |
| NutritionVerse | 144 | 144 | 144 | 142 | 147 | none helps | 217 |
| Food Portion Benchmark | 336 | 287 | 266 | 260 | 255 | affine | 319 |

Reading: on three of the four kitchens the uncorrected head is no better than guessing that kitchen's own mean
mass, which is the measured form of the owner's complaint about real use cases. Five weighed plates recover most of
what a correction can recover, and going to a hundred adds little, so this is a setup step and not a data-collection
problem. NutritionVerse is the control that matters: there the head already beats that set's mean by a wide margin,
and no correction changes it either way, so offering the step is safe where it is not needed. A fresh head refitted
on the revealed plates alone is worse than a one-parameter scale everywhere until about 100 plates. The Food
Portion Benchmark stays far above the others even corrected: some plates are beyond a scale fix.

Carbs, the same run (`benchmark/food-calibration-pe-core-l14-carbs-v1/`), error in grams, lower is better:

| Left out | No correction | 5 plates | 10 | 20 | 100 | Guess its own mean |
|---|---|---|---|---|---|---|
| Nutrition5k | 44.0 | 13.9 | 12.6 | 12.3 | 12.3 | 12.8 |
| OmniFood8K | 27.5 | 16.2 | 15.6 | 14.5 | 14.1 | 14.6 |
| NutritionVerse | 44.5 | 44.9 | 44.9 | 44.4 | 45.1 | 56.6 |

Reading: on a kitchen it never saw, the carbs head is far worse than guessing that kitchen's average meal, by 31 g
on Nutrition5k and 13 g on OmniFood. NutritionVerse is not an exception to that, as first read here: guessing a
set's own mean misses by that set's own spread, and NutritionVerse's dishes vary four times as widely as the
cafeteria's (56.6 g against 12.8 g). The head's own error is 44.5 g there against 44.0 g on Nutrition5k, the same
to within a gram, so it is equally wrong in both and only wins where the baseline is weaker. Ratios of head error
to the set's own spread, carbs: Nutrition5k 3.4, OmniFood 1.9, NutritionVerse 0.8; mass: OmniFood 1.4, FPB 1.05,
Nutrition5k 1.01, NutritionVerse 0.66. A correction fitted on a few weighed plates removes most of that gap but does
not pass the guess: the best numbers sit level with it. Only a fresh head refitted on the revealed plates got
clearly below, 10.9 g on Nutrition5k, and that took 100 weighed plates. NutritionVerse is again the exception where
the head beats that set's mean uncorrected and no correction moves it. Verdict: the calibration step is worth
offering for mass, and for carbs it restores a broken number to no better than guessing, so the photo path has no
honest carbs claim on unseen food yet.

Does the photo beat the plates the person weighed? (job 7002015, after glucowatch/gluco-astra pointed out that the
old baseline, the whole left-out set's mean, peeks at plates still to come). The honest baseline is the mean of the
N revealed plates, read with no photo at all. At five revealed plates, error in grams, lower is better:

| Left out | Mass, photo corrected | Mass, no photo | Carbs, photo corrected | Carbs, no photo |
|---|---|---|---|---|
| Nutrition5k | 88 | 128 | 13.9 | 12.9 |
| OmniFood8K | 65 | 76 | 16.2 | 15.3 |
| NutritionVerse | 144 | 216 | 44.9 | 51.6 |
| Food Portion Benchmark | 287 | 357 | n/a | n/a |

Verdict: the camera earns its place for mass on all four kitchens and loses on carbs on two of the three that carry
it. **Narrowed the same day by glucowatch/gluco-astra** (654322619), who ran the per-person version on ACETADA with
the small DINOv2 phone model: over 128 later meals of 67 people, each person calibrated on their own first five
weighed meals, the corrected photo beat the no-photo baseline by 23 g with a paired interval from 50 g better to
4 g worse. So the mass win holds when a whole kitchen is held out and is **not** established when each person is
their own baseline, which is the unit the app cares about. Two things left open before concluding: that test used
our weakest mass reader rather than PE-Core-L, and its carbohydrate gain fell from 5 g to 0.5 g when the target
changed from the whole serving to items with calories, so the target's definition is doing some of the work. Raising N to 100 changes neither verdict; on carbs the two stay level throughout. The reading is that a photo
measures how much food is present well enough to beat anything the person could work out alone, and does not
measure what fraction of it is carbohydrate. Note also that a carbs correction is fitted on true carbohydrate,
which no kitchen scale yields, so the carbs column is an upper bound on a thing a user could not actually do, while
the mass column is a real procedure. Consequence for the app: ship the weight, do not ship a carbs number from a
photo of unfamiliar food, and reach carbs through a food table once the weight and a dish name are known.
**Scope, added after two corrections the same day.** This whole section is about heads on a frozen encoder. It does
not describe the published fine-tuned model, which the runner scored on ACETADA, real weighed phone photos it never
trained on, at 29 g of carbs against 35 g for guessing the average meal (654339978). So: frozen heads do not carry
their carbs to a new kitchen, and the fine-tuned phone model does beat guessing on one real set. The frozen result
also says nothing about DINOv3 fine-tuned, which had never been tried for food.

Not shown by this: whether one person's kitchen behaves like one dataset. The factor here is fitted per dataset,
over many cooks and cameras, so a per-person factor could be better or worse.

### Do rendered plates help a food model? (NutritionVerse-Synth, three runs)

`scripts/finetune_food_encoder.py` (3e629f4 for the first two, 35959a6 for the third), photos packed by
`scripts/food_nvsynth_pack.py` into `food/nutritionverse-synth/packed-train-v1`: 16,996 rendered photos, 4,249
plates, four viewpoints each, mean plate 317 g. A plate's four views stay on one side of the split, so no plate is
both fitted and held back. Every run is 8 epochs of the same recipe and differs only in what it saw.

- **real food only**, the control: the published recipe re-run under the new per-dataset split, 93,916 photos fit
  from Nutrition5k, NutritionVerse, the Food Portion Benchmark, OmniFood8K and the MM-Food-100K sample, no rendered
  plates. Job 7018138, `benchmark/food-finetune-real-only-v1`.
- **rendered food only**: the 16,996 rendered photos and nothing real, 15,296 fit. Job 7018139,
  `benchmark/food-finetune-rendered-only-v1`.
- **real plus rendered**: the control's data with the rendered plates added, 109,212 fit. Job 7024535,
  `benchmark/food-finetune-real-plus-rendered-v1`.

Scored on two sets no run trained on, by `scripts/score_food_onnx_unseen.py`: ECUSTFD's 1,477 weighed top views,
and the Danish set's plain photos (60 weighed dishes, 119 with carbs). Mean absolute error in grams, lower better;
the guess is that set's own mean, the floor a model must beat.

| What it was trained on | ECUSTFD weight | Danish weight | Danish carbs |
|---|---|---|---|
| guessing the set's mean | 76 | 51 | 19 |
| real food only (control) | 52 | 89 | 14.3 |
| rendered food only | 152 | 288 | 31.2 |
| real plus rendered | 49 | 94 | 14.6 |

Paired bootstrap against the control, `scripts/food_paired_compare.py`, resampling whole ECUSTFD portions (160) and
whole Danish dishes. Adding the rendered plates changes ECUSTFD weight by -3.1 g, interval -5.9 to -0.3, which
excludes zero: a real improvement, and a small one. On the Danish dishes it changes weight by +5.5 g, interval
-2.7 to +13.7, and carbs by +0.3 g, interval -0.8 to +1.4: on 60 and 119 dishes we cannot tell those from no
change. The own-set test photos move the same way: the Food Portion Benchmark improves from 129 to 112 g and
NutritionVerse from 75 to 69 g, while Nutrition5k and OmniFood8K stay where they were.

Scored afterwards on two further sets by the other session working here, jobs 7024501-7024506: ACETADA (764
dishes) and DFood-TJ
(3,280 dishes), neither in any training set. These change the verdict, so they are given before the reading.
Paired differences of the combined run against the control, negative meaning the rendered plates helped:

| Test set | What | Change from adding renders | Interval | Verdict |
|---|---|---|---|---|
| ECUSTFD | weight | -3.1 g | -5.9 to -0.3 | helps a little |
| Danish | weight | +5.5 g | -2.7 to +13.7 | cannot tell |
| Danish | carbs | +0.3 g | -0.8 to +1.4 | cannot tell |
| ACETADA | weight | +14.6 g | +11.1 to +18.0 | hurts |
| ACETADA | carbs | -0.7 g | -1.3 to -0.0 | helps a little |
| ACETADA | protein | -0.5 g | -0.9 to -0.2 | helps a little |
| ACETADA | calories | -2.4 kcal | -7.1 to +2.6 | cannot tell |
| DFood-TJ | carbs | +1.1 g | +0.8 to +1.3 | hurts |
| DFood-TJ | protein | +0.4 g | +0.3 to +0.5 | hurts |
| DFood-TJ | fat | +0.4 g | +0.3 to +0.5 | hurts |
| DFood-TJ | calories | +1.2 kcal | -0.1 to +2.5 | cannot tell |

Reading: rendered plates are not a substitute for real ones, and adding them to real food does not help overall.
The first two sets alone read as a mild help, which is how this was first reported to the owner on 2026-12-25;
the two larger sets reverse that. The clearest numbers are the ones that hurt: carbohydrate, protein and fat on
DFood-TJ, the largest set here, and ACETADA's weight. DFood-TJ's calories we cannot tell apart. Where the plates help, they help by less. The renders-only model
is worse than having no model, reading a real plate as about twice its weight on ECUSTFD and three times on the
Danish dishes; its training plates average 317 g, heavier than the dishes in both test sets. The runner's mirror
check (job 7024000) found our published real-only model reads light renders about right and heavy ones far too
light, so both models stay inside the weights they were trained on. That reading suggested the plates' weights
were the cause rather than how the renders look.

**That explanation has since been tested and is wrong** (the runner, job 7026451). Training on the real photos plus
only the 2,450 rendered plates of 300 g or less, the same recipe, made the model worse than adding all of them and
worse than the control: ECUSTFD weight 63 g against the control's 52 g, worse by 10 g with an interval of 7 to 14,
and Danish carbs worse by 1.2 g. ACETADA and DFood-TJ agree (job 7026449): weight there is 19 g worse, calories 11
worse, and on DFood-TJ carbohydrate, calories, protein and fat are all worse. Over the four sets no number
improved. So the renders do not fail because they are too heavy. Why they fail is open, and the rendered-plate line of work stops
here: three fits on four test sets have found nothing the plates add. Each of these runs is one training run with
one seed, so some of the gap could be training chance.

**Not publishable as it stands.** NutritionVerse-Synth is CC BY-NC-SA 4.0, so any model fitted on it, the combined
one included, waits on the owner's word before it goes to the Hub or the app. The control is unaffected.

Two faults found by running this, both fixed: a rendered photo was resolved by a path the archives do not contain
(3e629f4), and a run fitted with `--only` was scored on the training splits it had left out, a hundred thousand
photos one at a time on the processor, which cost eight hours of a card after job 7018139 had finished fitting
(35959a6). The combined run was also restarted to move it off a shared card, which gained nothing: at 9 % card use
it was waiting on four cores to decode photos, not on the card, and the restart cost about 40 minutes.

### The same three runs on ACETADA and DFood-TJ: the errors themselves (session for Anton, 2026-12-25)

The section above gives the differences; this one gives each model's error beside guessing the mean, and two limits
on the reading.

ACETADA is 764 hospital meals and DFood-TJ is 3,280 Chinese dishes. None of the three runs trained on either. The
control is the run on **real food only** (`benchmark/food-finetune-real-only-v1`). Jobs 7024501 to 7024506, compared
with `food_paired_compare.py` (2,000 resamples over photos, seed 0). Mean absolute error; below 0 in the last
column means the added plates helped.

| Set and target | Guessing the mean | Real only (control) | Rendered only | Real plus rendered | Real plus rendered minus control |
|---|---|---|---|---|---|
| ACETADA carbs, g | 35.5 | 29.1 | 51.2 | 28.5 | -0.7 (-1.3 to -0.04) |
| ACETADA mass, g | 249 | 243 | 347 | 258 | +14.6 (+11.1 to +18.0) |
| ACETADA kcal | 303 | 235 | 305 | 232 | -2.4 (-7.1 to +2.6) |
| ACETADA protein, g | 21.2 | 18.7 | 25.9 | 18.2 | -0.5 (-0.9 to -0.2) |
| ACETADA fat, g | 12.5 | 9.8 | 11.9 | 9.5 | -0.3 (-0.6 to +0.02) |
| DFood-TJ carbs, g | 27.7 | 16.1 | 37.2 | 17.2 | +1.1 (+0.8 to +1.3) |
| DFood-TJ kcal | 196 | 102 | 538 | 103 | +1.2 (-0.1 to +2.5) |
| DFood-TJ protein, g | 9.1 | 5.9 | 64.9 | 6.3 | +0.4 (+0.3 to +0.5) |
| DFood-TJ fat, g | 10.9 | 7.6 | 30.8 | 7.9 | +0.4 (+0.3 to +0.5) |

- The gain on NutritionVerse-Real's own test photos is not evidence of better reading of new food: the rendered
  plates are scans of the same foods.
- Each model is one training run with one seed, so differences this small could also come from the training run
  itself. The intervals cover the choice of photos only.

## RM13: heart rate from a fingertip on the phone camera (BUT PPG)

`scripts/finger_hr_butppg.py` at 6e27592, job 6822286, `results/finger-hr-butppg-v2/` (v1 is void: its reader
interleaved the colour channels). BUT PPG 2.0.0 fingertip records: 1,926 ten-second recordings, 30 people, two phones;
truth is the chest-ECG heart rate; 5 folds by person. Only 32 % of the recordings are good by the experts' label (the
heart rate readable within 5 bpm). Mean absolute error in bpm [95 % interval over people], share within 5 bpm:

| Recordings | Guess the mean | Peak counter | Small CNN |
|---|---|---|---|
| All (1,926) | 11.8 [9.7, 14.3], 27 % | 18.8 [15.2, 22.3], 31 % | 10.9 [9.1, 12.9], 33 % |
| Good by experts (623) | 11.1 [7.4, 15.3], 27 % | 6.4 [4.6, 8.5], 74 % | 6.5 [5.1, 8.3], 49 % |
| Accepted by our check at 0.5 (21 %) | | 8.4 [4.0, 14.5], 67 % | 9.6 [6.8, 13.4], 37 % |

The quality check (logistic on the peak's clarity) reaches AUROC 0.75 for the experts' label. On a clean recording the
plain peak counter is right to 5 bpm three times in four; the CNN pulls toward the average. The weak link is knowing
when a recording is clean: over all recordings the peak counter is worse than guessing. Next: a stronger quality
check, and longer measurements than 10 s, which an app can ask for.

A stronger placement check (6e3cff7, job 6822717, `results/finger-hr-butppg-v3/`): boosted trees on how steady the
pulse is (the two halves' rate, beat counting against the peak, second harmonic, frames at the extremes, drift)
reach AUROC 0.750 against the first check's 0.747: no gain. Strictness is the lever: at 0.7 it accepts 13 % of
recordings (28 of 30 people), and on those the peak counter misses by 5.0 bpm [2.8, 8.5], 75 % within 5 bpm; at 0.5,
23 % accepted, 6.9 bpm, 69 %. An app would ask the user to hold still and retry until a recording passes. BUT PPG's
recordings are 10 s long, so whether a 30 s measurement does better cannot be tested on it.

Exported as one ONNX graph for the app's camera input (`scripts/finger_hr_export.py` at b34e5eb, job 6822929,
`results/finger-hr-export-v1/`), on the Hub as https://huggingface.co/GlucoseDao/finger-heart-rate-camera . With the
app's own beat rule on the graph's output, people never seen: quality at least 0.7 accepts 12 % of recordings, 76 %
within 5 bpm, 4.9 bpm [2.5, 9.4]; quality AUROC 0.77 (three spectral features). The reference recording reads
85.1 bpm against the ECG's 81; a fresh download from the Hub reproduces it.

The first real phone (2026-12-12): a member's Samsung S22 gave "low quality" on every app run. Three of the member's
own fingertip clips (3.7, 21 and 47 s, posted by them): light is fine (red mean 150 to 165, nothing saturated), the
pulse is there (70 to 74 bpm in every calm stretch), but slow brightness waves of 3 to 4 s swing the red mean by about
60 against a pulse of about 5 (finger pressure or movement, or the camera's auto exposure). The `spread` feature sits
far outside BUT PPG's range (2.6 against a median of -0.3 for good recordings) and stays there with the slow part
removed; scale-free replacements (share and entropy alone, in-band variance share, spread relative to the mean) score
no better on BUT PPG (AUROC 0.75 to 0.77 by person) and still reject the clips (job 6831489). What helps is choosing
where to look: v2 (`--steadiest`, job 6831553, `results/finger-hr-export-v2/`) scores each 10 s window and keeps the
steadiest. BUT PPG unchanged (one window each); the 47 s clip 0.14 -> 0.65 at 70.7 bpm, the 21 s clip 0.18 at 71.2. Not
known: whether the best of many windows lets more wrong rates through; BUT PPG's 10 s clips cannot test it.

A fourth clip from the same member, on v2 (113 s, phone and hand resting): the steadiest 10 s reads 66 to 68 bpm at
quality 0.56, other good windows 61.8 to 69.5; the member's own count was 67 to 70 bpm. So on this phone the rate is
right while the quality stays under 0.7: the gate is too strict for it, from one person and one phone. Not re-tuned on
that alone; the uncertain band (`quality.show_from: 0.4`) shows such readings, and glucowatch #20 gathers paired
phone and watch readings from several people and phones for a re-tune.

## Sports: gym exercise and repetitions from one Wear OS watch (MM-Fit)

The owner asked for sports models (muscle growth and the like); no open model or data follows muscle growth, and MM-Fit
is the one open exercise set recorded on a Wear OS watch (TicWatch Pro, both wrists, 100 Hz). `scripts/mmfit_watch_exercise.py`
at a0f44dd, jobs 6823224 (left wrist) and 6823225 (right), `benchmark/mmfit-watch-exercise-{l,r}-v1/`. Trained on 16
workouts by 5 people; tested on workouts 00, 05, 12, 13, 20, five people in no other workout (the paper's
cross-subject set). 5 s windows at 50 Hz, accelerometer and gyroscope, 11 classes (10 exercises and rest), small 1D CNN
(300 KB ONNX, matches torch within 6e-7).

| Wrist | Accuracy | Macro F1 | Worst person (F1) |
|---|---|---|---|
| left | 94.8 % | 0.87 | w20, 0.65 |
| right | 93.3 % | 0.83 | w20, 0.69 |
| always "rest" | 78.7 % | 0.08 | |

Left wrist by exercise: push-ups, jumping jacks and shoulder press 100 %; squats 70 % (taken for lateral raises or
rest), tricep extensions 73 % (taken for sit-ups), sit-ups 81 %, lunges 85 %.

Repetitions, counted inside the true set (autocorrelation period): off by 1.06 per set on the left wrist (75 % exact,
85 % within one), 1.20 on the right. Always guessing 10 is off by 0.15 (86 % exact), since everyone was asked for 10:
the counter loses to the guess here. It fails on bicep curls (off by 5.2; the curls alternate arms, so one wrist sees
half) and push-ups (off by 3.7); squats, sit-ups and rows are within 0.1. MM-Fit cannot test counting where the
number varies, so the counter is not shipped on this evidence.

## RM16: how old does a face look (APPA-REAL)

`scripts/faceage_score.py` at b10a2ce, job 6823477, `results/faceage-appa-v2/`: APPA-REAL's test split (1,978
faces, the dataset's own crops), real age as truth; each model's centre crop chosen on 300 faces of the valid split
(1.0, 0.8, 0.65, 0.5 of each side; all chose 0.5). Mean absolute error in years [95 % interval], share within 5
years, mean signed error (positive: judged older):

| Model | All | Within 5 y | Signed | Ages 60+ |
|---|---|---|---|---|
| FAHR-FaceAge (fridolin22/FAHR-Face) | 6.51 [6.20, 6.84] | 54 % | +3.1 | 7.9, +2.5 |
| ViT age bands (nateraw/vit-age-classifier) | 6.22 [5.95, 6.51] | 54 % | -0.9 | 13.0, -12.6 |
| FaceAge (AIM-Harvard, release v1) | 15.84 [15.31, 16.41] | 20 % | +14.8 | 8.0, +3.4 |
| Guess the train mean | 14.66 [14.14, 15.22] | 25 % | -2.8 | |
| People (APPA's apparent age) | 4.59 [4.39, 4.80] | 65 % | -0.2 | |

The crop mattered most: on APPA's wide crops FAHR misses by 13.5 years on the valid split, at half the side by 5.8.
FAHR is steady across ages; the ViT shrinks older faces toward the middle; FaceAge suits only older faces (teenagers
+29). MiVOLO v2 did not run (its code needs timm 0.8's internals); ClientScan is gated, waiting on the owner's
click. The first run (`faceage-appa-v1`) used the wide crops for every model and is superseded.

MiVOLO v2 ran after three fixes for timm 0.9 (84d3052; job 6823986, `results/faceage-appa-v4-mivolo/`) and
ClientScan after the owner accepted its terms (job 6823787, `results/faceage-appa-v3-clientscan/`); same test, same
crop choice on the valid split. All five on APPA-REAL test:

| Model | MAE years [95 %] | Within 5 y | Signed | Pearson | Ages 60+ (MAE, signed) | Licence |
|---|---|---|---|---|---|---|
| MiVOLO v2 (crop 0.65) | 4.61 [4.42, 4.81] | 65 % | +1.2 | 0.945 | 7.1, -5.1 | CC BY-NC 4.0 |
| FaceAge ClientScan (crop 0.8) | 5.13 [4.93, 5.35] | 59 % | +1.1 | 0.936 | 8.0, -6.5 | Apache-2.0 |
| ViT age bands (crop 0.5) | 6.22 [5.95, 6.51] | 54 % | -0.9 | 0.898 | 13.0, -12.6 | none stated |
| FAHR-FaceAge (crop 0.5) | 6.51 [6.20, 6.84] | 54 % | +3.1 | 0.892 | 7.9, +2.5 | CC BY-NC-SA 4.0 |
| FaceAge, original (crop 0.5) | 15.84 [15.31, 16.41] | 20 % | +14.8 | 0.688 | 8.0, +3.4 | none stated |
| Guess the train mean | 14.66 [14.14, 15.22] | 25 % | -2.8 | | | |
| People (APPA's apparent age) | 4.59 [4.39, 4.80] | 65 % | -0.2 | | | |

MiVOLO is level with the crowd of people guessing the same photos, and closer still to their guesses (apparent age,
2.92) than to the real age. Every model judges people over 60 younger than they are except FAHR and the original
FaceAge. ClientScan's and MiVOLO's training data are not public, so whether either saw APPA-REAL cannot be checked.

### Which training faces overlap APPA-REAL's valid and test (for the runner's round 2)

`scripts/faceage_overlap.py`, the runner's `faceage/train-v2` (149,697 faces) against APPA-REAL's 3,478 valid and
test crops. Same picture: pHash within 6 bits or facenet cosine 0.92 or more, 546 faces (480 IMDB-WIKI, 50 APPA
train, 16 AgeDB). Same person: the first run (job 6825876, 2 h 52 min, `results/faceage-overlap-train-v2/`) set its
threshold at 1 in 1,000 *pairs* (0.58), but each face keeps its nearest of 3,478, so it flagged 40 % of every source;
its same-person list is void. Rerun at c6dfe43 (job 6827892, 16 min with the parallel reader,
`results/faceage-overlap-train-v2b/`): threshold 0.800, where the nearest of 3,478 strangers passes for 1 AgeDB face
in 1,000; it catches 6.5 % of same-person AgeDB pairs (age gaps defeat it). Flagged as same person, by source:

| Source | Photos | Flagged | Share |
|---|---|---|---|
| FG-NET (no one in common, a null) | 1,002 | 5 | 0.5 % |
| UTK (a null) | 23,684 | 110 | 0.46 % |
| LAGENDA | 11,892 | 138 | 1.2 % |
| IMDB-WIKI | 92,518 | 1,690 | 1.8 % |
| APPA train | 4,113 | 359 | 8.7 % |

The two nulls run five times above the 0.1 % calibrated on AgeDB, so that calibration does not carry fully to other
photos. The runner's round 2 drops AgeDB, the 546 and same person at 0.85 or more (where its null check gives FG-NET
0 %, UTK 0.03 %), 17,557 in all. 1,233 kept faces sit between 0.80 and 0.85, about half by chance; the 472 APPA faces
they match (295 test, 177 valid) are in `appa_faces_to_leave_out.csv`, for a second APPA-test score without them.

**train-v3** (the runner's next set, with AFAD and B3FD added; 316,936 faces; job 6831052, 27 min,
`results/faceage-overlap-train-v3/`), the same check and calibration (threshold 0.800, 6.5 % of same-person AgeDB
pairs caught). 92 same pictures (50 APPA train, 26 B3FD, 16 AgeDB). Same person, not counting the same pictures:

| Source | Photos | At 0.80 | Share | At 0.85 | Share |
|---|---|---|---|---|---|
| FG-NET (null) | 1,002 | 5 | 0.50 % | 0 | 0 % |
| UTK (null) | 23,684 | 110 | 0.46 % | 8 | 0.03 % |
| AFAD (new) | 63,477 | 59 | 0.09 % | 7 | 0.01 % |
| B3FD (new) | 196,280 | 1,154 | 0.59 % | 331 | 0.17 % |
| LAGENDA | 11,892 | 138 | 1.2 % | 17 | 0.14 % |
| AgeDB | 16,488 | 96 | 0.58 % | 37 | 0.22 % |
| APPA train | 4,113 | 309 | 7.5 % | 133 | 3.2 % |

AFAD (Asian faces) is below the null at both cuts. B3FD is at the null at 0.80 but five times it at 0.85, so some of
its people are APPA test people. The round-2 rule (same pictures, then same person at 0.85) drops 625 photos.

### Round 2: DINOv3 fine-tunes on 118,569 faces against MiVOLO, on APPA-REAL and on AgeDB (never trained on)

| Started | Run | Job | Code | State |
|---|---|---|---|---|
| 2026-12-12 07:00 | `faceage_finetune.py`, DINOv3 ViT-S/16 and ConvNeXt-tiny, 8 epochs, train-v2 minus `drop.txt` (AgeDB, 546 same picture, 1,033 same person at 0.85): 118,569 train, the held tenth apart; one 2080 Ti each on gpu8 | 6827976, 6827977, 2 h 1 min | d0bb341 | done |
| 2026-12-12 07:40 | `faceage_score.py --set agedb`: MiVOLO at crop 0.65 (its APPA-valid choice) and 1.0 | 6828217, 6828218, 1 h 15 min | 490abc7 | done |
| 2026-12-12 09:30 | the same on our two ONNX exports, each at its APPA-valid crop (ViT-S 0.65, ConvNeXt 0.8) | 6829175 | 490abc7 | done |

Mean absolute error in years; the paired difference to MiVOLO (same faces) with a 95 % bootstrap over faces. APPA
test without the 295 borderline faces (see above) is the second column.

| Model | APPA test (1,978) | APPA without 295 | vs MiVOLO, APPA | AgeDB (16,488) | vs MiVOLO 0.65, AgeDB | ONNX |
|---|---|---|---|---|---|---|
| MiVOLO v2 (crop 0.65) | 4.61 | 4.77 | | 5.65 (full face 5.51) | | 117 MB |
| Ours, DINOv3 ConvNeXt-tiny | 4.70 | 4.84 | +0.09 [-0.07, +0.26] | 5.60 | -0.05 [-0.12, +0.01] | 111 MB |
| Ours, DINOv3 ViT-S | 5.11 | 5.27 | +0.51 [+0.33, +0.67] | 6.23 | +0.58 [+0.51, +0.64] | 87 MB |
| Round 1, ViT-S on 55k faces | 6.10 | | | | | |
| Guess | 15.45 | | | 15.79 | | |

AgeDB by age (ConvNeXt / MiVOLO 0.65): under 20 5.40 / 6.80, 20-39 5.00 / 5.15, 40-59 5.55 / 5.24, 60+ 6.59 / 6.85;
signed -0.71 / +0.08. Against MiVOLO on the full face, ConvNeXt is 0.09 [0.03, 0.15] worse. Beauty filter at 0.8 on
APPA test: ConvNeXt 5.00 and a mean shift of -0.09 years (60+: -1.46), MiVOLO 4.81 and -0.98 (60+: -2.64), ViT-S
5.51 and -0.51.

Reading: the ConvNeXt-tiny fine-tune ties MiVOLO on both sets, within a tenth of a year either way. It is steadier
under the beauty filter, and its weights are ours, trained only on open sets: no CC BY-NC weights inside, though
LAGENDA, AgeDB and IMDB-WIKI carry their own research terms. The borderline faces are easier for every model, MiVOLO
too (3.67 on them), and leaving them out moves the gap by 0.02, so the near-matches in training did not flatter us.
ViT-S is clearly behind. People over 60 stay the weak spot for every model (about 5 years too young on APPA).

### Round 3: ConvNeXt-tiny on train-v3 (AFAD and B3FD added)

| Started | Run | Job | Code | State |
|---|---|---|---|---|
| 2026-12-12 15:16 | `faceage_finetune.py`, ConvNeXt-tiny, the round-2 recipe (8 epochs, one 2080 Ti on gpu8), train-v3 minus `drop.txt`: AgeDB whole, the 92 same pictures and all 1,963 same-person flags at 0.80 (18,339 in all; every id checked against `labels.csv`) | 6833917, 2 h 17 min | d0bb341 | done |
| 2026-12-12 17:40 | `faceage_score.py --set agedb` on the round-3 export at its APPA-valid crop 0.65, the same AgeDB faces as MiVOLO and round 2 (6835702 waited on the 320-core cap at 8 cores; resubmitted at 4) | 6836843, 16 min | 490abc7 | done |

The round-3 drop is stricter than round 2's, at 0.80 instead of 0.85. The 1,963 same-person flags cost 0.6 % of the
faces, so I dropped all of them rather than choosing by source. Scored next: APPA test (all faces, then without the
borderline faces) and AgeDB, against MiVOLO and round 2.

APPA test (1,978 faces), MAE in years with 95 % intervals. Round 3 trained on 267,108 faces against round 2's 118,569.

| Model | MAE | Within 5 years | 60+ MAE | 60+ signed | Beauty filter MAE | Beauty shift |
|---|---|---|---|---|---|---|
| Round 3 ConvNeXt (crop 0.65) | 4.83 [4.62, 5.06] | 63.8 % | 7.05 | -4.78 | 5.17 | -0.11 |
| Round 2 ConvNeXt (crop 0.8) | 4.70 [4.50, 4.91] | 64.3 % | 7.34 | -5.18 | 5.00 | -0.09 |
| MiVOLO v2 (crop 0.65) | 4.61 | | | | 4.81 | -0.98 |

Reading so far: more than twice the faces did not lower APPA error. Round 3 is 0.13 worse than round 2, inside the intervals, and 0.22 behind MiVOLO.
The over-60 error improved by 0.3 years and its bias by 0.4 years. The held-out tenth ends at 4.304 in both rounds.
Round 3 swaps IMDB-WIKI (82k) for B3FD (174k) and AFAD (57k, Asian faces). APPA's people are mostly European, so
much of the new data is far from them. AgeDB (never trained on) decides it.

AgeDB (16,488 faces, never trained on; the same faces as MiVOLO and round 2). Paired differences use a 95 % bootstrap
over faces; the average row is the mean of the two ConvNeXt predictions, each at its own crop:

| Model | AgeDB MAE | vs MiVOLO | APPA test | vs MiVOLO, APPA | 60+ AgeDB / APPA |
|---|---|---|---|---|---|
| Round 3 ConvNeXt | 5.68 [5.60, 5.75] | +0.03 [-0.04, +0.09] | 4.83 | | 6.11 / 7.05 |
| Round 2 ConvNeXt | 5.60 | -0.05 [-0.12, +0.01] | 4.70 | +0.09 [-0.07, +0.26] | 6.59 / 7.34 |
| **Average of rounds 2 and 3** | **5.40** | **-0.25 [-0.30, -0.19]** | **4.57** | -0.03 [-0.18, +0.12] | 6.16 / 7.02 |
| MiVOLO v2 (crop 0.65) | 5.65 | | 4.61 | | 6.85 / 7.13 |

Round 3 alone is 0.08 [0.03, 0.14] worse than round 2 on AgeDB. It is worse under 40 (under 20: 6.29 against 5.40)
and better over 60 (6.11 against 6.59). The two rounds err in different places, so their average beats MiVOLO
clearly on AgeDB, by a quarter of a year, and ties it on APPA. The cost is two backbones, about 222 MB, and twice
the compute on the phone. Under the beauty filter the average is 4.86 on APPA, against MiVOLO's 4.81.

## Heart rate from a phone's face video (ME-rPPG on MCD-rPPG)

Calu's ask (heart rate from video, as phone apps do). `scripts/score_rppg_mcd.py` at 4725250 (whole-second timestamps
fixed after job 6821966 crashed on subject 1414), job 6822716, 3 h 53 min on 32 CPUs, `benchmark/rppg-mcd-phone-v1/`.
ME-rPPG (bec0855, MIT) on MCD-rPPG's phone camera (a phone used as a webcam, from the right side, in a lab), 100
people by seed 7, at rest and after squats (200 videos, 995 windows of 30 s), against fingertip PPG matched by each
frame's wall-clock time. 48 frames had no face found.

| | Mean error | Median error | Within 5 bpm | Pearson |
|---|---|---|---|---|
| ME-rPPG | 9.5 bpm | 1.1 bpm | 71 % | 0.37 |
| guessing everyone's median | 11.1 bpm (mean) | 8.6 bpm | 35 % | |

Bias -7.6 bpm. The mean comes from 176 windows (18 %) where the model reads about 57 bpm against a true 95: its
spectral peak sits on something slow (movement or light) rather than the pulse; 36 windows read near half the true
rate. At rest 8.9 bpm, after squats 10.2. The rise after squats: Spearman 0.49 over 99 people, the model rose in 75 %
of the people whose pulse rose (true mean rise 3.6 bpm, the model's 2.9).

Reading: the pulse is found in most windows; what is missing is a check that rejects the windows it is not, as the
fingertip model has. Next: a signal-quality score (peak prominence in the spectrum, agreement of the two halves of a
window, face-crop stillness), judged by how well it separates good windows from the big misses on people held out.

200 people, pulse kept (`score_rppg_mcd.py --save-pulse` at 762aea8, job 6827757, 3 h 52 min, 48 CPUs,
`benchmark/rppg-mcd-phone-v3-pulse/`; the first try, job 6824621, died on one glued timestamp in `8706_after.PW`, now
skipped and counted): 400 videos, 1,995 windows. MAE 9.4 bpm against 11.5 for guessing, bias -7.0, 71 % within 5 bpm,
24 % off by more than 10; after squats the model rose in 71 % of the people whose pulse rose (Spearman 0.45, 199).

Quality gate (`scripts/rppg_quality.py`, job 6830975, `benchmark/rppg-quality-v1/`): from the model's pulse alone,
each window's spectral clarity (share of power at the peak and its harmonic), the peak's lead over the next peak more
than 12 bpm away, the gap between the heart rates of its two halves, and the share of frames without a face; a
logistic regression for "within 5 bpm", 5 folds grouped by person. AUROC 0.853 (the clarity share alone, unfitted,
0.827). Keeping the best-scored windows, cross-validated, 95 % intervals over people:

| Kept | Mean miss bpm | Within 5 bpm | Off by more than 10 | People with a reading |
|---|---|---|---|---|
| all | 9.4 [8.1, 10.9] | 71 % | 24 % | 200 |
| 80 % | 6.1 | 81 % | 15 % | 200 |
| 60 % | 3.8 | 91 % | 8 % | 194 |
| 40 % | 1.9 | 97 % | 3 % | 160 |

The peak's lead carries the gate (standardised coefficient 1.67; clarity 0.23, half gap -0.25, no face -0.05: faces
were almost never lost in this lab). Reading: with the gate at 60 % kept, the selfie reading is about as good as the
fingertip model on its clean recordings (6.4 bpm), and only 6 of 200 people get no reading at all. The gate's inputs
are the spectrum of a 30-second pulse, which a phone computes in microseconds; next is ME-rPPG plus the gate for the
app's camera input, then the card. Lab video from one phone; selfies held in the hand, in other light, are not tested.

**With the app's face finder** (UltraFace RFB-320, MIT, the full export with its initializers out of the inputs; the
app's F-Droid build allows no MediaPipe, glucowatch RM27). Rescore of the same 200 people (job 6831678, 2 h 31 min,
`benchmark/rppg-mcd-phone-v4-ultraface/`): MAE 9.7 bpm (MediaPipe 9.4), Pearson 0.40 (0.37), bias -6.6, frames with
no face 12 (268). Gate refit on it (job 6833938, `benchmark/rppg-quality-v2/`): AUROC 0.838 (0.853); the peak's lead
still carries it (1.79).

| Kept | Mean miss bpm | Within 5 bpm | Off by more than 10 | People with a reading | MediaPipe's miss |
|---|---|---|---|---|---|
| all | 9.7 [8.4, 11.1] | 67 % | 27 % | 200 | 9.4 |
| 80 % | 7.0 | 76 % | 19 % | 200 | 6.1 |
| 60 % | 4.3 [3.5, 5.2] | 86 % | 10 % | 197 | 3.8 |
| 40 % | 2.6 | 94 % | 5 % | 174 | 1.9 |

The face-lost share gets a positive coefficient here (faces were lost in 0.0007 % of frames, too few to fit); the ONNX
gate takes it as 0, so it does nothing in the app. Gate as ONNX (job 6834029, `benchmark/rppg-gate-onnx-v2b/`): heart
rate within 7e-6 bpm and quality within 7e-7 of the numpy gate on all 1,995 windows, after two windows whose half
peaks tie to 1e-6 in float32 are checked against the other pick (the first export, job 6833980, refused on them).

Our own fine-tune (`scripts/faceage_finetune.py`; jobs 6823922 training, 6824847 test and export,
`results/faceage-dinov3s-v1/`): DINOv3 ViT-S/16 (facebook/dinov3-vits16-pretrain-lvd1689m) on 47,229 faces (UTKFace
21,346, AgeDB 14,295, LAGENDA's Hub-copy part 10,677, FG-NET 911), 8 epochs on one 2080 Ti (about 13 min each), L1
on age. Held tenth (by person or photo): 5.09 years after epoch 8. APPA-REAL test, never seen, crop 0.65 chosen on
the valid split: **6.10 [5.86, 6.35]**, 53 % within 5 years, signed +2.0, Pearson 0.91; teens +6.3, over 60 -5.3.
Level with the ViT bands (6.22) and FAHR (6.51), behind ClientScan (5.13) and MiVOLO (4.61). The ONNX file is 87 MB
(the app takes up to 128 MB) and matches torch to 3e-5 years. The first export failed: transformers swapped DINOv3's
GELU for a CUDA-only Hub kernel; `USE_HUB_KERNELS=NO` now keeps the graph standard.

MiVOLO v2 for the phone (`scripts/faceage_export_mivolo.py`, job 6825312, `results/faceage-mivolo-onnx-v1/`): one
ONNX file, 117 MB (the app takes up to 128 MB), opset 18. Fed the app's way (centre share 0.65 of APPA's crop, short
side 384, centre 384, bilinear): **4.63 [4.43, 4.84]** years on APPA-REAL test, 65 % within 5, signed +1.2; through
MiVOLO's own letterboxing processor 4.61, so the app's preparation costs nothing measurable. Over 60: 7.2, -5.2. Four
tries to export: opset 17 lacks Col2Im; at 18 the exporter's Col2Im translation fails; the fold rewritten as a
grouped transposed convolution with one-hot weights (largest difference from torch's fold 1e-6) needed its channel
count as a plain number to export.

Beauty filter (the owner's idea; `faceage_score.beautify`, strength 0.8: edge-keeping skin smoothing, brighter,
warmer, glow, JPEG). MiVOLO v2 on the same APPA-REAL test faces through it (job 6825661,
`results/faceage-appa-v5-mivolo-beauty/`): MAE 4.81 [4.60, 5.03] against 4.61 unfiltered; the filter makes the face
look 0.98 years younger on average (68 % of faces judged younger, mean absolute shift 1.51), and the more so the
older the person: under 20 -0.15, 20 to 39 -0.84, 40 to 59 -1.41, 60 and over -2.64. It adds to MiVOLO's own -5.2 at
60 and over. Round 2 trains with the filter on 30 % of faces and reports the same shift.

### Distillation, step 1: which large DINOv3 knows age best, frozen (the owner, 2026-12-12)

| Started | Run | Job | Code | State |
|---|---|---|---|---|
| 2026-12-12 19:40 | `faceage_probe.py`: ridge on frozen pooled features of ConvNeXt-tiny, ViT-S/16, ViT-L/16 and ViT-H+/16; 30,000 train-v3 faces (after `drop.txt`), strength chosen on 6,000 held faces, scored on APPA valid and test at crop 0.8; gpu8 card 1 (card 0 carried another seat's job, so 6837057 was cancelled before it ran) | 6837058, 48 min | 440e056 | ConvNeXt-tiny and ViT-S done; ViT-L and ViT-H+ gave NaN features in float16 |
| 2026-12-12 20:25 | the same for ViT-L/16 and ViT-H+/16 in float32 (the probe now refuses features that are not finite) | 6838028, 35 min | 41bffad | done |

Frozen probe, APPA (crop 0.8), MAE in years with 95 % intervals (`results/faceage-probe-v1/probe.json`):

| Encoder | Parameters | Feature | APPA valid | APPA test | Within 5 years |
|---|---|---|---|---|---|
| ViT-H+/16 | 840M | 1280 | 5.84 | 6.68 [6.44, 6.93] | 47.4 % |
| ViT-L/16 | 300M | 1024 | 5.95 | 6.69 [6.46, 6.93] | 47.3 % |
| ConvNeXt-tiny | 29M | 768 | 7.09 | 7.88 [7.62, 8.16] | 39.4 % |
| ViT-S/16 | 22M | 384 | 7.54 | 8.22 [7.94, 8.50] | 37.7 % |

Frozen, the large encoders know about 1.2 years more about age than the small ones. ViT-H+ adds nothing over ViT-L,
so the teacher is ViT-L, a third of the size, which fine-tunes on an 11 GB card.

| Started | Run | Job | Code | State |
|---|---|---|---|---|
| 2026-12-12 21:10 | teacher: `faceage_finetune.py` ViT-L/16, float32, gradient checkpointing, batch 32, lr 1e-5, 4 epochs, train-v3 minus `drop.txt`; gpu8 card 1 | 6838495, 18 faces/s, about 4 h an epoch, ends about 2026-12-13 14:00 | 29a5688 | running |

## Face age with a KronLSTM backbone: phone speed before training (the owner's question, 2026-12-12)

Can kron-fm's KronLSTM replace the CNN in face age, read the Vision-LSTM way ([arXiv 2406.04303](https://arxiv.org/abs/2406.04303))?
kron-fm/astra's design: 196 patches of a 224 x 224 face, 10 `KronLSTMBlock` layers at width 256 (4 heads x 64,
FF 704) alternating raster order and its reverse, 9.32M weights. Before training anything, `scripts/kronvit_latency.py`
(bcf45df) exports it with random weights and times it in ONNX Runtime 1.31.1 on a compute node beside the published
ConvNeXt-tiny ([face-age-dinov3](https://huggingface.co/GlucoseDao/face-age-dinov3)). Job 6840093,
`benchmark/kronvit-latency-v1/`. Every export matched the PyTorch scan within 1.5e-6.

| Model | MB | Graph nodes | Load, s | Warm, 1 thread, ms | Warm, 4 threads, ms |
|---|---|---|---|---|---|
| KronLSTM, step by step | 42.3 | 77,928 | 64.6 | 236 | 196 |
| KronLSTM, chunks of 4 | 37.7 | 23,400 | 9.8 | 238 | 198 |
| KronLSTM, chunks of 8 | 36.7 | 14,356 | 3.4 | 266 | 253 |
| ConvNeXt-tiny (published) | 106.2 | 368 | 0.2 | 66 | 23 |

Read: the KronLSTM student is 3.6 times slower than the ConvNeXt on one thread and 8.5 times slower on four, because
its scan barely uses a second thread. Its unrolled graph takes 3 to 65 s to load. A third of the weights does not buy
speed. A phone's milliseconds are not measured here.

Cheaper shapes, the same way (job 6840397, `benchmark/kronvit-latency-v2/`, code f58ef49; every export within 2.9e-6 of
the torch scan). The faster of the two exports for each; ConvNeXt timed in the same job, 67-72 ms and 22-23 ms:

| Shape | Weights | MB | Load, s | Warm, 1 thread, ms | Warm, 4 threads, ms |
|---|---|---|---|---|---|
| 32-pixel patches (49), 10 layers, plain | 9.87M | 38.2 | 5.6 | 51 | 47 |
| CNN stem to 16 px (196), 4 layers, chunks of 4 | 4.07M | 16.5 | 3.1 | 99 | 80 |
| CNN stem to 32 px (49), 4 layers, plain | 4.62M | 18.0 | 1.9 | 25 | 23 |
| CNN stem to 32 px (49), 4 layers, chunks of 4 | 4.62M | 18.0 | 0.6 | 29 | 26 |

Read: the number of steps sets the speed. With 49 steps and 4 layers behind a small CNN front end (four stride-2
3 x 3 convolutions, 32 to 256 channels), the student is faster than the ConvNeXt on one thread, level on four, and
loads in 0.6 s from an 18 MB file. Whether a backbone this small, trained from nothing, can learn age from the
teacher is the next question; speed no longer rules it out.

One training step on an RTX 2080 Ti (gpu3, job 6840459, `scripts/kronvit_step.py`, random faces and targets shaped as
the distillation's: an age and a 1,024-wide teacher feature). The CNN front end with 4 KronLSTM layers, 49 patches,
4.62M weights, batch 128, AdamW:

| Precision | Result |
|---|---|
| bf16 | 0.43 s a step, 299 faces/s, 1.48 GB peak, gradients finite: about 22 min for 400k faces |
| fp32 | refused by Triton: the backward kernel needs 96 KB of shared memory, the card has 64 KB (64-wide heads) |
| fp16 | refused by the script at the loss scaler's first skipped step, which it takes by design; the check now allows the warm-up's skips, not yet rerun |

Astra's 196-patch design in fp32 hit the same shared-memory limit. Kron-fm's training path matched the CPU scan the
ONNX export uses within 4.5e-7 on one face. Read: the pilot trains in bf16 on one 2080 Ti, an epoch in under half
an hour; no A100 is needed.

Axial scans (kron-fm/astra's suggestion: each layer reads the grid's rows or columns as separate lines side by side,
turning left to right, top to bottom, right to left, bottom to top), job 6841421, `benchmark/kronvit-latency-v3/`,
code 98f0ab3, every export within 1.5e-7 of the torch scan. The step-by-step export, CNN front end, 4 layers; ConvNeXt
timed in the same job at 69-72 ms and 22-24 ms:

| Grid, scan | Steps a layer | MB | Load, s | Warm, 1 thread, ms | Warm, 4 threads, ms |
|---|---|---|---|---|---|
| 7 x 7, raster | 49 | 18.0 | 1.96 | 25 | 20 |
| 7 x 7, axial | 7 | 19.0 | 0.25 | 20 | 10 |
| 14 x 14, axial | 14 | 19.0 | 0.40 | 68 | 25 |

Read: on the 7 x 7 grid the axial student is 3.5 times faster than the ConvNeXt on one thread and twice as fast on
four, and loads in a quarter of a second; the 14 x 14 grid (four times the patches) costs what the ConvNeXt costs.
Axial changes which patches meet in a layer, so it must be trained the way it is exported. The pilot trains the
7 x 7 axial shape first, the 14 x 14 one as a second arm.

## Face-age teacher (ViT-L/16), epochs 1 to 3 (runner, 2026-12-13)

Job 6838495 (`faceage_finetune.py`, fp32, gradient checkpointing, train-v3 minus `drop.txt`), held MAE in years on
the same held faces as round 3's ConvNeXt (`results/faceage-dinov3cnt-v3`, 4.30 after 8 epochs):

| Epoch | Train L1 | Held MAE | AFAD | B3FD | UTK | LAGENDA |
|---|---|---|---|---|---|---|
| 1 | 5.12 | 4.72 | 3.54 | 5.05 | 5.08 | 4.43 |
| 2 | 4.49 | 4.27 | 3.22 | 4.58 | 4.48 | 4.09 |
| 3 | 4.14 | 4.15 | 3.11 | 4.45 | 4.34 | 4.04 |

The teacher passed the round-3 ConvNeXt after epoch 2. Job 6848198 waits on it (afterok) and writes its ages and
features for 390,254 faces (`faceage_teacher_outputs.py`) to `results/faceage-teacher-vitl16/outputs/`.

Epoch 4 held MAE 4.11. APPA-REAL test (1,978 faces, never trained on), crop 0.8 chosen on APPA valid; paired
differences over the same faces with a 95 % bootstrap:

| Model | APPA MAE | Teacher minus it | 60+ MAE / signed | Beauty filter MAE |
|---|---|---|---|---|
| ViT-L teacher | 4.41 [4.23, 4.60] | | 6.34 / -4.08 | 4.61 |
| MiVOLO v2 (crop 0.65) | 4.61 | -0.19 [-0.35, -0.05] | 7.13 / | 4.81 |
| Average of rounds 2 and 3 | 4.57 | -0.16 [-0.30, -0.02] | 7.02 / | 4.86 |

The teacher alone beats MiVOLO on APPA, the first single model of ours to do so, and is steadier under the beauty
filter (mean shift -0.11 years). It is 1.2 GB as ONNX, so it is the teacher, not the phone model. AgeDB (job
6849985, CPU ONNX) decides how it stands against the average's 5.40.

AgeDB (16,488 faces, never trained on; job 6849985, CPU ONNX, 58 min), the same faces as MiVOLO and rounds 2 and 3:

| Model | AgeDB MAE | Teacher minus it | Under 20 | 20-39 | 40-59 | 60+ |
|---|---|---|---|---|---|---|
| ViT-L teacher | 5.42 [5.35, 5.49] | | 5.19 | 5.41 | 5.19 | 5.81 |
| MiVOLO v2 (crop 0.65) | 5.65 | -0.23 [-0.29, -0.17] | 6.80 | 5.15 | 5.24 | 6.85 |
| Average of rounds 2 and 3 | 5.40 | +0.01 [-0.04, +0.07] | 5.74 | 4.99 | 5.29 | 6.16 |

The teacher beats MiVOLO on both unseen sets and matches the two-model average on AgeDB while beating it on APPA. It
reads AgeDB's 60+ best of all (signed -3.8 years) but 20-39 year-olds 2.5 years too old.

Teacher outputs (job 6848198, 1 h 29 min on gpu8): `results/faceage-teacher-vitl16/outputs/` holds outputs.csv (390,254
faces) and features.npz (1024-dim, float16, 845 MB). MAE against the labels: 3.64 on the 267,108 faces it trained on,
4.14 on the rest; IMDB-WIKI, a source it never saw, 4.15. Student job 6852449: ConvNeXt-tiny on all 390k faces towards
the mean of the real and the teacher's age, 8 epochs, round 3's recipe.

## Face-age student: ConvNeXt-tiny distilled from the ViT-L teacher (runner, 2026-12-13)

Job 6852449 (`faceage_finetune.py --teacher-outputs`, teacher weight 0.5, 8 epochs, 390k faces, gpu8),
`results/faceage-student-cnt-v1`: held MAE 4.12 (round-3 ConvNeXt 4.30), crop 0.65 chosen on APPA valid, ONNX within
2.3e-5 years of torch, 111 MB. AgeDB scored by job 6854146 (CPU ONNX, crop 0.65). Paired over the same faces,
bootstrap 2,000 over faces, seed 0; "gap" is the other model's MAE minus the student's (positive: the student is better):

| Set | Student | MiVOLO | Gap | Teacher | Gap | v2+v3 average | Gap | Published v2 | Gap |
|---|---|---|---|---|---|---|---|---|---|
| APPA-REAL test, 1,978 | 4.53 | 4.61 | 0.08 [-0.08, 0.23] | 4.41 | -0.11 [-0.26, 0.02] | 4.57 | 0.05 [-0.04, 0.14] | 4.70 | 0.17 [0.05, 0.30] |
| AgeDB, 16,488 | 5.45 | 5.65 | 0.20 [0.14, 0.25] | 5.42 | -0.03 [-0.08, 0.02] | 5.40 | -0.05 [-0.08, -0.01] | 5.60 | 0.15 [0.10, 0.20] |

APPA beautified at 0.8: 4.91 (shift -0.08 years, mean absolute 1.36).

Read: one 111 MB ConvNeXt now does what took the 1.2 GB teacher: level with it on both sets within the intervals,
ahead of the published model on both and of MiVOLO on AgeDB. It ties the two-model average on APPA and trails it on
AgeDB by 0.05 years at half the size and time, so it misses the bar set in the notes (beat the average on both). The
teacher-weight 1.0 arm (job 6854300) runs next; the better student goes to the Hub as the next face-age-dinov3.

## Visual KronLSTM face-age students, with and without the teacher (runner and builder, 2026-12-14)

The 7 x 7 axial KronViT of the latency sections (CNN front end, 4 KronLSTM layers 4 x 64, 4.62M weights, ONNX 17.9 MB),
trained from nothing for 16 epochs on the teacher's 349k training faces in bf16 (`kronvit_distill.py`, 9220307):
**distilled** (job 6853781, `results/kronvit-axial7-v1`: age target halfway to the teacher's, plus a cosine loss to its
1,024-wide feature) and **labels only** (the builder's job 6854868, `results/faceage-kronvit-labels-v1`: real ages, no
feature loss). Each export within 2e-6 years of its GPU model. AgeDB by jobs 6880893 and 6880894 (CPU ONNX, each at
its APPA-chosen crop: 0.5 distilled, 0.65 labels only). MAE in years, paired gaps with bootstrap 95 % intervals
(2,000 over faces, seed 0); a positive gap means the first-named model errs more:

| Set | Distilled | Labels only | Labels minus distilled | ConvNeXt student | Distilled minus ConvNeXt | MiVOLO |
|---|---|---|---|---|---|---|
| APPA-REAL test, 1,978 | 6.37 | 6.68 | 0.31 [0.11, 0.50] | 4.53 | 1.85 [1.65, 2.04] | 4.61 |
| AgeDB, 16,488 | 7.38 | 6.98 | -0.39 [-0.46, -0.32] | 5.45 | 1.93 [1.84, 2.00] | 5.65 |
| APPA 60 and over, 206 | 8.39 | 9.89 | | 7.22 | | 7.13 |
| AgeDB 60 and over, 4,019 | 9.50 | 9.10 | | 6.15 | | 6.85 |

Held MAE after 16 epochs: 5.45 distilled, 5.63 labels only. Beauty filter at 0.8 on APPA: shift -1.25 years distilled,
-0.83 labels only (ConvNeXt student -0.08).

Read: a visual KronLSTM trained from nothing on 349k faces stays about 1.9 years behind the pretrained ConvNeXt on
both sets, and moves more under a beauty filter. The teacher helps on APPA-REAL and hurts on AgeDB; the two crops
differ, so that split is not settled. Speed was its case (7x7 axial 20 ms on one CPU thread against 66 ms), not
accuracy. Next arms (2026-12-15): the reversed direction order, 8 layers, 2 x 128 and 8 x 32 heads (kron-fm/astra's
plan after Anton's question), and NX-AI's ImageNet-pretrained Vision-LSTM (ViL2-T) fine-tuned without a teacher.

The teacher-weight 1.0 ConvNeXt arm (job 6854300, `results/faceage-student-cnt-w1`) did worse than weight 0.5 on
APPA-REAL (4.61 against 4.53) and held faces (4.29 against 4.12); not scored on AgeDB. The weight 0.5 student is
published as [face-age-dinov3](https://huggingface.co/GlucoseDao/face-age-dinov3) (Hub commit
[3f30942](https://huggingface.co/GlucoseDao/face-age-dinov3/commit/3f309420380d3681bcb0a8e002e3107bbfd2b192); APPA-REAL
4.52 the app's way, crop 0.65, resize_short 345; the reference check passed when downloaded from the Hub).

## Face age: a frozen V-JEPA 2 probe beside the DINOv3 ones (runner, 2026-12-15; Anton's question 649819212)

Job 6881542 (`faceage_probe.py`, a5cdc4e), the same 30,000 train-v3 faces, 6,000 held faces for the ridge strength and
APPA-REAL at crop 0.8 as the DINOv3 probes of 2026-12-12 (`results/faceage-probe-v1/probe.json`, which skipped them
as done). [V-JEPA 2 ViT-L](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) is a video encoder: each photo went
in as a still clip of two frames at 224 px (it was trained at 256), and its patch tokens were averaged (it has no class
token). MAE in years, 95 % intervals:

| Frozen encoder | Held | APPA valid | APPA test |
|---|---|---|---|
| V-JEPA 2 ViT-L (300M) | 8.72 | 10.03 [9.64, 10.44] | 11.75 [11.36, 12.15] |
| DINOv3 ViT-L/16 (300M) | 5.52 | 5.95 [5.69, 6.20] | 6.69 [6.46, 6.93] |
| DINOv3 ViT-H+/16 | 5.41 | 5.84 [5.59, 6.10] | 6.68 [6.44, 6.93] |
| DINOv3 ConvNeXt-tiny | 6.38 | 7.09 [6.80, 7.37] | 7.88 [7.62, 8.16] |

Read: frozen, V-JEPA 2 knows much less about age in a still face than DINOv3 of the same size, 5 years worse on
APPA-REAL test, behind even the small ConvNeXt. Still photos at 224 px are not what it was trained on, so this ranks
it for our input, not in general. Fine-tuning it is not worth a GPU-day while the DINOv3 teacher stands at 4.41.

## The large DINOv2 food model made to fit the phone app (glucowatch's picker, 2026-12-15)

[food-photo-nutrition-dinov2](https://huggingface.co/GlucoseDao/food-photo-nutrition-dinov2) was 330.5 MiB against the
app's 200 MiB cap. `scripts/onnx_fp16.py` stores its 87 large weights in float16, each read through a Cast back to
float32, so the arithmetic stays float32 (165.6 MiB). Converting the arithmetic too
(`--mode all`, onnxconverter-common) failed: the graph already casts to float32 in its patch embedding. Checked
(`benchmark/food-dinov2-fp16-v1/`): on the reference photo and four random inputs the five outputs moved by at most
0.10; on Nutrition5k's 60 test dishes prepared as the app does (`food_onnx_app_check.py`), mean errors fp32 against
fp16: mass 28.65 / 28.64 g, kcal 56.51 / 56.53, carbs 5.747 / 5.748 g, protein 4.524 / 4.522 g, fat 5.199 / 5.197 g;
the fp32 run reproduces the published `app_check.json`. Republished under the same name (Hub commit 0a062dd), the new
`reference.json` from the float16 file, the card and the collection note updated by `hf_collection.py --apply`.

## Face age in a browser: the page against the Python path (builder, 2026-12-19; Anton's request 652932773)

`scripts/web_face_age_check.py` served `web/face-age.html` from localhost to a headless Chromium (Playwright 1.57.0,
onnxruntime-web 1.31.1 on WebAssembly; no WebGPU there), which found both face-age models on the Hub and loaded each at
its commit. Twelve APPA-REAL test face crops went through the page's preparation and through Python's
(`app_pixels`, Pillow bilinear), each model run by its own onnxruntime on the same file:

| Model | Commit | Mean difference (years) | Largest |
|---|---|---|---|
| [face-age-dinov3](https://huggingface.co/GlucoseDao/face-age-dinov3) | 2293c657 | 0.19 | 0.77 |
| [face-age-mivolo](https://huggingface.co/GlucoseDao/face-age-mivolo) | f4eb6faf | 0.10 | 0.31 |

The difference is the two resizers (canvas against Pillow). Camera path: one full APPA-REAL photo (real age 19) played
as the browser's camera, found by the page's face finder and cut with 40 % margin: median 20.5 years (DINOv3; Python on
the dataset's own crop 20.6) and 24.3 (MiVOLO; 22.3). The finder found no face while it searched the whole 16:9 frame;
it searches the frame's centre square first since. Break check: red and blue swapped in a copy of the page, refused at
11.6 and 4.1 years. The page answered the same way at
[the Space](https://huggingface.co/spaces/GlucoseDao/face-age-web) (inside the Space's frame and at its own address).

Second version (same day, on Anton's feedback 652953387): every model reads each frame, the page shows each median and
their average beside the video. The check's camera run: 20.5 (DINOv3) and 24.3 (MiVOLO), shown average 22, the models'
average 22.37; parity on the 12 faces unchanged (0.19 and 0.10 years mean). Break check: the shown number made the
first model's alone, refused ("shows 20 as the average; the models' medians average 22.37").

Third version (2026-12-20, Anton's report 652967408: face found, both models "ready", no age). Reproduced in headless
Chromium with a software WebGPU adapter: DINOv3 answered a grey picture in 12 s, MiVOLO never answered, and the page
waited on it; with both models and the processor's copies the tab crashed. The page now uses the processor only, and
each answer has a 20 s limit, so one stuck model stops alone. With WebGPU on offer, both ran on the processor: ten
readings of both models in 47 s on the login node (single-threaded WebAssembly, niced). The check passes unchanged.

## Visual KronLSTM layout and the pretrained Vision-LSTM (runner, 2026-12-15 to 12-23; Anton's questions 649942335, 649818890)

Five runs on the same 349k faces as the KronLSTM as built (`results/kronvit-axial7-v1`: 7 x 7 axial grid, 4 layers,
4 heads of 64, distilled from the ViT-L teacher, 16 epochs). Each KronLSTM variant changes one thing, with the same
teacher, losses, seed and budget (`kronvit_distill.py` at 9956198): **reversed scan order** (`--scan axial-rev`, the
last layer reads left to right; job 6881317), **8 layers** (two full turns; 6881318, ONNX 31.9 MB), **2 heads of 128**
(6881174), **8 heads of 32** (6881175). The **ImageNet Vision-LSTM** is NX-AI's
[ViL2-T](https://github.com/NX-AI/vision-lstm) (6M weights), fine-tuned on real ages with no teacher by
`faceage_finetune.py --model vil2-tiny` (3e1d30c; fp32, batch 32, lr 1e-4, 8 epochs; job 6881316). AgeDB by jobs
6995842 to 6995846 (CPU ONNX at each run's APPA-chosen crop). Every ONNX within 2e-5 years of its torch model.

MAE in years. "Gain" is the KronLSTM as built's error minus the run's, paired over the same faces with a 95 % bootstrap
interval (2,000 resamples, seed 0); positive means the run is better:

| Run | Crop | APPA-REAL | Gain on APPA | AgeDB | Gain on AgeDB |
|---|---|---|---|---|---|
| KronLSTM as built | 0.5 | 6.37 | | 7.38 | |
| reversed scan order | 0.5 | 6.68 | -0.31 [-0.48, -0.13] | 7.52 | -0.15 [-0.21, -0.08] |
| 8 layers | 0.5 | 6.41 | -0.04 [-0.19, 0.13] | 7.30 | 0.07 [0.02, 0.13] |
| 2 heads of 128 | 0.5 | 6.50 | -0.13 [-0.27, 0.01] | 7.40 | -0.02 [-0.08, 0.03] |
| 8 heads of 32 | 0.65 | 6.41 | -0.03 [-0.22, 0.15] | 6.85 | 0.53 [0.46, 0.59] |
| ImageNet Vision-LSTM, real ages | 0.65 | 5.08 | 1.30 [1.10, 1.51] | 5.84 | 1.54 [1.45, 1.63] |
| published ConvNeXt student | 0.65 | 4.53 | 1.85 [1.65, 2.04] | 5.45 | 1.93 [1.84, 2.00] |

Held MAE: 5.61, 5.45, 5.49, 5.48 for the four variants (as built 5.45), 4.56 for the Vision-LSTM. Beauty filter at 0.8
on APPA moves the Vision-LSTM by -0.28 years, the KronLSTM runs by -0.8 to -1.2.

Read: no layout change helps the KronLSTM on APPA-REAL; reversing the scan order hurts on both sets, so the last
layer's position matters more than its direction. 8 heads of 32 gains half a year on AgeDB, but its validation chose
the wider crop, and the labels-only KronLSTM at that crop also did better on AgeDB (6.98), so the crop explains part of
it. Pretraining is what counts: the ImageNet Vision-LSTM, same family and smaller, is 1.3 to 1.5 years better than any
KronLSTM trained from nothing, and still 0.4 to 0.55 behind the published ConvNeXt student.

## Food: how much of a dish a photo cannot show (runner, 2026-12-23; Anton's question 654282746)

Anton asked whether the food model should list ingredients, flag those a photo cannot show (a sauce) and let the
user fix them. Before training anything: how much do such ingredients carry? `scripts/food_hidden_ingredients.py`
marks Nutrition5k ingredients as usually hidden from a fixed list (cooking fats, sauces and dressings, sweeteners,
seasonings and thickeners mixed in) and sums what they carry over all 5,006 weighed dishes (totals from the weighed
parts, since the second cafe's 238 lines carry 0 in their header totals). Output `food/nutrition5k/hidden-v1/` of the
data area: `hidden_labels.csv` (one row per dish and ingredient, with the hidden flag) and `dish_hidden.csv`.

| What | Share from usually hidden ingredients |
|---|---|
| all energy (kcal) | 7.5 % (cooking fat 6.6 %, sauces 0.7 %) |
| all fat | 16.1 % |
| all carbs | 0.9 % |

1,873 of 5,006 dishes have at least one; in those the median dish gets 12.8 % of its energy and 30 % of its fat from
them. Only 62 dishes carry 5 g of carbs or more in hidden ingredients, against 668 carrying 5 g of fat or more.
Read: in this cafeteria a hidden-ingredient flag matters for fat and energy, hardly for carbs; one cafeteria's
sauces are not a restaurant's, so the carbs share elsewhere is unknown.

## Food: DINOv3 in place of DINOv2 in the fine-tuned food model (runner, 2026-12-23; Anton's question 654339351)

The new model is DINOv3 ViT-S/16 (`facebook/dinov3-vits16-pretrain-lvd1689m`), fine-tuned end to end with
`finetune_food_encoder.py` (9335cd9) on the published model's data and settings. Those are Nutrition5k,
NutritionVerse, FPB, OmniFood8K and the MM-Food sample, 8 epochs at lr 2e-5, seed 7. It was trained as job 7003742
on a 2080 Ti in 67 minutes, and its output is `benchmark/food-finetune-dinov3-small-mm-all-v1`.

The control is the published DINOv2-small fine-tune, run finetune-dinov2-small-mm-all-v1, at
https://huggingface.co/GlucoseDao/food-photo-nutrition-finetuned. It was trained with the same script, data and
settings.

On their own held-back test dishes, DINOv3 is worse on everything except FPB plate mass. That mass error falls from
143 g with DINOv2 to 120 g.

The two sets neither model trained on were scored by `score_food_onnx_unseen.py` (job 7003743). The models are
compared meal by meal by `food_paired_compare.py` (118f207), with 2,000 resamples over meals, seed 0. Each cell below
is DINOv3's mean absolute error minus DINOv2's, with its 95 % interval; below 0 means DINOv3 did better.

| Set | Target | Difference | Verdict |
|---|---|---|---|
| ACETADA, 766 meals | carbs, g | -0.8 (-2.2 to 0.6) | could not tell |
| ACETADA | mass, g | -27.6 (-34.0 to -21.4) | DINOv3 better |
| ACETADA | kcal | -13.5 (-23.5 to -3.7) | DINOv3 better |
| ACETADA | fat, g | +0.8 (0.3 to 1.3) | DINOv2 better |
| DFood-TJ, 3,280 dishes | carbs, g | +2.3 (1.9 to 2.7) | DINOv2 better |
| DFood-TJ | kcal | +1.7 (-0.2 to 3.4) | could not tell |
| DFood-TJ | fat, g | -0.6 (-0.8 to -0.5) | DINOv3 better |

The verdict is that DINOv3 is not a clear win, and on carbs it is no better. The published model stays DINOv2-small,
and DINOv3 is kept as a second encoder in the next experiments. Both models beat guessing each set's own mean on
carbs, which is the control no model could use: by 6 to 7 g on ACETADA, whose guessing error is 35.5 g, and by 8 to
10 g on DFood-TJ, whose guessing error is 27.7 g.

## Food: does a reference object beside the plate help? (builder, 2026-12-23; Anton's question 654283013)

Every commercial calorie app solves the size problem with a reference object, a depth sensor, or by asking the
person (the runner's survey, 654310455). The Danish carbs set photographs every dish twice, once plain and once
with a plastic card the size of a credit card lying on the table beside the plate, so the two views can be
compared with food, dish and camera held fixed.

**What was run.** 119 dishes with both views, 59 composite meals and 60 single fruits or vegetables, prepared by
`scripts/food_reference_pairs.py` (d399711) and embedded with PE-Core-L, the same model, pooling and precision as
the build the heads train on (job 7005075, 2080 Ti, 238 photos). Ridge heads on the frozen embeddings, as in the
encoder comparison above, in the two usual pools: `n5k`, trained on Nutrition5k alone, and `all`, trained on every
training row, OmniFood8K's 15,950 Chinese dishes included (job 7005127). The heads' own numbers on the older tests
match the earlier PE-Core-L run (`n5k` pool, Nutrition5k carbs 6.42 against 6.43 before), so reading the new
embeddings beside the old build disturbed nothing. Scored with `scripts/food_paired_compare.py`, paired dish by
dish; "guessing" is the error of answering this set's own mean for every dish, which nobody could do in advance.

**The reference object changes nothing a frozen head can use.** Lower is better in every column.

| Pool, target | Plain photo, error g | With a card, error g | Card minus plain, g | Guessing, error g |
|---|---|---|---|---|
| Nutrition5k pool, carbs | 16.2 | 16.5 | +0.3 [-0.8, +1.4] | 19.3 |
| Nutrition5k pool, mass | 55.4 | 56.2 | +0.8 [-8.3, +9.8] | 51.4 |
| All-data pool, carbs | 27.9 | 17.9 | -10.0 [-13.5, -6.4] | 19.3 |
| All-data pool, mass | 215.6 | 132.9 | -82.8 [-103.8, -63.9] | 51.4 |

The interval is the paired bootstrap over dishes; one that crosses zero means we could not tell the two views
apart. Mass is the 60 fruits and vegetables, the only ones weighed; carbs is all 119.

**Reading.** For the pool trained on Nutrition5k the card does nothing, and both intervals cross zero. The
all-data pool looks like a large win for the card, and it is not one: that model is far outside anything it
knows on these photos, wrong by 216 g of mass where guessing is wrong by 51 g, and the card only pulls a
catastrophe back to a number still worse than guessing. A difference that large between two photos of the same
dish is a sign of a model out of its depth, not of a cue being used.

**Run again with the photos upright (2026-12-24).** 94 of the 238 photos carry an EXIF turn, and the scoring code
read them flat, so the models in the run above saw two photos in five sideways (`photo_read.py`, 6a98072). The
whole comparison was done again on upright photos, same encoder, same build, same heads:

| What | Sideways | Upright | Guessing |
|---|---|---|---|
| Nutrition5k pool, carbs, plain | 16.1 g | 16.3 g | 19.3 g |
| Nutrition5k pool, carbs, with a card | 16.4 g | 16.3 g | 19.3 g |
| Nutrition5k pool, weight, plain | 55.4 g | 57.4 g | 51.4 g |
| Nutrition5k pool, weight, with a card | 56.2 g | 52.4 g | 51.4 g |
| All-data pool, carbs, plain | 27.9 g | 28.2 g | 19.3 g |
| All-data pool, carbs, with a card | 17.9 g | 18.7 g | 19.3 g |

Turning the photos changed nothing that matters: every line moves by less than its own interval. The paired
differences stand as written above. On the Nutrition5k pool the card is worth +0.01 g of carbs [-1.10, +1.11] and
-5.0 g of weight [-14.6, +4.7], both astride zero; on the all-data pool it is worth -9.5 g of carbs [-13.1, -5.6]
and -79.2 g of weight [-100.7, -60.3], and the model with the card is still no better than guessing (18.7 g
against 19.3 g). Jobs 7008990 and 7009071, in `benchmark/food-heads-pe-core-l14-danish-upright-v1`.

The Danish set is the only one of ours with turned photos: ACETADA, CGMacros, DFood-TJ, Nutrition5k,
NutritionVerse, OmniFood8K, MM-Food, ECUSTFD, Mensa-870 and SimpleFood45 carry no turn in a 300-photo sample
each, so no other result and no published card moves.

**Two photos of the same dish, averaged (Anton's question 654511182, 2026-12-24).** The Danish set photographs
each dish twice, so the two shots can be read as one answer by averaging what each says — what an app can do
today, since no model of ours takes two photos. Upright run, PE-Core-L frozen heads, 119 dishes:

| Pool and target | One photo | Both photos | Difference | Guessing |
|---|---|---|---|---|
| Nutrition5k pool, carbs | 16.3 g | 15.9 g | -0.4 g [-0.9, +0.2] | 19.3 g |
| Nutrition5k pool, weight | 57.4 g | 52.5 g | -4.9 g [-9.5, -0.1] | 51.4 g |
| All-data pool, carbs | 28.2 g | 21.4 g | -6.8 g [-8.8, -4.9] | 19.3 g |
| All-data pool, weight | 212.2 g | 167.6 g | -44.6 g [-55.1, -34.8] | 51.4 g |

The second photo buys a little weight accuracy on the pool that can read this food, 5 g with the interval just
clear of zero, and nothing we can measure on carbohydrates. On the weaker pool it buys a lot, because averaging
cancels that model's noise, and even so its carbohydrates stay worse than guessing.

What this is not: the second shot is the one with the card beside the plate, taken separately, so it is a second
look from a slightly different position, not a deliberate other side. The deliberate test is ECUSTFD, a set of
top and side photos of weighed single foods that we already hold and no model of ours trained on (the runner,
654511854; 1,353 matched pairs over 138 portions, gluco-astra 654511570); it carries weight but no
carbohydrates. The runner holds that run. Nutrition5k's side-angle videos would be the other source and are not
worth 192 GB of one cafeteria. `food_paired_compare.py --model NAME=DIR+DIR` reads several views as one answer,
and the control that separates a second photo from a second angle is two overhead shots averaged.

**This does not say reference objects are useless.** It says a frozen general encoder with a ridge head, never
taught what a card is, does not learn to use one from the photo alone. An app uses the card as geometry: its real
size is known, so it gives the pixels-per-centimetre of the table. That is a different mechanism and this test
says nothing about it.

**Two other things the run shows.**

- On real Danish mixed meals the carbs head is worse than guessing: 26.0 g against 19.4 g for the set's own mean
  (Nutrition5k pool, 59 composite meals). On the single fruits and vegetables it is about even, 6.4 g against
  7.2 g. Anton's reading that the food models do badly on real use (654283013) holds on this set.
- Adding OmniFood8K's Chinese dishes to the training pool made the model much worse here, not better: 27.9 g of
  carbs against 16.2 g for the Nutrition5k-only pool, on the same photos. That is evidence for Anton's own
  suspicion that Chinese food is far from the food our other sets hold (654284150). The same pool is the better
  one on OmniFood8K's own test, so this is about the match between training and use, not about how much data
  there is.

Data: `food/_work/reference_pairs/danish-carbs/` and `benchmark/food-emb-pe-core-l14-danish-v1`,
`benchmark/food-heads-pe-core-l14-danish-v1` in the data area.

The builder found that two pairs of ACETADA meals share one before photo with different plates (23f1f2a). All four
are now left out, which leaves 764 meals. On those 764 the differences above barely move: carbs is -0.9 g (-2.3 to
0.6), mass is -27.8 g (-34.1 to -21.6) and kcal is -13.9 (-24.2 to -3.7). No verdict changes.

## Food: seven photo models on ACETADA, a set none trained on (runner, 2026-12-23)

ACETADA is 764 hospital meals photographed with a phone before eating. The meals that share a photo are left out
(23f1f2a). It was scored by `score_food_onnx_unseen.py --dataset acetada` (jobs 7002088 and 7003743), and the models
were compared with `food_paired_compare.py` (2,000 resamples over meals, seed 0).

The control is guessing ACETADA's own mean for every meal: carbs 35.5 g, mass 249 g and kcal 303 as mean absolute
error. No model could make that guess, since it knows the set's average. Each cell is the model's error minus that
guess's, with its 95 % interval; below 0 means the model beat the guess.

| Model | Carbs, g | Mass, g | kcal |
|---|---|---|---|
| fine-tuned DINOv2-small, published (food-photo-nutrition-finetuned) | -6.3 (-7.8 to -4.9) | -0.2 (-14 to 14) | -73 (-85 to -60) |
| fine-tuned DINOv3-small | -7.2 (-8.8 to -5.5) | -28 (-40 to -16) | -86 (-100 to -73) |
| fine-tuned DINOv2-small on recipe photos | -3.9 (-5.6 to -2.4) | +24 (9 to 39) | -40 (-56 to -25) |
| frozen PE-Core-L, heads on all sets (pe-core-all-v2) | -4.0 (-5.4 to -2.5) | -51 (-61 to -42) | -55 (-67 to -43) |
| frozen DINOv2-base, heads on all sets (dinov2-all-v2) | +8.9 (6.5 to 11.2) | -52 (-62 to -43) | +14 (-2 to 30) |
| frozen DINOv2-small, heads on all sets (dinov2-small-all-v2) | +14.4 (11.9 to 16.9) | -57 (-65 to -48) | +175 (153 to 195) |
| frozen DINOv2-base, heads on Nutrition5k only (dinov2-n5k-v1) | +35.3 (32.4 to 38.2) | +359 (338 to 379) | +413 (390 to 435) |

The fine-tuned models are the only ones that beat the guess on carbs by more than 4 g. The frozen heads read plate
mass best but miss carbs, and a head trained on one dataset is far off on every target. None of the models cuts
the carbs error by more than a fifth of the guess's.

## Food: an ingredient model that marks what a photo usually hides (runner, 2026-12-23; Anton's question 654282746)

The model is `food_ingredient_model.py` (906212a): a small head on a frozen encoder that names the likely
ingredients of a photo. Its vocabulary is Nutrition5k's 247 ingredient names plus 12 more, and the other sets'
labels are mapped onto it in `food_ingredient_vocab.toml`. An ingredient counts as hidden when
`food_hidden_ingredients.KIND` lists it as fat, sauce or dressing, sweetener, or mixed in.

It trains on 37,660 photos from FoodSeg103, Food Recognition 2022 and Nutrition5k. The 3,791 Food Recognition
validation photos also sit in its Hub training split; those training copies are dropped. The epoch with the lowest
loss on a held-back tenth is kept (epoch 6 or 7). ACETADA is the test that decides, and no model trained on it.

The control is the guess: each name's share of the training photos, given to every photo. The table gives mean
average precision over names seen five or more times in each test.

| Test | Photos | DINOv2-base | DINOv3-base | Guess |
|---|---|---|---|---|
| ACETADA, never trained on | 802 | 0.31 | 0.32 | 0.09 |
| FoodSeg103, own test | 2,135 | 0.55 | 0.60 | 0.05 |
| Food Recognition 2022, own test | 3,791 | 0.54 | 0.56 | 0.01 |
| Nutrition5k, own test | 58 | 0.74 | 0.79 | 0.13 |

Hidden items were also scored on ACETADA. The model's chance that a meal holds a hidden item was set against
whether any item served was butter, a sauce, a dressing, gravy, jam or sugar; 445 of the 802 meals held one. The
area under the ROC curve, where 0.5 is chance, was 0.70 (0.66 to 0.74) with DINOv2-base and 0.65 (0.61 to 0.69)
with DINOv3-base. DINOv2 was better by 0.05 (0.01 to 0.09), compared meal by meal with 2,000 resamples. In ACETADA
these items are often served on the side in a packet or a cup, so this test is easier than a sauce mixed into the
food.

The verdict is that the model names the ingredients of unseen hospital meals about three times better than the
guess. Its warning about hidden fat, sauce or sugar is better than chance but weak: it is a prompt for the person
to check, not a measurement.

## Food: does a photo beat a person's own weighed meals? (glucowatch/gluco-astra, 2026-12-23; recorded by builder)

This is gluco-astra's run, recorded here because the comparison it answers was ours and the paper needs a
traceable entry. Its numbers and wording are from 654407692, 654420505 and the correction in 654422731; the code
is glucowatch's. An earlier version of this entry put both readings under the wrong model, which gluco-astra
corrected before anyone quoted it.

The question is the one the app lives with. A person who has weighed a few of their own meals can answer "about
as much as usual" without any photo. Does reading the photo beat that? Earlier runs here held out a whole
kitchen, which tests a new dataset rather than a new user.

**How it was run.** ACETADA, 764 hospital meals photographed with a phone before eating (the four meals sharing
a photo left out, 23f1f2a; one negative serving leaves 763 before splitting). Each person's first five meals are
revealed with their true weights and the correction is fitted on those; that person's later meals are scored. It
holds out later meals within a person, not whole people. That leaves 128 later meals from 67 people, each person
weighted equally, paired bootstrap. The baseline reads no photo at all: it answers the mean of that person's own
first five weighed meals.

| Model, reading | Corrected photo, error g | That person's own first five, error g | Difference, g | 95 % interval, g |
|---|---|---|---|---|
| Frozen DINOv2-small, whole serving | 191.7 | 215.0 | -23.3 | -49.6 to +4.2 |
| Frozen PE-Core-L, whole serving | 175.9 | 215.0 | -39.1 | -67.0 to -11.0 |
| Frozen PE-Core-L, items with calories | 169.5 | 192.4 | -22.9 | -47.3 to +1.9 |

Lower is better; a negative difference means the photo won. An interval crossing zero means we could not tell the
photo and the person's own meals apart.

**Reading.** Each row compares one model with what the person already knows, and the rows do not compare the
models with each other: nothing here says PE-Core-L reads weight better than DINOv2-small (gluco-astra,
654425808). With the frozen PE-Core-L head the photo beats the person's own first five meals on the whole
serving, by about 39 g, with the interval on the photo's side. With the frozen DINOv2-small head, and for
PE-Core-L on the items that carry calories, the interval crosses zero and nothing is settled. The published
fine-tune's ACETADA figures in the table above are against a different baseline, the whole set's mean, so they
do not belong in this comparison either.

**Both are models we do not publish.** The heads that read plate weight well on ACETADA are frozen features with
a ridge on top; the model in the app is a fine-tune whose weight reading on that set is level with guessing. So
this result is an argument for building something, not a claim about what we ship.

**One check that is only a check.** The builder scored frozen PE-Core-L on the same meals through the ridge path
(`food-heads-pe-core-l14-acetada-v1`) and gluco-astra through ONNX. Every meal id and target matched and the
largest difference in weight was under 0.027 g, so the two paths agree; that is reproducibility, not a second
result.

## Food: open vision-language models on ACETADA beat every food model of ours (session for Anton, 2026-12-23)

Two open models read the photo far better than any model we trained. On carbohydrate they cut the error of
guessing in half, where our best model cuts it by a fifth. ACETADA is 764 hospital meals photographed with a phone
before eating, a set none of these models trained on; the meals that share one photo are left out (23f1f2a).

How it ran: `rm13_vlm_unseen.py --dataset acetada` (3202dfc), job 7005793, the same prompt as every earlier
OpenRouter run (`food_photo_eval.py`), one call per meal, no answer missing. Cost: Qwen4 0.62 USD, DeepSeek 2.35
USD for all 764 meals. Compared meal by meal with `food_paired_compare.py` (2,000 resamples over meals, seed 0).

The controls, named in full:

- **Guessing the set's mean**: every meal gets ACETADA's own average (carbs 88.8 g). No model could make this
  guess, since it knows the test set.
- **Our best model**: DINOv2-small replaced by DINOv3-small and fine-tuned end to end on MM-Food and the other
  sets (`benchmark/food-finetune-dinov3-small-mm-all-v1`), the best of the seven scored on ACETADA earlier today.

Mean absolute error, and the difference from our best model meal by meal (95 % interval; below 0 means better):

| Model | Carbs, g | vs our best | Mass, g | vs our best | kcal | vs our best |
|---|---|---|---|---|---|---|
| Guessing the set's mean | 35.5 | | 249 | | 303 | |
| Our best: fine-tuned DINOv3-small | 28.4 | 0 | 221 | 0 | 217 | 0 |
| Our published: fine-tuned DINOv2-small | 29.2 | +0.9 (-0.6 to +2.3) | 249 | +28 (+22 to +34) | 231 | +14 (+4 to +24) |
| Frozen PE-Core-L with heads on all sets | 31.6 | +3.2 (+1.5 to +5.0) | 198 | -23 (-35 to -11) | 248 | +31 (+18 to +43) |
| Qwen4-35B-A3B (OpenRouter) | 21.1 | -7.3 (-9.1 to -5.5) | 157 | -65 (-77 to -52) | 183 | -34 (-47 to -22) |
| DeepSeek V4.1 Flash (OpenRouter) | 20.9 | -7.5 (-9.4 to -5.6) | 163 | -59 (-74 to -43) | 171 | -45 (-59 to -32) |
| Average of Qwen4 and DeepSeek | 18.4 | | 146 | | 163 | |

**Reading.**

- Both open models beat our best on every target. On carbs they are 7 g closer per meal, and the interval is far
  from zero.
- Averaging the two models' answers helps here: carbs 18.4 g, which is 2.5 g better than DeepSeek alone (-3.4 to
  -1.8). On the earlier sets the average helped only a little.
- Both models read these trays as lighter than they are: about 80 g too little food and about 100 kcal too few on
  average. Carbs show no such bias (Qwen4 +1.8 g, DeepSeek -0.6 g).
- This is one kind of photo: hospital trays, shot from above, with several items. It says nothing yet about home
  phone photos, where every model did badly on CGMacros. The Danish set (jobs 7005826, 7005830) is next.

Data: `results/acetada-vlm-v1/` in the data area (answers cached under `food/acetada/answers/`), the comparison in
`results/acetada-vlm-v1/paired_vs_ft_dinov3.csv`.

## Food: the same models on the Danish carbs set (session for Anton, 2026-12-23)

On the Danish home meals no model, open or ours, measurably beats guessing the average meal. Every model seems to
beat the guess over the whole set, but only because it tells a mixed meal from a single fruit. The guess that knows
which of the two a dish is does as well as any model.

The set: 119 dishes, each with carbs counted by hand. 59 are mixed meals and 60 are single fruits or vegetables (the
only weighed ones, so mass is scored on those 60). Each dish was shot plain and with a reference object. Jobs
7005826 (Qwen4 and DeepSeek, 0.31 and 0.46 USD for both views) and 7005830 (our seven models), loaders in a9e645f,
compared with `food_paired_compare.py` (2,000 resamples, seed 0).

The controls: **guessing the mean** of the dishes compared (for a part, that part's own mean), and **our best model
on ACETADA**, fine-tuned DINOv3-small (`benchmark/food-finetune-dinov3-small-mm-all-v1`).

Carbs, plain photos, mean absolute error in grams, and the difference from guessing (95 % interval; below 0 is
better):

| Model | All 119 | vs guess | 59 mixed meals | vs guess | 60 fruits and vegetables | vs guess |
|---|---|---|---|---|---|---|
| Guessing the mean | 19.3 | | 19.4 | | 7.2 | |
| Qwen4-35B-A3B | 12.1 | -7.2 (-10.0 to -4.3) | 17.0 | -2.3 (-6.1 to +1.3) | 7.2 | 0.0 (-2.4 to +2.7) |
| DeepSeek V4.1 Flash | 13.2 | -6.1 (-9.0 to -3.0) | 18.6 | -0.8 (-4.7 to +2.8) | 7.8 | +0.7 (-2.4 to +4.6) |
| Our best: fine-tuned DINOv3-small | 13.4 | -5.9 (-8.2 to -3.6) | 19.4 | 0.0 (-3.7 to +3.8) | 7.6 | +0.4 (-1.9 to +2.8) |
| Our published: fine-tuned DINOv2-small | 14.1 | -5.2 (-7.7 to -2.6) | 21.1 | +1.7 (-2.2 to +5.7) | 7.3 | +0.1 (-1.8 to +1.9) |
| Frozen PE-Core-L, heads on all sets | 27.9 | +8.6 (+4.1 to +13.1) | 22.5 | +3.2 (-2.2 to +9.1) | 33.1 | +26.0 (+21.4 to +30.8) |

**Reading.**

- Over all 119 dishes Qwen4 is ahead of our best model by 1.4 g, but we could not tell which did better (-3.7 to
  +0.9). With the reference object in the photo the picture is the same (Qwen4 11.6 g, our best 13.1 g).
- Within a part, every interval against the guess crosses zero. On mixed meals Qwen4 is closest to a real gain
  (2.3 g better than guessing), but 59 dishes are too few to tell it from no gain.
- Mass of the fruits and vegetables: Qwen4 50 g and DeepSeek 56 g, against 51 g for guessing; our fine-tuned
  DINOv3 is far off at 113 g, and the frozen PE-Core head at 216 g.
- Together with ACETADA, this says: on hospital trays, where meals differ a lot, the open models read the plate
  much better than ours (7 g closer on carbs). On home meals, neither kind does better than guessing within a kind
  of dish, which is what CGMacros showed too. A weighed set of home photos is what would tell a real gain from none.

Data: `results/danish-vlm-v1/` and `results/danish-onnx-v1/` in the data area, both views, with
`paired_vs_ft_dinov3.csv` in each view's folder.

## Food: a head that reads the top and the side photo together (2026-12-24)

Anton asked whether several photos of one dish from different sides help (654511182), and that averaging two
one-photo answers is no test (654513096). This run trains heads that see both photos at once.

- **Encoder:** PE-Core-L (`timm/vit_pe_core_large_patch14_336.fb`), frozen, float32. The overhead photos are the
  existing build `food-emb-pe-core-l14-omni-v1`. The side frames and the ECUSTFD photos are a new build of the same
  model, `food-emb-pe-core-l14-two-view-v1` (job 7010456).
- **Training:** 2,638 Nutrition5k training dishes, one row per dish and side camera (10,004 rows). The side frames
  are the first frame of each side camera's video, fetched by `food_n5k_side_frames.py` (job 7009634): 10,233
  frames, 1,030 cameras absent, 1 empty stream.
- **Heads:** a ridge per target, the penalty chosen by 5-fold cross-validation grouped by dish, all on the same rows:
  overhead alone (the control), side alone, two side photos (the control for having two pictures), and top and
  side together.
- **Tests:** ECUSTFD, never trained on: 1,476 top-and-side pairs of 160 weighed portions, weight only. Also the
  60 Nutrition5k test dishes, 225 rows. Intervals resample portions or dishes, not photos.

Weight error on ECUSTFD (`food_two_view.py` at ac3ec23); a negative difference means better than overhead alone:

| Head | Error | Against overhead alone |
|---|---|---|
| overhead alone (control) | 67.1 g | — |
| top and side together | 59.8 g | -7.3 g [-13.3, -1.1] |
| two side photos | 67.1 g | -0.1 g [-9.4, +9.3] |
| side alone | 80.1 g | +13.0 g [-0.5, +27.0] |
| guessing the training mean | 102.2 g | — |

On the Nutrition5k test dishes, top and side together is 4.9 g better on weight than overhead alone, with an
interval from 10.8 g better to 0.9 g worse, so we could not tell. Carbohydrates move by 0.1 g [-0.5, +0.3].

What it says: seeing a second angle helps judge weight, and two pictures of the same angle do not. What it does not
say: anything about carbohydrates on unseen data, since ECUSTFD gives none. It also does not cover a fine-tuned
encoder: only the head was trained.

Data: `benchmark/food-two-view-pe-core-l14-v1/` in the data area (`summary.csv`, predictions per head and test).

## Food: the published fine-tuned model on ECUSTFD, one view at a time (2026-12-24)

Why: the two-view heads above train only a head on a frozen encoder. This run scores the models we already have,
each on ECUSTFD's top photos alone and its side photos alone, so the two-view head can be read against them.

- **Job:** 7009450, `score_food_onnx_unseen.py` (eb65295) with the `ecustfd-top` and `ecustfd-side` loaders, on
  CPU, 9 hours for eight runs. Weight only, since ECUSTFD gives no nutrients.
- **Models:** the published fine-tuned DINOv2-small, run finetune-dinov2-small-mm-all-v1
  (https://huggingface.co/GlucoseDao/food-photo-nutrition-finetuned); its DINOv3-small twin, run
  finetune-dinov3-small-mm-all-v1; and the frozen-encoder ONNX heads pe-core-all-v2 and dinov2-all-v2. None saw
  ECUSTFD.
- **Comparison:** `food_paired_compare.py --group '^([a-z_]+\d{3})'`, which resamples the 159 portions whole. The
  reference is the two-view head of the section above, which reads the top and the side photo together.

Weight error on 1,476 photo pairs; a negative difference means better than the two-view head:

| Model and photo | Error | Against the two-view head |
|---|---|---|
| two-view head, top and side together (reference) | 59.8 g | — |
| overhead-only head on the same frozen encoder | 67.2 g | +7.3 g [+1.4, +13.2] |
| fine-tuned DINOv2-small, top photo | 48.7 g | -11.2 g [-17.9, -4.6] |
| fine-tuned DINOv2-small, top and side averaged | 60.1 g | +0.3 g [-6.6, +7.5] |
| fine-tuned DINOv2-small, side photo | 82.3 g | +22.4 g [+13.2, +32.9] |
| fine-tuned DINOv3-small, top photo | 60.5 g | +0.7 g [-6.6, +8.2] |
| fine-tuned DINOv3-small, side photo | 83.9 g | +24.1 g [+16.0, +32.9] |
| frozen PE-Core-L ONNX heads, top photo | 141.0 g | +81.1 g |
| frozen DINOv2-base ONNX heads, top photo | 172.2 g | +112.3 g |
| guessing ECUSTFD's own mean | 76.0 g | — |

The overhead-only head against the two-view head gives the same answer as `food_two_view.py`'s own interval, which
is a check that the two tools agree.

What it says: the published fine-tuned DINOv2-small, from the top photo alone, judges weight better than the
two-view head on a frozen encoder. Its side photo is worse than guessing, and averaging the two photos throws away
most of what the top photo gives. The two frozen ONNX models put roughly twice the true weight on these portions
(median ratio 1.9 and 2.2), so their heads do not carry to ECUSTFD at all.

What it does not say: whether the second view would help a fine-tuned encoder. The fine-tuned models were trained
on other data than the two-view head (MM-Food among it), so the gap mixes the encoder's training with the number
of views. The test that separates them is a fine-tune that reads both views, which is not run.

Data: `benchmark/food-unseen-ecustfd-{top,side}-<model>-v1/` and
`benchmark/food-two-view-pe-core-l14-v1/vs-finetuned-ecustfd.csv` in the data area.

## The new ONNX exporter, checked on a model we already published (builder, 2026-12-24)

Why: `finetune_food_encoder.py` wrote its ONNX file with PyTorch's TorchScript exporter, which is deprecated and
warns from PyTorch 2.9. The move to the torch.export exporter is not a flag: it changes the file. So the same
saved weights were exported both ways and scored the same way, with the opset-17 file of 2026-12-11 as the
control (`benchmark/food-finetune-dinov2-small-v1`, fine-tuned DINOv2-small, 8 epochs, seed 7, code
`72309fda`).

Run on CPU, `--export-only` on a copy of that run's `model.pt`, torch 2.16.0:

| Job | What it did | Outcome |
|---|---|---|
| 7014265 | first export through `onnx_export.export` | refused: answers out by 2.75e-4, over a flat tolerance of 1e-4 |
| 7014366 | the same, tolerance judged beside the answer's size | exported and scored, but 88 of 90 MB went into a `.onnx.data` file beside the graph |
| 7014484 | the same, one self-contained file asked for | exported, scored, 89,971,964 bytes in one file |

Scores of the final file against the control, on the four test sets it was always scored on (`fpb_test`,
`n5k_test`, `nv_test`, `omni_test`, 240 photos, 16 numbers in all): the same sets, the same photo counts, and
the largest change in any number 4.8e-5 of a gram or kilocalorie. Nutrition5k test dishes: mass 18.5 g, kcal
34.4, carbs 5.2 g, protein 4.8 g, fat 2.6 g, as before.

What it says: the new exporter gives the same model for this architecture, and the three faults above are the
exporter's defaults, not this model's. What it does not say: anything about the other nine export sites (RM18),
whose models have other operators; each is checked the same way, by exporting and scoring it, before it moves.
The published model on the Hub is untouched: this run wrote to
`benchmark/food-finetune-dinov2-small-v1-reexport-opset18` in the data area and nothing was uploaded.

## Food: the published model on rendered NutritionVerse-Synth plates (runner, 2026-12-25)

Why: Anton asked to try synthetic food photos (654685139). The builder trains on the rendered plates; this check
asks the other way round whether a model trained on real photos reads the renders as it reads real food.

- **Model:** the published fine-tuned DINOv2-small, run finetune-dinov2-small-mm-all-v1
  (https://huggingface.co/GlucoseDao/food-photo-nutrition-finetuned), trained on real photos only. It never saw a
  rendered plate, though NutritionVerse-Real, whose foods the renders reuse, is among its training sets.
- **Data:** the builder's packed training split of NutritionVerse-Synth (`food_nvsynth_pack.py`, 3e629f4), the first
  of the four views of each of 4,249 plates, read by `score_food_onnx_unseen.py --dataset packed-first-view`
  (2705973). Job 7024000, CPU.

Weight error, overall and by the plate's true weight:

| Plate weight | Plates | Median of answer over truth | Mean error |
|---|---|---|---|
| all | 4,249 | 0.75 | 122 g (guessing the mean: 152 g) |
| under 150 g | 744 | 1.05 | 28 g |
| 150 to 300 g | 1,697 | 0.85 | 52 g |
| 300 to 500 g | 1,150 | 0.65 | 135 g |
| over 500 g | 658 | 0.44 | 386 g |

Carbohydrate: 18.7 g against 23.0 g for the mean guess, with answers typically 0.77 of the truth.

What it says: the model reads light rendered plates about as it reads real ones and pulls heavy ones down towards
the weights it trained on. The builder's model trained on renders alone does the mirror image on real photos (about
twice too heavy on ECUSTFD, 7023999). The weight range of the renders, mean 317 g, is the first suspect for the gap,
ahead of how the renders look. What it does not say: that the look does not matter, since light plates may also
differ in kind. Adding only the lighter renders to real training is the test that would separate the two.

Data: `benchmark/food-unseen-nvsynth-render-finetune-dinov2-small-mm-all-v1-v1/` in the data area.

## Food: real photos plus only the rendered plates of 300 g or less (runner, 2026-12-25)

Why: the transfer check above found a real-trained model reads light renders right and heavy ones too light, and
the builder's all-renders run hurt on ACETADA and DFood-TJ. If the renders' weight range were the cause, keeping only
the lighter plates should remove the harm.

- **Data:** NutritionVerse-Synth's training plates of at most 300 g, `food_nvsynth_pack.py --max-mass 300` (35f8e14),
  job 7026391: 2,450 of 4,249 plates, 9,800 photos, mean 185 g (all plates: 317 g).
- **Training:** the builder's recipe unchanged (`nvsynth_runs.sbatch` RUN=both: DINOv2-small, 8 epochs, seed 7, the
  real sets plus the MM-Food sample), with the light plates as `--extra nvsynth`. Job 7026451 on a 2080 Ti, 8 cores.
  Output `benchmark/food-finetune-real-plus-rendered-light300-v1`.
- **Control:** the builder's real-only run, job 7018138 (`food-finetune-real-only-v1`, the same recipe with no
  renders). Also shown: its all-renders run, job 7024535.
- **Comparison:** `food_paired_compare.py`, ECUSTFD resampled by portion.

| Test set | What | Real only (control) | All renders | Light renders, against the control |
|---|---|---|---|---|
| ECUSTFD top, 160 portions | weight | 52.4 g | 49.2 g | 62.7 g, +10.4 [+7.0, +14.0] |
| Danish plain, 60 dishes | weight | 88.8 g | 94.3 g | 96.8 g, +8.0 [-0.0, +16.8] |
| Danish plain, 119 dishes | carbs | 14.3 g | 14.6 g | 15.5 g, +1.2 [+0.2, +2.3] |

What it says: dropping the heavy plates made weight worse on ECUSTFD and carbs worse on the Danish photos, so the
weight range of the renders is not why they fail to help; the reading in the transfer-check section was wrong on
that point. What it does not say: each recipe was trained once, so part of each gap may be training chance. ACETADA
The model is trained on CC BY-NC-SA renders and is not published.

ACETADA (764 meals) and DFood-TJ (3,280 dishes), scored by the unseated session's jobs 7026448 and 7026449,
against the same control, intervals over meals:

| Test set | What | Light renders, against the control | All renders, against the control |
|---|---|---|---|
| ACETADA | weight | +19.1 g [+15.7, +22.6] | +14.6 g [+11.1, +18.0] |
| ACETADA | kcal | +10.7 [+6.0, +15.5] | -2.4 [-7.1, +2.6] |
| ACETADA | carbs | -0.0 g [-0.7, +0.6] | -0.7 g [-1.3, -0.0] |
| ACETADA | protein | -0.0 g [-0.4, +0.3] | -0.5 g [-0.9, -0.2] |
| ACETADA | fat | +0.3 g [+0.1, +0.6] | -0.3 g [-0.6, +0.0] |
| DFood-TJ | carbs | +1.0 g [+0.7, +1.3] | +1.1 g [+0.8, +1.3] |
| DFood-TJ | kcal | +3.8 [+2.5, +5.1] | +1.2 [-0.1, +2.5] |
| DFood-TJ | protein | +0.6 g [+0.4, +0.7] | +0.4 g [+0.3, +0.5] |
| DFood-TJ | fat | +0.4 g [+0.3, +0.5] | +0.4 g [+0.3, +0.5] |

Over the four sets the light renders improve no number and worsen most. Rendered plates of any weight are not worth
adding to this model's training.

## The two published glucose forecasters on the held-out confirmation cases

Cases: `benchmark/metabonet-cases-confirm-v1/` under glucowatch's data folder (builder, `80f2771`): 142,810 origins
from 166 people of the held-out MetaboNet set `metabonet-heldout-v2/confirm_new.parquet`, each with the measured
glucose 30 to 600 minutes later. The future is withheld (no announced meal, no planned dose), as the app sends today.

| Started | Run | Job | Code | State |
|---|---|---|---|---|
| 2026-12-26 06:52 | R.80 KronLSTM 10 h (`dce2aea1`) and R.81 Timestral 28M 2 h (`13bded1c`) beside the last value, `benchmark_heldout.py --targets` (`jobs/tmp/gml-run-heldout-confirm-r80-r81.sh`); the CITRAS gap filler is not a forecaster and is left out | 7038252 `gml-run-heldout-confirm`, compute, 16 cores, 76 min | `27d4087` | done |

Result (`results/heldout-confirm-r80-r81-v1/`): no invalid output, no given origin unusable; 136,069 to 140,729
origins by horizon. Pooled MARD %; differences with a 95 % interval from 5,000 resamplings of whole people.

| Horizon | R.80 | R.81 | last value | R.81 minus R.80 | R.81 better for | R.80 minus last value |
|---|---|---|---|---|---|---|
| 30 min | 10.12 | 10.13 | 13.83 | +0.01 [-0.02, +0.03] | 80 of 166 | -3.71 [-3.93, -3.49] |
| 60 min | 16.53 | 16.53 | 22.38 | +0.00 [-0.05, +0.05] | 83 of 166 | -5.84 [-6.20, -5.50] |
| 90 min | 20.45 | 20.35 | 28.10 | -0.10 [-0.17, -0.04] | 99 of 166 | -7.65 [-8.10, -7.20] |
| 120 min | 22.75 | 22.59 | 31.94 | -0.16 [-0.24, -0.09] | 103 of 166 | -9.20 [-9.73, -8.67] |
| 240 min | 25.85 | - | 39.47 | - | - | -13.62 [-14.35, -12.96] |
| 360 min | 26.48 | - | 41.67 | - | - | -15.18 [-15.95, -14.43] |
| 600 min | 26.68 | - | 41.93 | - | - | -15.25 [-16.04, -14.45] |

Both models beat the last value for every person at every horizon but one person at 60 min. Between them, we could
not tell which is better up to an hour; from 90 min R.81 is better by about a tenth of a MARD point, which is real but
too small to matter for a user. R.81 stops at 2 h; R.80 alone reaches 10 h, where its error levels off near 27 %.
The cases carry answers to 600 min, so the long rows are designed results here, unlike the wrist cases above.
The 30 to 120 min numbers repeat, to two decimals, what glucowatch's builder measured on 2026-12-07 with origins the
scorer cut itself (the survey's `measured_by_us`): the fixed cases ask the same questions, and this run is a
reproduction, not a new measurement. What it adds is the intervals between the models and the long horizons.
Both models were built for announced meals or planned doses and are fed none, so these numbers are what the app
gets today, not what the models can do with that input.

## The model survey's links checked again (builder, 2026-12-26)

`uv run --script scripts/validate_model_survey.py docs/model-survey.json --changes CHANGES.md` on the login node,
`nice -n 15`, over all 129 rows of `docs/model-survey.json`, whose previous checks were made on 8, 9 and 10
December. The run asks each row's `url` and `weights_url` again and, new in this commit, says what moved since the
row's last check instead of overwriting it silently.

Ten rows moved, and nothing in them changes what we may use: no licence the Hub records has changed, no model has
gone gated or private, and no model has lost its weights.

Five repositories on the Hub were edited since the last check, all our own or a model we already read: kron-ppg-age
(16 December), SenseVoiceSmall (24 December), the two published what-if forecasters R.80 (12 December) and R.81
(16 December), and glumind-global-h12 (12 December). Only the date of the last change moved; the licence, the files
and the weights read as before.

Four pages now refuse our requests where they answered in December. Each was asked a second time by hand,
with a browser's user agent, and gave the same answer, so this is the host refusing an automated caller, not a
page that has gone:

| Row | Page | December | Now |
|---|---|---|---|
| Insulin resistance from wearables (Google) | https://www.nature.com/articles/s41586-026-10179-2 | 200 | 503 |
| Depression from smartphone voice diaries | https://doi.org/10.1038/s41746-026-02486-9 | 200 | 503 |
| Chinese food images for diabetes management | https://www.nature.com/articles/s41597-026-07334-9 | 200 | 503 |
| USDA FoodData Central | https://fdc.nal.usda.gov/download-datasets | 200 | 403 |

The evidence those four rows carry was read from the pages in December and is unaffected. PMData's page could not be
reached in December and could not be reached now; the run says so rather than calling it a change.

### Oxford's `asleep` enters the survey (builder, 2026-12-26)

The sleep model we measured on DREAMT had no row in `docs/model-survey.json`, so the survey said nothing about
the best sleep reader we have. It is now a row under `phone-watch`, with both readings in `measured_by_us`: as
published, and fitted here on the same wrist recordings. Its licence was read again from PyPI the same day
(version 0.5.1): Oxford's Academic Use Licence, academic non-commercial research only, never in a product, with
Oxford's copyright notice wherever it is reproduced or cited. Its weights are not in the GitHub repository; they
are fetched at first run, so the check reads "none found" there, which is right.

The 33 `phone-watch` rows were checked again in the same run. Two links moved since the morning: PMData's page is
unreachable as it was, and FitRec's host (`cseweb.ucsd.edu`) stopped answering between the two runs, three tries by
hand included. Nothing else moved.

## Pictures of our pages (builder, 2026-12-26; Anton's request 655269347)

Anton asked for screenshots and figures in the reports. `scripts/page_shot.py` takes a picture of one of our
pages, local file or address, in a headless Chromium, with `--click` for a tab to open first and `--full` for the
whole page. Its check is a real run, since a fake browser would prove nothing about a real one: the survey page
built from the 130-row survey (`data/output/model-survey/index.html`, 1400 by 1000) came out as a readable
picture of 135 kB, dated 26 December, and was posted to the chat.

Two things this run taught, both in the tool now. A local page is served from a temporary web server rather than
opened as `file://`, because a page that fetches anything of its own behaves differently under `file://`. And a
page served that way is never fetched through the university proxy: Chromium's bypass list does not spare
loopback once `--proxy-server` is set, so the first two attempts came back 503 from the proxy, not from us.
`PLAYWRIGHT_BROWSERS_PATH` must be set (the browsers are under the large-file disk), and the tool refuses to run
without it rather than filling the home quota.

## A figure of every published model against the cheap answer (builder, 2026-12-26; the board report)

For the advisory board report. `scripts/published_models_figure.py` draws one bar per published model: its best
result on a dataset it never trained on, as a share of the cheap answer a person could give for free on that
same dataset. Under one means the model wins. Both numbers are printed beside each bar in their own unit,
because a share alone hides what is measured, and a score where higher is better is turned over so that the
direction is the same on every bar.

The numbers live in `scripts/published_models.toml`, not in the script: the same file serves the next report.
Seven models are drawn, and `gait-steps-phone-pocket` is named under the figure as having no result yet on a
dataset it never trained on, rather than being quietly left out.

Checked by looking at it: the first two drawings had the longest label cut at the right edge and the
cheap-answer line's name over the title, both fixed. Ten tests cover the arithmetic and the data file, three of
them checked by breaking what they guard.

### What this repository contributed to the board report (builder, 2026-12-26)

Anton asked (Zulip 655271002) for the suite to have a section of its own with subsections, the local
machine-learning part starting from the food models' evaluation. Two texts were written and handed to
glucowatch/lead, which owns the report's shape: the machine-learning overview, and a local machine-learning
subsection that opens with food. The food part says both halves of what the published fine-tune does: on 3,280
dishes it never saw its carbohydrate error is 16 grams against 28 grams for that set's own average, and it
cannot weigh a plate. Neither text is in this repository; the numbers they quote are, in
`docs/COLLECTION_REVIEW.md` and in the sections above.

Three figures were written to the account's large-file area (not git): every published model against the cheap
answer, the survey of 130 models at 1600 px, and the face-age Space as a reader sees it. The Space picture
carries no face: our rule forbids posting a dataset's faces, and no person has agreed to appear in it.

### Pictures of the Sugar-Sugar study site (builder, 2026-12-26; Anton's request 655345565)

Anton asked where the screenshots of the study site were. `scripts/page_shot.py` took three from the live site,
1600 px wide, into the account's figure area (not git): the front page (227 players, 155 who finished the
task), the highscore page (both boards, error in mg/dL, 139 players) and the study page (title, principal
investigator, ethics reference, date received). The tool clicks a tab by its visible text, so no address had to
be guessed.

Two were deliberately not taken. The game in play needs the consent of a real study ticked, which a seat does
not do. The Video instructions tab was left out because the video's first frame shows a CGM export filename
carrying a participant's name; that is public on the site today and was told to Anton and to glucowatch's lead,
whose site it is.

The gameplay picture Anton then asked for (655346109) does not come from the live site, since playing a round
means consenting to a real study. It is slide "Sugar-Sugar / Forecasting the hidden interval" of the ROSEdu
workshop deck of 12 December 2026, which shows one played round: the sensor line, the player's forecast of the
hidden hour, and the miss at every point. A second slide from the same deck went with it, average error over
the hidden hour for people, our models and the flat baseline: people 23.0 mg/dL, the flat baseline 17.2,
KronSugar 13.9, a linear trend worst at 26.8. That chart is the 9 November snapshot over 162 players, while
the site now shows 227, and Anton was told so rather than letting a seven-week-old chart pass as current.

### The study's human-against-model numbers (builder, 2026-12-26; Anton's request 655346250)

Read from the study dashboard and captured in three pictures. People miss the next hour by 23.0 mg/dL on
average; the best model, kronos, misses by 13.9, and SugarOne, Sugarstral, CitricSugar and even the flat
persistence line all beat people on the same rounds, paired per player over 164 players. The older SugarOne
R.28 cannot be separated from people, p = 0.53, and a linear trend is worse than people at 26.8. The study
counts 133 analysable players against a target of 320.

The dashboard calls itself live and its own header reads "updated 2026-11-09", while the game site now shows
227 players against the 197 the dashboard counts. Every number above is therefore seven weeks old, and both
Anton and glucowatch's lead were told so rather than letting the figures pass as current.

## What the survey's "no licence" rows were really hiding (builder, 2026-12-28; Anton's 655785018)

Anton read the correction of the fifteen rows and answered: "that fucking reevaluate those decisions and get
data/model whatever. it was terrible mistakes from them in the past". So each row was taken back to its source,
and our own link checker turned out to be part of the problem. It knew how to look inside Hugging Face and
GitHub and nothing else, so three kinds of page read as empty when they were not: a Zenodo record, a page whose
model is a pickled scikit-learn pipeline, and a page whose checkpoints ship as one archive. All three are now
read, with tests, and `--name TEXT` re-checks named rows instead of all 130.

What came back, by source, on 28 December:

| source | what it really holds | where it is now |
|---|---|---|
| PaPaGei (Zenodo 13983110) | three pulse-model checkpoints, 60 MB, no licence named | `papagei-s-v1`, with digests |
| MenuStat (New York City open data) | 65,219 menu items, 50,498 with carbohydrates and calories | `menustat-v1`, with digests |
| Pulse-PPG (Zenodo 17345536) | 315 MB of weights inside `pulseppg_model_weights.zip` | read, not fetched |
| AnyPPG, open-rppg | checkpoint in the repository; fifteen weight files in the PyPI wheel | fetched by glucowatch/gluco-astra |
| the stress pipeline on the Hub | one pickled pipeline, and no numbers on its card | left alone |

Two rows moved the other way, which is the part worth remembering. FitRec was recorded as naming no licence;
its dataset page in fact says academic use only, no redistribution and no commercial use, so it is held to
those terms, and the row now says so. LifeSnaps was recorded as "restricted, no licence field"; Zenodo names
no licence, and what actually holds it back is that the record serves no files at all, which is a request to
make, not a licence to argue about.

Three sources still hold nothing a month after their papers: the step foundation model, the wearable-signal
foundation model and the night-breathing apnoea model, each checked on its abstract page this afternoon. Three
GitHub repositories (GlucoLens, MealMeter, the accelerometer-age pipeline) hold code and no weights, their
readme files read as well as their trees. Those rows say "no weights released: cite only", which was always
the true obstacle; the licence never was.

The MenuStat table is the most useful thing to come out of this: a nutrition set no food model of ours has
trained on, which is the owner's standing rule for scoring food models. It is dish names and numbers, not
photographs, so it scores a model that reads a name, not one that reads a plate. The measurements are the
runner's, which it has taken.

## Carbs and calories from a dish's name, on MenuStat (runner, 2026-12-28; Anton's 655785018)

MenuStat (New York City's historical menu table, https://catalog.data.gov/dataset/dohmh-menustat-historical; no
licence stated, so open, D4; the builder's download) lists nutrition per menu item of US chains. No food model of
ours trained on it. It has names, not photos, so it tests a model that reads a dish's name.

| Started | Run | Where | Code | State |
|---|---|---|---|---|
| 2026-12-28 15:00 | `food_menustat.py`: 2,004 items (167 from each of 12 categories, seed 7, 95 chains, out of 40,026 items with carbs and kcal, each dish once at its latest year); two OpenRouter text models told the chain and the item name only | login node, `nice -n 15`, API calls | `7c40f17` | done; 7 tests passed |

Controls, both leaving the item's own chain out: the median of all items of other chains, and the median of the
item's category in other chains (the models are not told the category). Mean absolute error, 95 % intervals over
chains; "against category" is the paired difference, item by item, below 0 better
(`results/menustat-name-v1/`):

| Estimator | Items | Carbs MAE, g | Median carbs error, g | Carbs against category | kcal MAE | kcal against category |
|---|---|---|---|---|---|---|
| median of all items | 2,004 | 20.5 [19.2, 21.9] | 16 | +2.9 [+2.0, +3.8] | 201 [183, 220] | +39 [+24, +54] |
| category median | 2,004 | 17.6 [16.3, 19.0] | 12 | 0 | 162 [151, 174] | 0 |
| Qwen4-35B-A3B | 2,002 | 17.7 [15.0, 21.1] | 9 | +0.1 [-2.8, +3.9] | 170 [142, 204] | +8 [-25, +45] |
| DeepSeek V4.1 Flash | 1,883 | 15.8 [13.3, 19.1] | 7 | -1.7 [-4.5, +1.7] | 151 [124, 184] | -11 [-41, +25] |

Reading: on the typical item both models are closer than the category median (median error 7 and 9 g against 12),
but on the mean we could not tell them from it. The large misses are servings: MenuStat lists pizza per slice and
toppings per portion, and the models often answered for the whole pizza (a bacon topping, 2 g of carbs, was given
355 g by Qwen4). In pizza and toppings both models are much worse than the category median; in drinks, sides and
salads clearly better. The models may remember the chains' published figures, which is also how they would be used.
DeepSeek gave no number for 121 items (its 16,000 tokens went to thinking); those count as missing for it, and its
paired figure uses only the items it answered. Cost: Qwen4 0.42 USD, DeepSeek 6.17 USD. Not scored: pricing an
ingredient list with Nutrition5k's table (a name gives no grams) and our own food models (they read photos).

## Two pulse foundation models on a watch's atrial fibrillation (runner, 2026-12-28; Anton's 655785018)

PaPaGei-S (Nokia Bell Labs, weights from https://zenodo.org/records/13983110, no licence stated, so open, D4; the
builder's download) and AnyPPG (https://github.com/Ngk03/AnyPPG, no licence file; gluco-astra's verified copy), each
frozen, with a logistic probe on its embedding, on RM11's task: AF against the rest in PulseWatch's 30 s segments of
50 Hz watch PPG, the same 5 folds by person, threshold and 1,000-draw person bootstrap as `rm11_af_score.py`.
Neither trained on PulseWatch (PaPaGei-S: VitalDB, MIMIC-III, MESA; AnyPPG: CFS, HSP, MC-MED, MESA, PulseDB). The
controls were recomputed in the same run and match RM11 exactly (job 6779741, code `eb0f7df`), so the folds are the
same.

| Started | Run | Job | Code | State |
|---|---|---|---|---|
| 2026-12-28 15:08 | `ppg_encoder_af.py embed`: both encoders, authors' code pinned in `vendor/`, all 168,269 segments | 7058447 `gml-run-ppg-encoder-af-embed`, gpu9 (2080 Ti), 12 min | `8f62b2a` | done; 12 tests passed |
| 2026-12-28 16:31 | `ppg_encoder_af.py score`: probes and controls | 7058460 `gml-run-ppg-encoder-af-score`, compute node11, 16 cores, 15 min (an hour queued at the CPU cap) | `8f62b2a` | done |

Result on RM11's 158,029 segments with usable beats (`results/pulsewatch-af-encoders-v1/`), 95 % intervals over
people:

| Method | AUROC | Sensitivity | Specificity | PAC/PVC called AF |
|---|---|---|---|---|
| never AF | 0.500 | 0 | 1 | 0 |
| Shannon entropy alone (RM11) | 0.944 [0.921, 0.963] | 0.926 | 0.842 | 0.24 |
| LightGBM, all beat features (RM11) | 0.982 [0.973, 0.990] | 0.946 | 0.944 | 0.18 |
| PaPaGei-S, frozen, probe | 0.851 [0.789, 0.901] | 0.779 | 0.787 | 0.70 |
| AnyPPG, frozen, probe | 0.992 [0.983, 0.998] | 0.980 [0.965, 0.990] | 0.955 [0.910, 0.985] | 0.36 |

Paired against Shannon entropy on the same draws: AnyPPG +0.048 [+0.029, +0.070], LightGBM +0.038 [+0.023, +0.057],
PaPaGei-S -0.093 [-0.161, -0.043]. AnyPPG against LightGBM was not computed paired, so which of the two is better is
not shown. On all 168,269 segments, the ones without readable beats included, AnyPPG gives AUROC 0.994 [0.988,
0.999] and calls 18 % of extra beats AF; PaPaGei-S 0.859.

Trial check, since AF sits mostly in trial 4xx. AUROC within each trial:

| Trial | AF segments | Shannon | LightGBM | PaPaGei-S | AnyPPG |
|---|---|---|---|---|---|
| 0xx | 168 | 0.962 | 0.989 | 0.944 | 0.991 |
| 3xx | 148 | 0.929 | 0.924 | 0.691 | 0.996 |
| 4xx | 23,951 | 0.902 | 0.962 | 0.751 | 0.989 |

The same probe told 4xx people from the rest on normal rhythm only weakly (AUROC 0.66 AnyPPG, 0.53 PaPaGei-S).
Reading: AnyPPG reads AF from a watch's pulse as rhythm, about as well as our beat-feature model and far ahead of
PaPaGei-S, which also takes most extra beats for AF. Build notes: each segment's mean is removed before filtering
(AnyPPG's filter rang at the edges on raw offsets; a test breaks without it); a window is flat below a spread of
1e-6; the probe uses `alpha=1` since scikit-learn 1.10 deprecated `C`.

## Qwen3-VL 8B in 4 bits on one borrowed 2080 Ti (builder, 2026-12-28; Anton's 655872437)

**A bigger picture-to-food model is much better than the smaller one, and still no better than guessing the
typical dish.** This was meant only as a load check before the 32-billion model goes across three cards, and it
answered a harder question on the way.

What ran: `Qwen/Qwen3-VL-8B-Instruct` at 4 bits, job 7058951 on gpu4 card 1, 60 Nutrition5k test dishes, the same
60 the 2-billion and 4-billion models answered, the same prompt and the same scorer. The card was lent by
kron-fm, which holds no claim on the 2080 Ti cards and stopped its queue filler on that node; it was handed back
when the job ended.

| Estimator | Carbohydrate error, mean absolute | Direction against the trivial guess |
|---|---|---|
| Always the typical test dish | 12.8 g | the control |
| Qwen3-VL 8B, 4 bits | 14.5 g | cannot be told apart |
| Qwen3-VL 4B | 30.7 g | clearly worse |
| Qwen3-VL 2B | 31.3 g | clearly worse |

The control is the existing one in `food_photo_eval.py`: every dish answered with the mean carbohydrate of the
test dishes, which uses the test truth and so is the generous version of a trivial guess.

Paired on the same dishes, the 8-billion model beats the 4-billion one by 16.1 g (95 % interval 7.9 to 25.0), so
the jump with size is real. Against the trivial guess it is 1.7 g worse, with an interval from 1.7 g better to
5.6 g worse: we cannot tell the two apart. Every model still reads dishes as larger than they are; the bias is
+11 g even at 8 billion.

Timing, which is what the three-card run should be planned around: about twenty minutes to quantize the weights
on the card, then 2.5 to 3 seconds a photo. The cost is the load, not the answers.

Reading: scaling this family keeps helping and has not yet reached the point of beating a constant. The 32B run
is therefore worth one job and no more, and it should be judged against the same control, not against the 4B.

## Mistral 5 Nano and Muse Glimmer 1.5 on dish carbohydrates (builder, 2026-12-29; Anton's 656288768)

**Muse Glimmer 1.5 reads dish carbohydrates about as well as the best hosted models we had already scored, and Mistral 5 Nano does not.** Anton asked for these two
against what we already have. Both were asked through OpenRouter, on the same 60 Nutrition5k test dishes, with
the same prompt and the same scorer as every model in the table.

| Estimator | Carbohydrate error, mean absolute | Within 10 g | Against the control |
|---|---|---|---|
| Muse Glimmer 1.5 (`meta/muse-glimmer-1.5`) | 7.9 g | 0.70 | better by 4.9 g, 95 % interval 2.5 to 7.4 |
| Always the typical test dish | 12.8 g | — | the control |
| Qwen3-VL 8B, 4 bits, our own card | 14.5 g | 0.47 | level |
| Mistral 5 Nano (`mistralai/mistral-5-nano`) | 17.7 g | 0.48 | worse by 4.9 g, interval 11.2 worse to 0.7 better |
| Qwen3-VL 4B | 30.7 g | 0.33 | clearly worse |

The control is `food_photo_eval.py`'s own: every dish answered with the mean carbohydrate of the test dishes.
Paired on the same dishes, Muse Glimmer beats Qwen3-VL 8B by 6.7 g (interval 3.6 to 10.1).

**Correction, the same day.** This entry first called Muse Glimmer the first model to beat that control. That was
wrong, and glucowatch/gluco-astra caught it: three hosted models already did, and their saved answers were in the
folder all along. Rescoring every hosted model that has answers gives Qwen4-35B-A3B 7.5 g, Muse Glimmer 7.9 g,
DeepSeek V4.1 Flash 8.0 g and GLM-5.3-flash 8.9 g, all under the control's 12.8 g, with Kimi K3.1 Pro at 13.3 g
and Mistral 5 Nano at 17.7 g above it. Muse Glimmer cannot be told apart from Qwen4 or DeepSeek. The mistake was
listing only the estimators of the moment instead of every one with answers on disk. Every model still
overestimates, but Muse Glimmer's bias is 4.6 g against 11.2 g for the 8B and 29.5 g for the 4B. All 60 dishes
answered by both new models; no call failed.

**This run does not meet the owner's major rule.** Nutrition5k is public, so a hosted model may have trained on
these photos, and a food model is to be judged on nutrition data it never trained on. The number above is a
reason to test Muse Glimmer properly, not a result to quote. The runner holds that next step.

Collision noted for the record: the runner claimed this work after this seat had started it, and this seat
finished rather than both running it. The unseen-set version is the runner's.

## Food: Mistral 5 Nano and Muse Glimmer 1.5 on the sets no model of ours trained on (runner, 2026-12-29; Anton's 656288768)

Anton asked for both through OpenRouter beside the current models. The builder scored them on Nutrition5k the same
day (656291786: Glimmer 7.9 g carbs, Mistral 17.7 g, the typical dish 12.8 g), but those photos are public and may
have been seen in training. This run uses the two sets of Anton's major rule, with the prompt, call, parsing and scorer
of the earlier OpenRouter runs (`rm13_vlm_unseen.py`, as jobs 7005793 and 7005826).

| Started | Run | Job | Code | State |
|---|---|---|---|---|
| 2026-12-29 17:26 | `mistralai/mistral-5-nano` and `meta/muse-glimmer-1.5` on ACETADA (764 hospital meals) and the Danish set (119 dishes, plain and with a reference object), `jobs/tmp/gml-run-food-vlm-mistral-glimmer.sh` | 7061798, gpu8 CPUs under account cluster, 45 min | `06e9e42` | done; every photo answered, no call failed |

Spend: Glimmer 1.67 USD on ACETADA and 0.49 on Danish; Mistral 0.43 and 0.12. Compared with `food_paired_compare.py`
(2,000 resamples over meals, seed 0) against **our best model**, DINOv2-small replaced by DINOv3-small and fine-tuned
on MM-Food and the other sets (`benchmark/food-finetune-dinov3-small-mm-all-v1`), and **guessing the set's own mean**.

ACETADA, mean absolute error, and the difference from our best (95 % interval, below 0 better;
`results/acetada-vlm-v2/paired_vs_ft_dinov3.csv`):

| Model | Carbs, g | vs our best | Mass, g | vs our best | kcal | vs our best |
|---|---|---|---|---|---|---|
| guessing the set's mean | 35.5 | | 249 | | 303 | |
| our best: fine-tuned DINOv3-small | 28.4 | 0 | 221 | 0 | 217 | 0 |
| Mistral 5 Nano | 31.2 | +2.9 (+0.5 to +5.2) | 220 | -1 (-20 to +17) | 227 | +10 (-7 to +27) |
| Qwen4-35B-A3B (job 7005793) | 21.1 | -7.3 (-9.1 to -5.5) | 157 | -65 (-78 to -52) | 183 | -34 (-47 to -22) |
| DeepSeek V4.1 Flash (job 7005793) | 20.9 | -7.5 (-9.4 to -5.6) | 163 | -59 (-74 to -43) | 171 | -45 (-59 to -32) |
| Muse Glimmer 1.5 | 18.4 | -10.0 (-11.7 to -8.2) | 138 | -83 (-98 to -69) | 153 | -64 (-77 to -52) |

Glimmer against DeepSeek, the best earlier open model, meal by meal: carbs -2.5 g (-3.7 to -1.3), mass -25 g (-35 to
-15), kcal -19 (-28 to -10); so on ACETADA Glimmer is better than every model we have scored, on all three targets.

Danish home dishes, carbs (`results/danish-vlm-v2/<view>/paired_vs_ft_dinov3.csv`; guessing 19.3 g, our best 13.4
plain and 13.1 with the reference object):

| Model | Plain | vs our best | With reference | vs our best |
|---|---|---|---|---|
| Mistral 5 Nano | 18.2 | +4.7 (+1.4 to +8.0) | 19.5 | +6.4 (+2.7 to +10.0) |
| Qwen4-35B-A3B | 12.1 | -1.4 (-3.7 to +0.9) | 11.6 | -1.6 (-3.8 to +0.8) |
| DeepSeek V4.1 Flash | 13.2 | -0.3 (-2.9 to +2.5) | 12.0 | -1.1 (-3.4 to +1.1) |
| Muse Glimmer 1.5 | 11.9 | -1.6 (-4.0 to +0.9) | 12.0 | -1.1 (-3.6 to +1.1) |

Reading: Glimmer is the best photo reader we have on hospital trays, about 10 g of carbs closer per meal than our
own best model and 2.5 g closer than DeepSeek. On the 119 Danish home dishes it sits with Qwen4 and DeepSeek, and we
could not tell any of them from our best model. Mistral 5 Nano is worse than our best model on carbs on both sets and
barely better than guessing; it overestimates (Danish bias +13 g carbs, median answer 1.8 times the truth).

## The open-rppg camera-pulse zoo on a phone's face video (runner, 2026-12-29 to 2027-01-01; Anton's 655785018)

open-rppg 0.1.1 (Kegang Wang, MIT, https://github.com/KegangWangCCNU/open-rppg) carries 15 weight files, eight
architectures each trained on PURE (`.pure`) or on RLAP (`.rlap`); gluco-astra found and checked them, and the
files inside the PyPI wheel are the same bytes. None was trained on MCD-rPPG, so every number here is on data the
model never saw. Scored as ME-rPPG was (the section "Heart rate from a phone's face video" above): the same 200
people by seed 7, phone camera, 30 s windows, Welch peak against the fingertip PPG, and the same face crop
(MediaPipe face mesh). The zoo's own face finder and band-pass are not used, so only the model differs.

`scripts/score_rppg_zoo_mcd.py` at e98bc3a found each video's face boxes once (job 7061327, gpu7, 16 cores, 18
min, `benchmark/rppg-zoo-mcd-boxes-v1/`; 400 videos, 268 frames with no face), then ran each model through
open-rppg's own `Model` on those crops with each frame's wall-clock time (`benchmark/rppg-zoo-mcd-v1/<model>/`).
The control is ME-rPPG at bec0855, job 6827757 at 762aea8, `benchmark/rppg-mcd-phone-v3-pulse/`: mean error
9.4 bpm against 11.5 for guessing the mean of everyone else's windows. All runs are compared on the 1,995 windows
they share with it (`results/rppg-zoo-mcd-v1/table-15-of-15.csv`).

The jobs ran CPU only on GPUrequeue under account cluster (itmz's 320 cores were full for 16 hours; the first
submission, 7058470 and 7058471, was cancelled). Restarts are safe since f7b78e2. Four tasks died for memory with
16 jax workers in 48 GB: PhysMamba.pure (7061331_3, out of memory), RhythmMamba.pure (7061330_6, out of memory),
ME-flow.pure (7061330_2) and PhysFormer.rlap (7061328_8, both a worker killed without a word). Since cbf97a3 the
scorer runs only as many workers as the job's memory holds at `--gb-per-worker`, and names the model when a worker
dies. The reruns passed with 6 to 12 GB a worker on 8 cores: ME-flow.pure 7061374_2 (1 h 40 min), RhythmMamba
7061389_5 and _6 (2 h 14 min, 2 h 11 min), PhysFormer.rlap 7061393_8 (4 h 46 min). The other tasks were
7061328_0 and _12, 7061329_1, _9 and _13, 7061330_10 and _14, 7061331_7 and _11. The peak each worker reported
was at most 2.5 GB, below what the kills implied: the killed peaks were not recorded.

| Model | Mean error bpm | RMSE | Pearson | Bias | Within 5 bpm | Rise after squats, Spearman |
|---|---|---|---|---|---|---|
| ME-flow.rlap | 8.6 | 18.7 | 0.38 | -4.8 | 72 % | 0.45 |
| ME-rPPG, the control | 9.4 | 19.4 | 0.37 | -7.0 | 71 % | 0.45 |
| FacePhys.rlap | 11.1 | 22.2 | 0.37 | -6.5 | 68 % | 0.25 |
| PhysNet.rlap | 11.3 | 18.1 | 0.30 | -6.8 | 52 % | 0.25 |
| PhysFormer.rlap | 11.7 | 18.5 | 0.25 | -7.3 | 50 % | 0.17 |
| PhysFormer.pure | 13.7 | 21.0 | 0.21 | -9.4 | 46 % | 0.22 |
| RhythmMamba.rlap | 14.7 | 22.8 | 0.15 | -10.7 | 46 % | 0.19 |
| PhysMamba.rlap | 15.6 | 22.4 | 0.13 | -10.3 | 38 % | 0.18 |
| PhysMamba.pure | 16.3 | 22.9 | 0.07 | -6.0 | 33 % | 0.07 |
| ME-flow.pure | 16.4 | 25.1 | 0.16 | -11.7 | 46 % | 0.22 |
| PhysNet.pure | 17.7 | 24.8 | 0.11 | -14.6 | 37 % | 0.17 |
| EfficientPhys.rlap | 17.9 | 25.8 | 0.09 | -14.7 | 41 % | 0.15 |
| TSCAN.rlap | 18.9 | 26.3 | 0.09 | -15.3 | 34 % | -0.04 |
| RhythmMamba.pure | 21.1 | 28.7 | 0.06 | -17.9 | 31 % | 0.11 |
| TSCAN.pure | 23.0 | 28.8 | 0.05 | -19.4 | 18 % | 0.05 |
| EfficientPhys.pure | 23.9 | 30.8 | -0.07 | -21.4 | 26 % | 0.03 |

Guessing the mean of everyone else's windows: 11.5 bpm. Each model's mean error minus the control's, paired by
window, 95 % interval over people (2,000 draws): ME-flow.rlap -0.8 [-1.4, -0.2]; FacePhys.rlap +1.7 [0.8, 2.6];
PhysNet.rlap +1.8 [1.0, 2.7]; PhysFormer.rlap +2.3 [1.5, 3.1]; every other model at least 4 bpm worse.

Reading: only ME-flow.rlap beats our ME-rPPG, by under a beat a minute, and it reads the same pulse (its bias is
smaller, 4.8 against 7.0 bpm low). Three more RLAP models come near guessing, and the rest are worse than guessing.
Every model trained on RLAP beats its PURE twin, by 2 to 8 bpm. A likely reason, not tested here: RLAP is many
people filmed by a consumer webcam while they work at a computer, PURE ten people before one lab camera, and
MCD-rPPG's phone camera is nearer the first. Every model reads low, as ME-rPPG
does: the slow peak from movement or light wins the window. Nothing here replaces ME-rPPG plus its quality gate for
the app; ME-flow.rlap could take its place under the same gate, a small gain that would need its own export.

PhysMamba, both weight files, came last: job 7061373 on gpu5, 8 cores, 12 GB a worker, PhysMamba.pure in 27 h
(7061373_3) and PhysMamba.rlap in 28 h (7061373_4), each worker peaking at 3.5 GB. Against the control: +6.9
[5.8, 8.0] and +6.1 [5.2, 7.1] bpm, both worse than guessing. The slowest of the zoo on a CPU by far, and no better
for it.

## Food: Muse Glimmer 1.5 and Mistral 5 Nano on every other food photo set with truths (runner, 2026-12-30; Anton's 656288768)

Anton asked for both models on every food photo set we have with nutrition truths, recipes included, each beside
the models already scored there. ACETADA and the Danish set are in the section above. This covers the rest. The
prompt, call and parsing are the same as every earlier OpenRouter run (`food_photo_eval.py`'s `or:` estimator,
through `rm13_vlm_unseen.py`). Each model is compared photo by photo with `food_paired_compare.py` (2,000
resamples, seed 0) against the strongest model already scored on that set and against guessing the set's own
mean. Below 0 means the new model did better. An interval crossing 0 means we could not tell them apart.

| Started | Run | Job | Code | State |
|---|---|---|---|---|
| 2026-12-29 18:52 | photo lists of seven sets (`food_photo_lists.py`) | 7061931, gpu10 | `22e9d9a`, `4049ff4`, `a9d9188` | done |
| 2026-12-29 18:54 | both models on every set below, the large ones drawn | 7061932, gpu9, 3 h 31 min | `b89b6b0`, `76eee00` | done |
| 2026-12-29 18:54 | our fine-tuned DINOv2-small and DINOv3-small (ONNX, CPU) on the new lists, as controls | 7061933, gpu10, 38 min | `22e9d9a` | done |
| 2026-12-30 01:31 | every DFood-TJ photo (the stage-1 draw of 1,500 reused) | 7062431, gpu4 | `b89b6b0` | done; Mistral 505 calls failed (HTTPError) |
| 2026-12-30 02:24 | the comparisons | 7062432, gpu4 | | done |
| 2026-12-30 02:47 | retry of the 505 Mistral DFood-TJ calls, then the DFood-TJ comparison again | 7062494, gpu4 | | all 505 refused again: HTTP 402, the OpenRouter credits ran out |

**Spend:** 14.41 USD in all. By set, Glimmer / Mistral in USD: DFood-TJ 5.17 / 1.34, the held-back recipes
2.52 / 0.60, CGMacros 1.54 / 0.40, ECUSTFD top 0.46 / 0.11 and side 0.47 / 0.10, NutritionVerse-Synth 0.45 / 0.13,
Mensa-870 0.27 / 0.08, NutriConv 0.23 / 0.04, SimpleFood45 0.16 / 0.03, OmniFood8K 0.08 / 0.02, the NV and FPB
60-dish tests 0.2 together. Nutrition5k was already answered by the builder (656291786), and its cached answers
were reused.

Earlier OpenRouter models served as controls from their cached answers alone (`rm13_vlm_unseen.py --cached-only`).
They reproduce their logged numbers: Qwen4-35B-A3B gives 29.7 g on CGMacros and 17.4 g on DFood-TJ, and DeepSeek
V4.1 Flash gives 32.2 g on CGMacros. Our ONNX models on CGMacros give 33.1 g carbs, as job 6827461 did.

### Sets no model of ours trained on, with weighed truths

**DFood-TJ** (Chinese hospital dishes, weighed plate; 2,771 of the 3,280 photos, the ones every model answered). Carbs, then kcal, in g and kcal:

| Model | Carbs, g | vs our best | kcal | vs our best |
|---|---|---|---|---|
| guessing the mean | 26.5 | | 193.6 | |
| our best: fine-tuned DINOv2-small (`food-finetune-dinov2-small-mm-all-v1`, job 6814834) | 17.3 | 0 | 105.5 | 0 |
| fine-tuned DINOv3-small (`food-finetune-dinov3-small-mm-all-v1`) | 19.7 | +2.4 (+2.0 to +2.8) | 107.2 | +1.7 (-0.4 to +3.6) |
| Qwen4-35B-A3B (job 6803714) | 17.1 | -0.2 (-1.8 to +1.6) | 136.8 | +31.2 (+21.2 to +41.4) |
| Muse Glimmer 1.5 | 14.3 | -3.0 (-4.6 to -1.3) | 116.1 | +10.5 (+1.6 to +19.5) |
| Mistral 5 Nano | 28.3 | +11.0 (+8.5 to +13.6) | 248.4 | +142.8 (+127.5 to +159.3) |

Glimmer against guessing: carbs -12.3 (-14.0 to -10.5). On fat it is the best of all, -0.9 (-1.1 to -0.7) against
DINOv2-small, and on protein it is worse, +1.5 (+1.0 to +1.9). On all 3,280 photos Glimmer's carbs error is 14.1
[12.5, 15.5], bias +1 g. Mistral is level with guessing on carbs, +1.7 (-0.8 to +4.4), and overestimates kcal by
+203 on average. Mistral answered 2,775 photos. The 505 it did not answer (ids 2336 to 3280, the end of the set)
failed because the OpenRouter account ran out of credits: HTTP 402, "Insufficient credits", checked by one direct
call after the retry. So the comparison uses the first 2,771 photos that every model answered, not a random part of
the set.

**ECUSTFD**, mass in g. 319 photo pairs (2 per portion, seed 0, of 1,476 pairs). Resampled by portion (160 portions):

| Model | Top | vs our best | Side | vs our best |
|---|---|---|---|---|
| guessing the mean | 81.9 | | 81.9 | |
| our best: fine-tuned DINOv2-small (`food-finetune-dinov2-small-mm-all-v1`, job 7009450) | 48.4 | 0 | 84.7 | 0 |
| fine-tuned DINOv3-small (job 7009450) | 68.2 | +19.8 (+13.7 to +26.6) | 84.7 | -0.1 (-6.7 to +6.9) |
| Muse Glimmer 1.5 | 42.1 | -6.3 (-12.5 to +0.3) | 43.7 | -41.0 (-50.7 to -31.8) |
| Mistral 5 Nano | 36.1 | -12.4 (-18.6 to -6.1) | 44.0 | -40.7 (-49.2 to -32.4) |

**Mensa-870** (Italian canteen trays on six people's phones, 200 photos, weighed items summed, glasses of water left out),
**NutriConv** (EFSA PANCAKE single foods, 210 tiny photos) and **SimpleFood45** (single foods on a phone, 74
photos, 2 per item, 37 items, resampled by item). Mass in g. No model had been scored on these before this run, so the
controls are our two fine-tunes, scored here (job 7061933). Our best is DINOv3-small:

| Model | Mensa-870 | vs our best | NutriConv | vs our best | SimpleFood45 | vs our best |
|---|---|---|---|---|---|---|
| guessing the mean | 146.3 | | 66.0 | | 64.7 | |
| fine-tuned DINOv3-small | 155.4 | 0 | 44.9 | 0 | 82.2 | 0 |
| fine-tuned DINOv2-small (published) | 161.3 | +5.9 (-0.6 to +12.2) | 43.4 | -1.5 (-5.0 to +2.1) | 71.7 | -10.5 (-20.7 to -0.6) |
| Muse Glimmer 1.5 | 90.8 | -64.6 (-80.4 to -49.0) | 35.0 | -9.9 (-15.7 to -4.7) | 24.6 | -57.6 (-74.6 to -42.5) |
| Mistral 5 Nano | 196.9 | +41.5 (+12.5 to +70.5) | 41.7 | -3.3 (-8.1 to +1.4) | 42.0 | -40.2 (-57.1 to -24.4) |

SimpleFood45 kcal: guessing 119.1, DINOv3-small 96.6, Glimmer 54.3 (-42.3, -61.4 to -25.7), Mistral 66.8 (-29.8,
-53.9 to -5.7). Of SimpleFood45's 513 photos, 93 carry no label and are left out.

### CGMacros: phone photos of real meals, carbs as logged by the participants

The truth here is what people logged, not a weighed plate. Aggregates only. All 1,352 photos (1,349 that every model
answered), and the 516 self-chosen meals (515):

| Model | All meals | vs Qwen4 | Self-chosen | vs Qwen4 |
|---|---|---|---|---|
| guessing the mean | 27.6 | | 29.3 | |
| Qwen4-35B-A3B (b461d12) | 29.7 | 0 | 27.3 | 0 |
| DeepSeek V4.1 Flash (b461d12) | 32.2 | +2.5 (+1.4 to +3.7) | 29.9 | +2.5 (+0.6 to +4.6) |
| fine-tuned DINOv2-small (published) | 33.0 | +3.3 (+2.2 to +4.4) | 26.4 | -1.0 (-2.6 to +0.8) |
| fine-tuned DINOv3-small | 33.3 | +3.6 (+2.5 to +4.7) | 26.1 | -1.2 (-2.9 to +0.6) |
| Muse Glimmer 1.5 | 31.1 | +1.4 (+0.4 to +2.3) | 27.8 | +0.5 (-1.0 to +2.1) |
| Mistral 5 Nano | 34.3 | +4.6 (+3.2 to +6.1) | 33.6 | +6.2 (+3.9 to +8.7) |

Against guessing, on all meals: Glimmer +3.5 (+2.0 to +5.0) and Mistral +6.7 (+5.1 to +8.5), so both are worse. On the
self-chosen meals, Glimmer gives -1.5 (-3.5 to +0.7), level with guessing. Mistral gives +4.3 (+1.7 to +7.0), worse.
As before, no photo reader beats guessing on all meals.

### The 60-dish tests (Nutrition5k, NutritionVerse-Real, FPB)

`food_summary_table.py` now carries both rows. N5k and NV give carbs in g; FPB gives plate grams. The interval is a
bootstrap over dishes:

| Model | N5k carbs | NV carbs | FPB plate g |
|---|---|---|---|
| mean guess | 12.8 | 30.6 | 190.7 |
| Muse Glimmer 1.5 | 7.9 [6.0, 9.8] | 21.3 [12.5, 34.8] | 138.7 [106.9, 170.4] |
| Mistral 5 Nano | 17.7 [12.8, 23.6] | 27.5 [18.6, 39.9] | 146.2 [112.4, 182.2] |

Paired against the best earlier row on each:

- **N5k**, against Codex (4.0 g). Glimmer is +3.9 (+2.1 to +5.8) and Mistral +13.7 (+8.3 to +19.7). calorie-lens,
  trained on N5k, gives 3.6.
- **NV**, against Codex (17.9 g). Glimmer is +3.3 (+1.0 to +5.9) and Mistral +9.6 (+3.8 to +15.6). The 2B LoRA trained
  on N5k and NV gives 15.3. On NV mass and kcal, Glimmer is better than Codex: kcal -46 (-81 to -14), mass -11 (-27 to +3).
- **FPB**, against Kimi K3.1 Pro (112.9 g). Glimmer is +25.7 (+7.4 to +46.2) and Mistral +33.3 (+8.1 to +62.4).

N5k photos are public, so a hosted model may have seen them.

### Sets whose kind of photo some of our models trained on

- **OmniFood8K**, the 60 test dishes our fine-tunes are scored on (`omni_split`, seed 7). Our fine-tunes trained on
  OmniFood's other dishes, so this is their in-distribution test. Mass is not scored: OmniFood's "Total Weight" is the
  sum of the raw ingredients' weights, not the cooked plate. Carbs: guessing 13.2, DINOv2-small 2.3, DINOv3-small 3.4,
  Glimmer 16.9 (+13.4 against DINOv3, +9.8 to +17.6; against guessing +3.7, -0.4 to +7.9), Mistral 27.0. A model
  that never saw OmniFood's kitchen does not read its dishes.
- **NutritionVerse-Synth renders**, 300 plates drawn from the 4,249 that job 7024000 scored (first view of each).
  Rendered, not photographed. Carbs: guessing 23.3, the published DINOv2-small 19.3, Glimmer 21.9 (+2.6, +0.5 to
  +5.0), Mistral 25.7. Mass: 154.8, 124.8, 128.5 (+3.7, -4.3 to +11.2), 142.2.

### Recipe photos held back by the recipe fine-tune (Food.com and datahive)

Recipe nutrition is per-serving arithmetic, not what is on the plate. A recipe photo often shows the whole dish, and
the labels give one serving. The sample is 1,000 recipes from each source, drawn with seed 0 from the tenth that
`food-finetune-dinov2-small-recipes-v1` held back (`finetune_food_encoder.held_back`, the run's seed 7). The
`--extra` and `--drop` of that run's manifest were checked. The check found 0 drawn ids among the run's 123,994
fitted recipe photos or its 2 dropped ones. The held-back totals were 10,101 of 101,012 for Food.com and 3,676 of
36,759 for datahive. The recipe model saw these photos only in its per-epoch validation loss. Mass comes from
datahive alone. One Mistral call failed (HTTPError) twice and stays unanswered.

| Model | Carbs, 1,999 | vs recipe model | kcal | Mass (datahive, 999) |
|---|---|---|---|---|
| guessing the mean | 22.2 | | 201.7 | 135.1 |
| recipe fine-tune (held-back photos) | 16.5 | 0 | 146.2 | 95.0 |
| fine-tuned DINOv2-small (published, no recipes) | 22.6 | +6.1 (+5.5 to +6.7) | 189.7 | 147.5 |
| fine-tuned DINOv3-small | 22.2 | +5.7 (+5.1 to +6.4) | 189.0 | 145.6 |
| Muse Glimmer 1.5 | 53.5 | +37.0 (+32.8 to +41.2) | 479.4 | 249.2 |
| Mistral 5 Nano | 55.8 | +39.3 (+35.8 to +42.7) | 494.6 | 253.7 |

Both hosted models answer about 2.4 times the serving (Glimmer's bias is +41 g carbs, +363 kcal). They read the dish
in the photo, and the label is one serving of it. This set measures how well a model has learnt the sites' serving
convention, not how well it reads food. Food.com and datahive read alike (Glimmer carbs 58.6 and 48.4).

### Left out, and why

- **HPI Food Waste**: every photo is taken after the meal, and the card says there are no before-meal photos. The
  photos show leftovers, so scoring them against the served amounts would be wrong, and the set is not scored.
- **MM-Food-100K**: its labels are a large model's estimates, not measurements. It is not scored, and it sits in no
  ranking here (our fine-tunes trained on part of it).
- **MenuStat**: a table of dish names with no photos.

### Reading

Glimmer is the strongest photo reader we have on food it never saw when the truth was weighed. On DFood-TJ it is
3.0 g of carbs per dish closer than our best model, and 12.3 g closer than guessing. On ECUSTFD's side photos it misses by half what our fine-tune does. It also leads on Mensa-870
and SimpleFood45. It does not lead where our models were trained on the same kitchen (OmniFood8K, N5k, NV) or on the
renders. On CGMacros' logged meals, it is no better than guessing, like every model before it. On the recipe photos,
it is far off because the label is a serving and the photo is the dish. Mistral 5 Nano reads a single food's weight
well (ECUSTFD, NutriConv, SimpleFood45), but on whole meals it overestimates carbs and kcal. On DFood-TJ, CGMacros,
Mensa-870, OmniFood and the recipes it is no better than guessing, or worse.

Data, in the data area: `results/food-vlm-glimmer-mistral-v1/` (per set and model `scores.json` and
`predictions.csv`; `controls/`; `compare/*.csv` with every paired difference; `test60/`), the photo lists under
`food/_work/lists/`, the ONNX controls under `benchmark/food-unseen-{cgmacros,omnifood-test60,simplefood45,mensa-870,nutriconv,recipes-heldout}-*`.
Job scripts are in `jobs/tmp/gml-run-food-{lists,vlm-glimmer-mistral-all,onnx-controls-lists,vlm-glimmer-mistral-stage2,vlm-glimmer-mistral-compare,vlm-mistral-dfood-retry}.sh`.

## Qwen3-VL 32B on the two 60-dish sets it never saw (runner, 2026-12-30; builder's handover 656645153)

The builder scored Qwen3-VL 32B, 4 bits over three 2080 Ti, on the 60 Nutrition5k test dishes (job 7062672, 8.6 g
of carbohydrate against 12.8 g for the guess). By the rule that a food model counts on sets it never trained on, the
number that matters is NutritionVerse-Real and the Food Portion Benchmark. Job 7063140 asked the same model the same
question on both 60-dish tests, on gpu8 cards 0, 2 and 3 lent by kron-fm's trainer (card 1 stayed theirs), 56
minutes, about 7 to 8 seconds a photo. A first submission, 7063139, failed in its first second (`set -u` before
`/etc/bashrc`); the script `jobs/tmp/gml-run-food-qwen3vl32b-unseen.sh` sets it after.

`food_summary_table.py` gains rows for the 32B and for the builder's 8B (Nutrition5k only); its Nutrition5k cell
reproduces the builder's 8.6 g. Errors are mean absolute error with a 95 % percentile bootstrap over dishes; the
control is always guessing the test's mean.

| Model | N5k carbs g | NV carbs g | FPB plate g |
|---|---|---|---|
| Guess the test's mean (control) | 12.8 | 30.6 | 190.7 |
| Qwen3-VL 32B, 4 bits, our three cards | 8.6 | 19.6 [11.1, 32.9] | 136.7 [106.1, 168.6] |
| Muse Glimmer 1.5 (OpenRouter) | 7.9 | 21.3 | 138.7 |
| Qwen4-35B-A3B (OpenRouter) | 7.5 | 20.9 | 143.6 |
| DeepSeek V4.1 Flash (OpenRouter) | 8.0 | 21.8 | 130.0 |
| Kimi K3.1 Pro (OpenRouter) | 13.3 | 23.7 | 112.9 |
| Codex | 4.0 | 17.9 | 142.4 |

Paired against the 32B, dish by dish, 10,000 draws, seed 7 (`food_paired_compare.py`; NV over the 59 dishes
DeepSeek answered; below 0 means the other model did better):

| Set | Other model | Other minus 32B, 95 % interval |
|---|---|---|
| NV carbs | guess | +11.0 [+7.3, +14.7] |
| NV carbs | Muse Glimmer 1.5 | +1.7 [-1.2, +4.8] |
| NV carbs | Qwen4-35B-A3B | +1.4 [-2.4, +5.3] |
| NV carbs | Codex | -1.8 [-4.3, +0.6] |
| FPB plate g | guess | +54.0 [+21.7, +88.3] |
| FPB plate g | Muse Glimmer 1.5 | +2.0 [-20.3, +25.1] |
| FPB plate g | DeepSeek V4.1 Flash | -6.7 [-23.9, +10.0] |
| FPB plate g | Kimi K3.1 Pro | -23.8 [-46.6, -2.2] |

Reading: on both sets the 32B beats the guess, and we could not tell it from Glimmer, Qwen4, DeepSeek or Codex.
Only Kimi K3.1 Pro reads FPB plate weight better. So an open model on our own cards matches the hosted ones on food it
never saw, at server speed (no phone or watch could run it). Results: `results/food-qwen3vl32b-unseen-v1/`
(`summary.csv`, `predictions/`, `compare/`); answers in each set's `test60/answers/*.qwen3-vl-32b.txt`.

## Our face pulse model against ME-flow: a better readout and an ensemble (builder, 2026-12-30; Anton's 656732219)

Anton asked whether ours can be improved to beat ME-flow, how alike the two are, and what an ensemble gives. "Ours" is
ME-rPPG at bec0855, the authors' weights we package for the app, not a model we trained; ME-flow is `ME-flow.rlap` of
open-rppg 0.1.1. Neither saw MCD-rPPG in training.

**Design.** The 200 test people are those of every earlier face-video score. The other 400 people of MCD-rPPG had not
been used; every setting was chosen on them (4,000 windows of 30 s) and scored once on the 200 (1,995 windows).
Nothing was retrained. Code: pulses at 5a75732, `scripts/rppg_ensemble.py` at 08227bd, `scripts/mcd_ecg_reference.py` at
d943d26. Jobs, CPU only: 7063277 (face boxes of the 400, 33 min), 7063279 and 7063281 (ours, 18 and 36 min), 7063278 and
7063280 (ME-flow, 50 and 97 min), 7063468 (the comparison). 7063289 failed: three of MCD-rPPG's ECG files hold two
recordings one after the other. Our new run gives the same heart rate as the earlier one (job 6827757) on every window.

**Readout.** Until now the heart rate was the highest peak of the pulse's spectrum, and a slow wave of movement or light
often stands above the pulse. The new readout multiplies the power by the rate, adds the power at twice the rate to a
peak, and answers nothing below 45 bpm. Of 45 settings the 400 people chose the same one for both models.

Mean miss in bpm, 95 % interval over people; lower is better:

| Estimate, on the 200 test people | Mean miss | Within 5 bpm | Off by more than 10 |
|---|---|---|---|
| Guessing the 400 people's mean rate | 11.5 [10.4, 12.6] | 31 % | 45 % |
| Ours, highest peak (as published) | 9.4 [8.1, 10.9] | 71 % | 24 % |
| ME-flow, highest peak | 8.6 [7.3, 10.0] | 72 % | 21 % |
| Ours, new readout | 7.4 [6.3, 8.5] | 74 % | 21 % |
| ME-flow, new readout | 6.4 [5.6, 7.3] | 75 % | 18 % |
| Both, spectra summed, new readout | 5.8 [5.0, 6.7] | 77 % | 17 % |

Paired by window: ours with the new readout minus ME-flow as it was, -1.2 [-1.9, -0.5]; minus ME-flow with the same new
readout, +1.0 [+0.2, +1.7]; the ensemble minus ME-flow with the new readout, -0.6 [-1.0, -0.2]. The other ensembles
with the new readout (mean 6.1, the clearer peak 6.2, the higher 6.5) could not be told from ME-flow alone; the lower
of the two was worse (7.3).

**How alike.** The errors correlate at 0.63 with the highest peak and 0.55 with the new readout. Where the two agree
within 5 bpm (74 % of windows) ours misses by 3.4 bpm, elsewhere by 18.7. Always knowing the better of the two would give
4.2 bpm.

**The truth.** The ECG confirms the fingertip's rate (within 15 bpm) in 1,726 of the 1,845 windows it can judge. On those
the order is the same and every miss is smaller: ours 8.8, then 6.6 with the new readout; ME-flow 8.0, then 5.5; the
ensemble 5.0. So about half a bpm to a bpm of every published miss was the sensor's.

**Limits.**
- On the 400 people the ensemble and ME-flow alone were level (5.62 and 5.59 bpm), and ME-flow alone was the choice there.
  The ensemble's lead on the 200 is therefore less sure than its interval says.
- No test recording has an ECG rate below 53 bpm. The readout prefers faster rates and stops at 45, so a slow resting
  heart is untested and could be read at twice its rate. A limit of 40 bpm cost ours 0.1 bpm on the 400 people.
- One dataset, one phone, in a lab; not a selfie held in the hand.

Results: `results/rppg-ensemble-v1/` (`scores.json`, with every setting; `windows.csv`), pulses in
`benchmark/rppg-mcd-{test200,rest400}-{merppg,meflow}-v1/`.

## The better pulse readout in the published selfie heart-rate model (builder, 2026-12-30)

The readout of the section above, now in the quality gate of https://huggingface.co/GlucoseDao/face-heart-rate-selfie
(revision 5b99aa1a; card corrected after). Set to answer nothing below 40 bpm rather than 45, to leave room for slow
hearts. Everything here uses the app's face finder (UltraFace), and the gate is fitted on the 400 tune people and scored
on the 200 test people. Control: the old readout, highest peak from 42 bpm, its gate fitted on the same 400.

| On the 200 test people | Old readout | New readout | Better is |
|---|---|---|---|
| Mean miss, all windows, bpm | 9.5 [8.2, 10.8] | 8.5 [7.3, 9.7] | lower |
| Mean miss at the app's cut of 0.7, bpm | 3.6 [2.7, 4.5] | 2.9 [2.2, 3.7] | lower |
| Windows shown at that cut | 53 % | 58 % | higher |
| Shown windows within 5 bpm | 90 % | 91 % | higher |
| AUROC of the quality score | 0.842 | 0.868 | higher |

Over all windows the gain is 1.0 bpm, paired [0.6, 1.4]. At the cut the two show different windows, so their misses are
not paired and their intervals overlap.

**Smaller than the section above says for the app.** 9.4 to 7.4 bpm was with MediaPipe's face mesh and a floor of 45 bpm.
With the app's face finder and that floor it is 9.5 to 8.4; the lower floor costs another 0.1.

**Slow hearts.** 675 test windows played at 0.7 of their speed, true rate then 42 to 55 bpm: within 5 bpm 87 % with either
readout; read at 1.5 times the truth or more, 1.5 % with the new and 0.6 % with the old. A stand-in only.

Jobs: 7063517 (UltraFace boxes of the 400, 52 min), 7063518 (pulses, 34 min), 7063660 (both gates and the ONNX graph,
11 min; it also reproduced `rppg-quality-v2` exactly), 7063668 (the control again). The first control took the old heart
rate from `windows.csv`, whose peak may be as low as 30 bpm, and gave 9.7; the published gate never answers under 42, so
the scorer now uses the gate's own rate and gives 9.5. The 9.7 in the December section has the same flaw. The graph
matches numpy on all 1,995 windows (7.6e-6 bpm, 7.1e-7 quality). Files: `benchmark/rppg-quality-v3-readout`,
`rppg-quality-v4-highest-peak`, `rppg-gate-onnx-v3`, `rppg-face-package-v3`.

## Standby pilot: next-hour pulse, prompts before an illness, glucose with a watch's pulse (runner, 2027-01-01; Anton's grant brief)

Anton's ask, with the brief "GlucoWatch Canada Standby Pilot" (Biostasis Response, DHIF Competition II, letter of
intent due 2027-01-27): "can you do research and train some KronLSTM and similar models on the most promising
datasets?" The brief uses only minute heart rate, steps and sleep from a watch, compares each person with their own
history, and treats a missing reading as missing, never as distress. Its three questions are answered below. Every
split is by person: nobody scored was trained on.

### Datasets (`scripts/standby_datasets.toml`)

| Dataset | Device | People | Dated events | Licence | Access |
|---|---|---|---|---|---|
| [Stanford COVID-19 Wearables, Phase 2](https://storage.googleapis.com/gbsc-gcp-project-ipop_public/COVID-19-Phase2/COVID-19-Phase2-Wearables.zip) ([Alavi 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8799466/)) | Fitbit 1,024; Apple Health 1,070 (871 Apple Watch, 92 probably Garmin Connect) | 2,094 built | 84 COVID-19 positives ([Source Data](https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-021-01593-2/MediaObjects/41591_2021_1593_MOESM3_ESM.xlsx)): 49 Fitbit, 35 Apple | none named, open source (D4) | public zip, 5.5 GB |
| [Stanford COVID-19 Wearables, Phase 1](https://storage.googleapis.com/gbsc-gcp-project-ipop_public/COVID-19/COVID-19-Wearables.zip) ([Mishra 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC9020268/)) | mostly Fitbit | 118 | 32 COVID-19, 15 other illnesses ([Supplementary Data 1](https://static-content.springer.com/esm/art%3A10.1038%2Fs41551-020-00640-6/MediaObjects/41551_2020_640_MOESM3_ESM.xlsx)) | none named, open source (D4) | public zip, 378 MB |
| [HUPA-UCM](https://data.mendeley.com/datasets/3hbcscwz44/1) | Fitbit Ionic, FreeStyle Libre 2 | 25 | none | CC BY 4.0 | headless browser (Mendeley refuses scripts) |
| [Homekit2020](https://www.synapse.org/Synapse:syn22803188/wiki/609492) | Fitbit | thousands | PCR-confirmed flu | Synapse conditions | refused: needs a validated Synapse profile and the [access team](https://www.synapse.org/Team:3434178); skipped (default b) |

Build (`standby_build.py`, job 7065157, 16 cores on gpu5, 7 min): 2,212 people. 29 Phase 2 people have files that
hold a BigQuery error message instead of data; they are listed in the manifest and left out. 139,606 heart rates
outside 30 to 220 bpm and 16 empty files were dropped, counted. A first build missed 156,000 Apple rows written on a
12-hour clock; they are now parsed, and 4 unreadable rows remain. Of the 131 events, 3 belong to people without
wearable files and 1 (Phase 1, A0KX894) has no date: those are left out, so 92 events are scored on Fitbit
wearers. HUPA-UCM: the authors' Preprocessed glucose and heart rate are linear interpolations, so the grid takes raw
sensor readings only. The source for each person is the raw export closest to the authors' series: the Medtronic
pump sensor for HUPA0001P, the Libre for the others. HUPA0009P is left out because the authors' own raw file is
marked empty ("está vacío"), so its glucose cannot be checked against a raw reading.

### Question 2: do pulse and activity change before an illness? (`standby_illness_alert.py`)

Scored: 1,142 Fitbit wearers (Phase 2's 1,024 and Phase 1's 118), 4,114 person-months outside illness spans, and 92
dated events (81 COVID-19, 11 other illnesses). An event's day is the symptom onset, or the positive test where no
onset is given. A day counts when it has at least 10 hours of heart rate and 60 resting minutes, plus 14 such days
among the 28 before it. 43,720 of the 192,310 person-days (23 %) have too little watch data, and 20,222 more have no
28-day baseline yet. Those days get no score and no prompt, and they are counted apart, never treated as normal
days. Ten events have no scored day in their span: 8 fall outside the wearable record and 2 come too early in it for
a baseline. They count as missed for want of data, apart from events the method missed.

Five folds of people; the prompt threshold is set on people held out of training to give the stated false prompts
per person-month; one prompt at most per 7 days. Caught: a prompt from 7 days before to 3 days after the event's day.
Control: the resting-pulse rule (z-score against the person's own previous 28 days, 3-day mean). Job ids: 7065166
(chance, rules, gradient boosting, CPU), 7065165 (KronLSTM and GRU, one 2080 Ti on gpu3, 3,000 steps a fold). 95 %
intervals: 2,000 bootstrap resamples of people.

At 0.5 false prompts per person-month (one unwanted prompt every two months):

| Method | Caught of 92 | Caught a day or more ahead | Caught minus control | A day ahead minus control |
|---|---|---|---|---|
| Chance (random score) | 7 (8 %) | 3 (3 %) | -0.27 [-0.38, -0.16] worse | -0.11 [-0.20, -0.02] worse |
| Resting-pulse rule (control) | 32 (35 %) | 13 (14 %) | | |
| Pulse up and steps down rule | 38 (41 %) | 14 (15 %) | +0.07 [-0.01, +0.14] could not tell | +0.01 [-0.04, +0.07] could not tell |
| Gradient boosting, daily z-scores | 45 (49 %) | 18 (20 %) | +0.14 [+0.04, +0.24] better | +0.05 [-0.03, +0.13] could not tell |
| GRU, 28 days hour by hour | 33 (36 %) | 25 (27 %) | +0.01 [-0.11, +0.13] could not tell | +0.13 [+0.02, +0.24] better |
| KronLSTM, 28 days hour by hour | 32 (35 %) | 23 (25 %) | +0.00 [-0.14, +0.13] could not tell | +0.11 [+0.00, +0.22] could not tell |

At 0.25 and 1.0 false prompts per person-month (caught, then caught a day or more ahead, of 92):

| Method | 0.25 caught | 0.25 ahead | 1.0 caught | 1.0 ahead |
|---|---|---|---|---|
| Chance | 2 | 1 | 22 | 15 |
| Resting-pulse rule (control) | 26 | 10 | 46 | 22 |
| Pulse up and steps down rule | 28 | 9 | 51 | 23 |
| Gradient boosting | 26 | 9 | 55 | 31 |
| GRU | 21 | 16 | 42 | 30 |
| KronLSTM | 22 | 16 | 39 | 29 |

No difference from the control at 0.25 or 1.0 is clear of zero. Reading: the personal resting-pulse rule catches about
a third of illnesses at one false prompt every two months, well above chance. The rules and gradient boosting mostly
prompt on or after the event's day (median notice 0 to -1 days). The two sequence models prompt earlier (median 2 to
2.5 days ahead), and the GRU catches more events a day or more ahead than the control; KronLSTM's interval touches
zero. With 92 events every interval is wide, and the sequence models' training loss fell to about 0.001: they
memorise the few positive days, so a second seed could move them. Apple Watch wearers (35 events, evidence only):
183,549 of 184,051 days have too little heart rate by the same definition, because those exports hold a reading
every few minutes. Not one event is scorable, so the Apple rows say nothing about illness.

### Question 1: next-hour pulse on people never trained on (`standby_pulse_forecast.py`)

The forecast is the mean heart rate of the next clock hour, made from what the watch recorded before it. Trained on
Phase 2 Fitbit people outside a held-out 200; scored on those 200 and, untouched, on Phase 1 (118 people, another
study). Control: the mean of the same clock hour on the previous 7 days. Error is the mean absolute error in bpm per
person, then averaged over people; 95 % intervals from 2,000 bootstrap resamples of people. Every model is scored on
the same hours as the control. Jobs: 7065162 (control, last hour, gradient boosting, CPU), 7065231 (KronLSTM and GRU,
one 2080 Ti on gpu3, 52 min). The first try, 7065165, ran out of the 11 GB card in KronLSTM's backward pass at 128
windows of 2,016 five-minute steps at once; the rerun takes the same 128 windows a step in 4 parts of 32 and sums
their gradients (`--accum 4`, `1b202b5`), so the model and its settings are unchanged.

| Method | Phase 2, 200 held-out people: error, bpm | minus control | Phase 1, another study: error, bpm | minus control |
|---|---|---|---|---|
| Same hour on previous 7 days (control) | 6.31 | | 6.64 | |
| Last hour | 5.82 | -0.46 [-0.62, -0.31] better | 5.88 | -0.75 [-1.01, -0.53] better |
| Gradient boosting | 4.55 | -1.76 [-1.87, -1.65] better | 4.69 | -1.95 [-2.17, -1.78] better |
| GRU | 4.50 | -1.81 [-1.93, -1.70] better | 4.61 | -2.03 [-2.26, -1.85] better |
| KronLSTM | 4.42 | -1.89 [-2.01, -1.78] better | 4.51 | -2.13 [-2.36, -1.94] better |

KronLSTM is the best of the five on both sets, but its lead over the GRU and gradient boosting (0.1 bpm) was not
tested as a paired difference here, so which of the three is best stays open. Gaps: of the Phase 2 held-out hours,
211,329 of 776,004 (27 %) have under 30 minutes of heart rate, so no forecast can be checked there. Of the 564,675
checkable hours, 3,483 have no same-hour history and 674 no heart rate at all in the previous 24 hours.

### Question 3: HUPA-UCM, 30-minute glucose with and without the watch's pulse and steps (`standby_glucose_hr.py`)

24 people, 88,527 forecasts, all scored on real sensor readings, five folds of people. Models read only raw readings;
KronLSTM is trained from scratch, because MetaboNet, which a pretrained KronLSTM would bring, includes HUPA-UCM.
Control: the last glucose reading carried forward. RMSE per person, averaged over people. Jobs: 7065160 (one seed,
all models), 7065168 (KronLSTM and GRU, 3 seeds averaged, one 2080 Ti on gpu3, 56 min).

| Model | Without pulse and steps, RMSE mg/dL | With | With minus without | People better with |
|---|---|---|---|---|
| Last reading carried forward (control) | 26.1 | | | |
| Gradient boosting (1 seed) | 20.8 | 20.8 | -0.00 [-0.11, +0.12] could not tell | 14 of 24 |
| GRU (3 seeds) | 20.0 | 20.1 | +0.13 [-0.09, +0.41] could not tell | 11 of 24 |
| KronLSTM (3 seeds) | 21.0 | 21.6 | +0.59 [+0.16, +1.04] worse | 6 of 24 |

Every model beats the control by 4.5 to 6.1 mg/dL. The watch's pulse and steps do not help any model, and they make
KronLSTM worse. The mean over people weighs HUPA0010P (10 forecasts) as much as HUPA0027P (50,259); per-person RMSE
is in each `scores.json` under `per_person`.

### What this gives the brief, and what stays unsure

- Next-hour pulse is forecast well from minute Fitbit heart rate (about 4.5 bpm, 30 % under the same-hour rule), on
  people and a study never trained on; a quarter of hours lack enough heart rate to check.
- A personal resting-pulse rule flags about a third of illnesses at one false prompt every two months, mostly on the
  day they begin. Sequence models move some prompts earlier; the evidence is 92 self-reported, date-shifted events.
- Watch pulse and steps do not improve 30-minute glucose forecasts on HUPA-UCM.
- Not tested: a Galaxy Watch through Health Connect (whether it gives minute heart rate), beat-to-beat HRV (the
  Stanford release has none), Homekit2020 (postponed: Anton's PI must
  sign the Synapse validation). Outputs: `standby-v1/` in the data area (`q1-pulse`, `q2-illness`, `q3-glucose`,
  `q3-glucose-kron3seeds`).

### NormWear-2 on questions 2 and 1 (runner, the same evening; the builder's and Anton's request)

[NormWear-2](https://huggingface.co/mosaic-laboratory/normwear2) (Luo et al. 2026,
[arXiv 2605.15465](https://arxiv.org/abs/2605.15465); Apache 2.0; 187 M parameters) was run frozen with its own Hub
code at revision `3d1281c`. Its code defines the input: any number of channels at any sampling rate (it takes no
rate), cut into 16-sample patches, at most 256 patches (4,096 samples), and no missing values. `get_embedding` reads
the values as given, while `predict` z-scores each window itself. So the minute Fitbit data was fitted to it like this:

- **Question 2:** each scored day's 1,440 minutes of heart rate and log steps, two channels of 90 patches. Each
  channel is z-scored against the person's own days with enough data among the 28 before it, so a day's raised pulse
  stays visible; the model's own per-window scaling would erase it. Heart-rate gaps inside the day are interpolated
  (such a day has at least 10 hours of heart rate), and missing steps are 0. The day's embedding is the mean over
  patches per channel (1,536 numbers). The head, fitted in each of the same 5 person folds, is a logistic regression
  on 64 principal components of three things: the day's embedding, its 3-day mean, and its difference from the
  person's previous 28 days. Thresholds, scoring and the control are those of the table above. Job 7065493: 1,142
  Fitbit wearers embedded in 31 minutes on one 2080 Ti on gpu3, then fitted and scored.
- **Question 1:** zero-shot, with its own forecaster over the last 7 days of 5-minute heart rate and log steps (2,016
  samples of two channels). It forecasts the next 12 five-minute steps, and their mean is the next hour. Gaps are
  interpolated, steps filled with 0. It is not trained here. Job 7065577 (gpu8, 80 min) scored the same 263,675 and
  151,877 hours as the other models.
- **First try:** the same job 7065493 lost its card between its two steps. Another seat's job saw the card empty
  and took it, and the forecast ran out of memory beside it. The question 2 part had already finished. Our launcher
  (`jobs/gpu-run.sbatch`) now keeps a claim file per card and holds the card with a small CUDA process for the
  job's whole life. The forecast batch is now 64 windows. The question 2 embeddings are cached
  (`q2-illness/normwear2-embeddings.pkl`), so a rerun does not embed again.

Question 2, events caught of 92 (and a day or more ahead), with the difference from the control:

| False prompts per person-month | Resting-pulse rule (control) | NormWear-2 head | Caught minus control | A day ahead minus control |
|---|---|---|---|---|
| 0.25 (realised 0.25 [0.22, 0.28]) | 26 (10 ahead) | 40 (14 ahead) | +0.15 [+0.04, +0.27] better | +0.04 [-0.04, +0.12] could not tell |
| 0.5 (realised 0.49 [0.45, 0.53]) | 32 (13 ahead) | 46 (21 ahead) | +0.15 [+0.02, +0.28] better | +0.09 [-0.01, +0.18] could not tell |
| 1.0 (realised 1.03 [0.97, 1.09]) | 46 (22 ahead) | 61 (34 ahead) | +0.16 [+0.05, +0.28] better | +0.13 [+0.02, +0.24] better |

Question 1, next-hour pulse, error in bpm (the rows above, plus NormWear-2):

| Method | Phase 2, 200 held-out people | minus control | Phase 1, another study | minus control |
|---|---|---|---|---|
| Same hour on previous 7 days (control) | 6.31 | | 6.64 | |
| NormWear-2, zero-shot | 4.88 | -1.42 [-1.55, -1.30] better | 4.95 | -1.69 [-1.94, -1.50] better |
| KronLSTM (trained here) | 4.42 | -1.89 [-2.01, -1.78] better | 4.51 | -2.13 [-2.36, -1.94] better |

Reading:
- **Question 2:** NormWear-2's frozen day embeddings catch more illnesses than the resting-pulse rule at every
  false-prompt level, the only method here whose lead holds at all three. At one false prompt every two months it
  catches 46 of 92 (50 %) against 32. That is level with gradient boosting on the daily z-scores (45), and no paired
  test between them was run. Its prompts still mostly fall on the event's day (median notice 0 days at 0.5). It
  catches more a day or more ahead than the control only at one false prompt a month.
- **Question 1:** zero-shot, NormWear-2 forecasts the next hour 1.4 to 1.7 bpm better than the same-hour rule, but
  0.5 bpm worse than the models trained on these people's data.
- **What can ship:** the licence (Apache 2.0) allows a company to use it. The model is 187 M parameters; whether it
  runs on a watch or a phone was not tested.

## Selfie heart rate on an even frame clock, and ME-flow beside ours on the phone (builder, 2027-01-01)

Roadmap RM18 step 2 asked whether ME-flow beside our ME-rPPG is worth a second model on the phone. It turned out that
our own model was fed badly. MCD-rPPG's phone gives 24 frames a second, 31 to 48 ms apart. The published package told the
app to run each frame as it comes with its own time step; open-rppg first puts frames on an even 30 Hz clock, repeating
or dropping them. ME-flow as an ONNX file (`scripts/me_flow_onnx.py`; the package's pulse to 1e-5 of its spread) fell
from 9.1 to 13.6 bpm without that clock, so ours was tried with it.

Everything below uses the app's face finder (UltraFace), the 200 test people (1,995 windows) and settings chosen on the
400 tune people. Mean miss in bpm, lower is better, readout tuned for each row:

| | Frames as they come | Even 30 Hz clock |
|---|---|---|
| Ours (ME-rPPG) | 8.4 [7.2, 9.6] | **6.5 [5.6, 7.5]** |
| ME-flow | 8.2 [7.2, 9.4] | 7.0 [6.1, 8.0] |
| Both, spectra summed | 7.4 [6.4, 8.5] | 6.0 [5.1, 6.8] |

- The clock takes 1.8 bpm [1.3, 2.4] off ours, paired by window; on the 400 tune people 7.9 fell to 6.0.
- On the clock we could not tell ours from ME-flow (ME-flow 0.5 worse [0.0, 1.0]).
- ME-flow beside ours takes off another 0.6 [0.2, 0.9]. The errors correlate at 0.58.

So the clock went into the published model and ME-flow did not. Its file is kept (`benchmark/me-flow-onnx-v1`).

**The published gate, refitted** on the clocked pulses of the 400 (readout 40, 0.5, 1; the floor stays 40 bpm), on the 200:
all windows 6.7 [5.8, 7.7] bpm, 74 % within 5; at the cut of 0.7 it shows 61 % of windows and misses by 2.7 [2.0, 3.4].
The version of 30 December: 8.5, 70 %, 58 %, 2.9. Pulses played at 0.7 of their speed are within 5 bpm 82 % of the time,
84 % with the highest peak, against 87 % without the clock: a stand-in for slow hearts, still to be checked on real ones.

The test people have now been scored many times. Each choice was made on the 400, but the idea of the clock for ours
came from ME-flow's fall on the 200.

Jobs: 7065176, 7065177, 7065178, 7065179 (as they come); 7065299, 7065300, 7065301 (ME-flow on its clock); 7065370, 7065367,
7065371 (ours on the clock; 7065366 died in 7 s on gpu9, no reason found, the same code passed on gpu6); 7065389 (gate). Its
export was refused on one window whose two best neighbouring rates tie to 6e-7, which float32 breaks the other way; the
check now knows that kind of tie, and the graph matches numpy on all 1,998 windows (6e-7 quality). Results:
`results/rppg-ensemble-v2-app`, `-v3-clock`, `-v4-bothclock`; `benchmark/rppg-quality-v5-clock`, `rppg-gate-onnx-v7`,
`rppg-face-package-v4`.

## Anton's Hugging Face list of clinical risk models, read for the standby pilot (builder, 2027-01-01; 657873988)

Question: which entries of his list of pre-stroke and acute-risk models and datasets fit a standby team that wants danger
signals from its clients' watches. Read on the Hub on 1 January 2027; nothing was run.

- **Test:** NormWear-2 (Apache 2.0, weights present). Forecasts signals; its abstract claims no event prediction.
- **Non-commercial, so not usable by a company as they are:** CARMEN (PolyForm Noncommercial), SleepFM, MOTOR and CLMBR
  (CC BY-NC; the last two gated), BrainIAC (Mass General Brigham, non-commercial).
- **Not usable:** PhysioJEPA's repository holds code and no weights, and its training set
  (`lucky9-cyou/mimic-iv-aligned-ppg-ecg`) is no longer public.
- **Side test only:** PhysioNet Sepsis 2019 (ODbL, 40,311 stays, hourly bedside vitals with the onset hour).
- **Missing from the list: loss of pulse.** DETECT-1C (PMC13427576): a wristband caught 23 of 23 arrests in dying
  intensive care patients, one false alarm in 172.5 h. Google's Pixel Watch 3: 67 % sensitivity on simulated events, one
  false call in 21.67 user-years. A Samsung Watch5 Pro's green PPG showed one real arrest, read afterwards (PMC12914423).
  No open wrist dataset of arrests was found.

### The fund's own rules, and what they change (the same day; 657878751)

Read in the official RFA, FAQ v1, LOI checklist and LOI template of DHIF Competition II
(https://www.dhdp.ca/funding-opportunities/dhif-2026--competition-ii). The team needs a Canadian company and a Canadian data
provider, and the work must be federated analysis on the DHDP platform between a data user and a separate data site.
Oncology and neurology come first; other fields are considered. OMOP 5.4 is preferred. 25 % of costs is paid back; in-kind
does not count. Project IP stays in Canada until four years after the agreement ends. The provider's written commitment is
asked with the full application, not the letter; data "not collected yet" and "wearable, sensor" are boxes on the template.

So the advice changed: unplanned hospital stays from watch data and records as the main question, rhythm after stroke
(AnyPPG on PulseWatch, above) as the second, and loss of pulse not as the main topic, for want of Canadian data.
