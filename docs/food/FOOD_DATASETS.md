# Food datasets

Written by `uv run --script scripts/food_datasets.py doc`; edit `scripts/food_datasets.toml`, never this file.
Every food dataset we found: what it holds, its licence, whether it is on the cluster, and what blocks it.
Asked by the owner on 2026-12-23: "keep a document somewherre on all dataasets that we found, downloaded,
their properties and blcokers if we failed to do stuff".

"On disk" was measured when this file was written. "Weighed" means a scale gave the grams; any other
label is someone's estimate or a recipe's arithmetic, which did not teach our models portion size.

## Weighed portions (grams from a scale)

| Dataset | Labels | Photos | Setting | Licence | On disk | Our use | Blocker |
|---|---|---|---|---|---|---|---|
| [Food Portion Benchmark (FPB)](https://huggingface.co/datasets/issai/Food_Portion_Benchmark) | weighed-item: mass per item, boxes | about 14,000 files (photos and box labels) | multi-item plates photographed in a lab, Central Asian | CC BY-NC 4.0 | on disk, 23.0 MB | train: training (test classes left out) and the FPB test (60 plates, seed 7) | – |
| [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k) ([paper](https://arxiv.org/abs/2103.03375)) | weighed-item: mass, kcal, carbs, protein, fat, per ingredient | 5,006 dishes, overhead RGB and depth | one Google cafeteria, a fixed camera rig, US cafeteria | CC BY 4.0 | on disk, 3.2 GB | train: training and the N5k test (run log, Food: carbs from a photo); hidden-ingredient labels (2b0ae1d) | – |
| [NutritionVerse-Real](https://www.kaggle.com/datasets/nutritionverse/nutritionverse-real) ([paper](https://arxiv.org/abs/2401.08598)) | weighed-item: mass, kcal, carbs, protein, fat, per ingredient | 251 dishes, 889 photos | home-style dishes, photographed by hand, Canadian home | not read | on disk, 1.1 GB | train: training and the NV test (60 dishes) | – |
| [OmniFood8K](https://arxiv.org/abs/2604.12356) | weighed-item: mass, kcal, carbs, protein, fat, per raw ingredient; recipes and cooking videos | 8,036 dishes | dishes cooked and photographed for the dataset, Chinese | CC BY-NC 4.0 | on disk, 5.5 GB | train: one of the four weighed training sets since 2026-12-11 | – |
| [DFood-TJ](https://www.nature.com/articles/s41597-026-07334-9) | weighed-plate: kcal, carbs, protein, fat | 3,280 meals (F-Nutr) | hospital meals, Chinese | not read | on disk, 30.5 GB | never-seen-test: the never-seen test of every food model (run log, DFood-TJ) | its site refused a scripted download; fetched by hand (v3) |
| [ACETADA](https://skynet.ecn.purdue.edu/~coburn6/ACETADA/) ([paper](https://arxiv.org/abs/2507.07048)) | weighed-item: grams served, left and eaten per item (0.1 g), kcal, carbs, protein, fat | 806 meals, a phone photo before and after each (1,608 photos), up to 15 items a meal | smartphone app in a controlled feeding trial, 152 adults, Australian | CC BY-NC 4.0 | fetched, 9.9 GB | candidate | – |
| [ECUSTFD](https://github.com/Liang-yc/ECUSTFD-resized-) ([paper](https://arxiv.org/abs/1705.07632)) | weighed-item: volume and weight per food (method not stated) | 2,978 photos of 19 single foods, a coin for scale | phone, a top and a side view, Chinese | none stated | fetched, 266.5 MB | candidate | – |
| [FLIC (children's canteen trays)](https://www.mdpi.com/2076-3417/16/11/5465) | weighed-plate: grams per plate before and after (1 g), masks | 401 full and 401 leftover trays | a fixed overhead camera in a canteen, Italian | none stated | not on disk | candidate | a Google Drive folder, no file list recorded yet |
| [HPI Food Waste Dataset](https://huggingface.co/datasets/AI-ServicesBB/food-waste-dataset) | weighed-item: served grams per plate, plate nutrients incl. carbs, grams of each ingredient left over | 375 meals, each photographed 12 to 40 times | a test kitchen, photos after the meal only, German | CC BY 4.0 | fetched, 127.8 MB | candidate | – |
| [Indian Thali weights (Arora et al. 2025)](https://cvit.iiit.ac.in/research/projects/cvit-projects/indian_thali) | weighed-item: grams per dish | 267 to 796 plates reported | multi-view, Indian | not released | not on disk | candidate | not released yet (page: 'will be updated soon') |
| [Italian canteen and home lunches, 870 weighed items (Marchetti et al. 2026)](https://github.com/Metabolic-Intelligence-Lab/vlm-food-benchmark) ([paper](https://doi.org/10.3390/nu18213582)) | weighed-item: grams per item (kitchen scale, plate tare subtracted) | 200 photos, 870 items | six people's own phones; 166 canteen, 34 home lunches, Italian | CC BY 4.0 (data), MIT (code) | fetched, 136.0 MB | candidate | – |
| [LeFood-Set](https://data.mendeley.com/datasets/cchsk79jkt/1) ([paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12087991/)) | weighed-plate: grams before and after eating (per item or plate not stated) | 524 before and after pairs | hospital, Indonesian | CC BY 4.0 | not on disk | candidate | Mendeley's 'Download All' has no file URL recorded yet |
| [MetaFood3D](https://lorenz.ecn.purdue.edu/~food3d/) ([paper](https://arxiv.org/abs/2409.01966)) | weighed-item: grams, kcal, carbs, protein, fat per object; meshes, RGB-D video | 637 to 743 single food objects | lab scans, US | CC BY-NC 4.0 | not on disk | candidate | a request form, then a password |
| [NutriConv (EFSA PANCAKE images)](https://zenodo.org/records/15800511) | weighed-item: grams per photo, masks | 210 photos, 182 by 136 px | single foods, European | CC BY 4.0 | fetched, 703.6 MB | candidate | – |
| [Nutrition5k side-angle videos](https://github.com/google-research-datasets/Nutrition5k) | weighed-item: as Nutrition5k | 18,486 videos (about 4,600 dishes, 4 cameras), 191.6 GB | the same cafeteria rig, from the side, US cafeteria | CC BY 4.0 | not on disk | candidate | 192 GB of video; frames must be extracted; more views of one cafeteria |
| [SimpleFood45](https://huggingface.co/datasets/purdueviperlab/SimpleFood45) ([paper](https://arxiv.org/abs/2404.12257)) | weighed-item: grams, volume from a 3D scan, kcal | 513 photos of 45 single foods | one phone, several poses, a checkerboard, US | CC BY-NC-ND 4.0 | fetched, 1.3 GB | candidate | no-derivatives licence |
| [Weighed-Meal Reference Set v1.0 (mini-180)](https://dietaryassessmentinitiative.org/datasets/weighed-meal-reference-set-180/) | weighed-item: grams per ingredient (balance, 0.5 g), kcal only; mapped to USDA FoodData Central | 180 meals | a metabolic kitchen, US | CC BY 4.0 for the tables; photos under restricted access | not on disk | candidate | photos need an emailed request and a signed researcher-use agreement (about 10 working days); kcal only, no carbs; publisher names no people |

## Logged or estimated nutrients (no scale per photo)

| Dataset | Labels | Photos | Setting | Licence | On disk | Our use | Blocker |
|---|---|---|---|---|---|---|---|
| [MM-Food-100K](https://huggingface.co/datasets/Humanbased-AI/MM-Food-100K) | estimated: kcal, carbs, protein, fat, mass, from a large model | 100,000 (81,998 home and restaurant photos fetched) | web and users' photos, mixed | OpenRAIL-M, non-commercial | on disk, 10.3 GB | train: the published food-photo-nutrition-finetuned model | – |
| [Danish meal images with carbohydrate content](https://data.mendeley.com/datasets/98kpkwy698/2) | logged: carbs per meal counted by hand (3 to 133 g); fruits and vegetables also weighed to the gram | 239 photos: 60 meals and 60 fruits or vegetables, each shot plain and with a reference object | phones, top-down, plain background, Danish | CC BY 4.0 | fetched, 1.1 GB | test | Mendeley's Cloudflare check refuses scripts and the headless browser; the owner put the zip on Google Drive (2026-12-23), checked against Mendeley's sha256 |
| [CGMacros](https://physionet.org/content/cgmacros/1.0.0/) | logged: carbs, protein, fat, fibre, kcal as logged; CGM and wrist data beside them | 1,352 meal photos | phones in daily life, 45 people, US | CC BY-NC-SA (PhysioNet) | on disk, 449.4 MB | never-seen-test: the phone-photo test; no model beats guessing the mean (run log) | – |
| [January Food Benchmark](https://github.com/January-ai/food-scan-benchmarks) ([paper](https://arxiv.org/abs/2508.09966)) | estimated: kcal, carbs, protein, fat; ingredients (checked by a person, not weighed) | 1,000 | real photos from the January AI app's users, US | CC BY 4.0 (data, per the paper), MIT (code) | not on disk | candidate | its code fetches the data from S3 on first run; the S3 address is not recorded yet |
| [Recipe1M+](https://im2recipe.csail.mit.edu/) ([paper](https://dspace.mit.edu/handle/1721.1/130340)) | per-serving: ingredients and instructions; nutrients for a subset | about 13 million | recipe sites, mixed | research use after registration | not on disk | candidate | research-only request form; the download link answered 403 on 2026-12-23; recipe labels did not help portions |
| [datahive recipes-with-nutrition](https://huggingface.co/datasets/datahiveai/recipes-with-nutrition) | per-serving: kcal, carbs, protein, fat, mass per serving | 36,759 photos fetched | recipe sites, US home | CC BY-NC 4.0 | on disk, 1.9 GB | not-used: trained once; no gain on DFood-TJ (run log, Recipe photos) | per-serving labels did not help |
| [Food.com recipes and reviews](https://www.kaggle.com/datasets/irkaal/foodcom-recipes-and-reviews) | per-serving: kcal, carbs, protein, fat per serving | 101,014 photos fetched | recipe site, US home | Food.com terms, research use | on disk, 6.3 GB | not-used: trained once; no gain on DFood-TJ (run log, Recipe photos) | per-serving labels did not help |

## Ingredient outlines, boxes or dish names only

| Dataset | Labels | Photos | Setting | Licence | On disk | Our use | Blocker |
|---|---|---|---|---|---|---|---|
| [Food Recognition Benchmark 2022 (MyFoodRepo)](https://huggingface.co/datasets/zhiyingzou0202/food_recognition_2022_processed) ([paper](https://arxiv.org/abs/2106.14977)) | boxes: none | 45,492 rows over three splits (validation and test the same size) | phones in daily life (the MyFoodRepo app, Swiss cohorts), Swiss and European | none stated (the Hub copy) | fetched, 2.6 GB | candidate: fetched 2026-12-23 for ingredient detection on real phone photos | – |
| [FoodLogAthl-218](https://huggingface.co/datasets/FoodLog/FoodLogAthl-218) ([paper](https://arxiv.org/abs/2512.14574)) | boxes: none | 6,925 photos, 218 dishes | real users of the FoodLog Athl app, Japanese | academic, non-commercial (gated) | not on disk | candidate | gated: an academic application reviewed by hand; no grams |
| [FoodSeg103](https://xiongweiwu.github.io/foodseg103.html) ([paper](https://arxiv.org/abs/2105.05409)) | masks: none | 7,118 photos, 103 ingredient classes | recipe photos (a sample of Recipe1M), mixed, mostly Western | Apache-2.0 (the Hub copy's card) | fetched, 1.3 GB | candidate: fetched 2026-12-23 for ingredient detection | – |
| [Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) | classes: none | 101,000 | web (Foodspotting), mixed | unknown; beyond fair use, negotiate with the photo owners | not on disk | not-used | class names only |
| [Food2K](http://123.57.42.89/FoodProject.html) | classes: none | over 1 million, 2,000 classes | web, mostly Chinese | agreement by email | not on disk | not-used | signed agreement by email; class names only |
| [UECFood-256](https://mm.cs.uec.ac.jp/) | boxes: none | about 31,000 | web, Japanese and other | research only (not verified) | not on disk | not-used | official page answers 404; boxes only |
| [UNIMIB2016](http://www.ivl.disco.unimib.it/activities/food-recognition/) | masks: none | 1,027 canteen trays, 73 classes | canteen trays, Italian | none stated | not on disk | not-used | masks only, no grams |

## Food tables

| Dataset | Labels | Photos | Setting | Licence | On disk | Our use | Blocker |
|---|---|---|---|---|---|---|---|
| [USDA FoodData Central](https://fdc.nal.usda.gov/download-datasets) | table: nutrients per 100 g | none | food composition table, US | CC0 1.0 | on disk, 74.7 MB | train: prices listed foods into nutrients (the table route) | – |
