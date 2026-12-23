# Photo calorie apps: what they do, what they use, how they handle portions

Asked by the owner on 2026-12-23 (`#glucosuite-ml>food`, 654284279): "investigate what calory-control apps that use
food photos are doing and using, how do they solve the problems?" A web survey by the runner, 2026-12-23. Two key
figures were checked against their pages (marked "checked"). Labels: **[co]** is the company's own claim, **[ind]** is
an independent test, and **[2nd]** is a second-hand report that was not checked against a primary source.

## In short

- **No app gets portion size from a flat photo.** Each does one of these four things:
  - measures depth with the phone's sensor (SnapCalorie, SNAQ, Passio);
  - asks for an object of known size in the shot (MacroFactor);
  - uses a default serving that the user edits (Lose It!, FatSecret);
  - shows the list of foods and has the user confirm it (almost all of them).
- **Independent tests find that apps count too few calories, mostly by missing fat.**
  - An NIH study at NUTRITION 2026 photographed 102 weighed meals. MyFitnessPal, Lose It!, Cal AI and Appediet
    all counted too few calories, by about 250 to 345 kcal per meal ("about a third"), and missed about 30 g of fat.
    It is a conference abstract, not yet peer-reviewed.
    [ind, checked](https://www.eurekalert.org/news-releases/1136415).
  - Butter and added fats were "commonly missed", and mixed dishes were off by up to -76 % or +270 %.
    [ind](https://pmc.ncbi.nlm.nih.gov/articles/PMC11314244/)
- **Telling the model the hidden fats helps calories but not carbs; telling it the amounts helps both.** The study
  gave ChatGPT-5 25 home dishes that dietitians had weighed. Mean absolute percentage error, from
  [Nutrients 2025, Tables 2 to 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC12655113/) (ind, checked):

| What the model was given | Energy error | Carbs error |
|---|---|---|
| the photo only | 20.1 % | 25.6 % |
| plus the type and amount of fat, sweetener, dairy fat and meat | 13.6 % | 26.8 % |
| plus the amount of each ingredient | 6.9 % | 15.0 % |

This matches our own Nutrition5k count: ingredients a photo cannot show carry 16 % of the fat but under 1 % of the
carbs (`docs/RUN_LOG.md`, "how much of a dish a photo cannot show"). For carbs, the grams are what matters.

## The apps

| App | Photo step | Model or vendor | Portion | Hidden ingredients | Accuracy evidence |
|---|---|---|---|---|---|
| Cal AI | one photo gives calories and macros; text and barcode as fallbacks | not disclosed; Anthropic and OpenAI models [2nd](https://crunchbase.com/organization/cal-ai) | says it uses the depth sensor [2nd](https://www.raftlabs.com/blog/cal-ai-product-teardown) | soups and smoothies admitted hard | NIH 2026: about 345 kcal too few per meal [ind] |
| SnapCalorie | photo or voice; portions per item | own model, trained on about 5,000 meals, each ingredient weighed, photographed by a robot rig [co](https://techcrunch.com/2023/06/26/snapcalorie-computer-vision-health-app-raises-3m/) | LiDAR or depth on iPhone Pro; claims ±80 kcal on a 500 kcal dish [co](https://apps.apple.com/us/app/-/id1574239307) | voice adds cooking detail ("pan-fried in olive oil"); learns from corrections [co] | no independent test found |
| MyFitnessPal Meal Scan | photo, then foods, then the user confirms foods and portion | Passio [co](https://passio.ai/blog/essential-guide-to-myfitnesspal-meal-scan) | estimates for the user to check | not addressed | NIH 2026: about 327 kcal too few [ind] |
| Lose It! Snap It | photo, then suggestions, then the user adds the serving | not disclosed [2nd](https://techcrunch.com/2016/09/29/lose-it-launches-snap-it-to-let-users-count-calories-in-food-photos/) | the user adds it | not addressed | NIH 2026: about 333 kcal too few [ind] |
| Foodvisor | photo, then items with weights, then the user corrects | own model (2019) | plate distance from autofocus, item area, volume by food type [2nd](https://techcrunch.com/2019/10/14/foodvisor-automatically-tracks-what-you-eat-using-deep-learning/) | not disclosed | single items -47 % on average [ind](https://pmc.ncbi.nlm.nih.gov/articles/PMC11314244/) |
| MacroFactor | photo, or photo and text; an editable plate; a recipe split into ingredients | not named | asks for a fist, a common object or a kitchen scale in view [co](https://help.macrofactorapp.com/en/articles/258-ai-food-logging) | adds commonly associated ingredients for the user to check | none found |
| SNAQ (diabetes) | photo, then foods, then a 3D scan, then carbs; the user accepts or edits before dosing | own model | LiDAR volume times a density table [ind](https://pmc.ncbi.nlm.nih.gov/articles/PMC12538901/) | not addressed | trial of 44 people: 6.6 points more time in range; carbs off by 13.1 g [ind](https://pubmed.ncbi.nlm.nih.gov/39058316/) |
| Calorie Mama | photo, then a food, then full nutrition | Azumio's Food Lens API [co](https://api.argusfitness.com/solutions/food-lens/overview) | the database's serving size; no grams field | not addressed | lost to SNAQ [ind](https://pubmed.ncbi.nlm.nih.gov/39058316/) |
| MyFoodRepo (EPFL, research) | photo, then segmentation, then a human reviewer asks the user | own model, retrained on reviewer-corrected labels [paper](https://arxiv.org/abs/2106.14977) | weight from the photo | the reviewer asks | weight off by 32.8 % on average against weighed diaries [ind-ish](https://mdpi.com/2072-6643/14/3/635) |
| LogMeal | photo, then dishes and ingredients; leftovers from two photos | own model, 1,300 dishes [co](https://apps.apple.com/app/id1578738525) | method not disclosed | the user adds or removes ingredients | none independent |

## Vendor APIs, for portions

- **Passio** now mostly calls large models, chosen per request (Gemini, Gemma, Claude). It returns grams per
  portion, and a separate call, `invisibleIngredientSuggestions`, suggests hidden items such as oil in a dressing.
  [co](https://passio.gitbook.io/nutrition-ai/fundamentals/ai-docs-summary)
- **FatSecret Image Recognition** returns the grams eaten and a suggested serving. It takes the user's history of
  eaten foods. Its documentation tells developers not to log automatically and to show a screen for fixing the
  amounts. [co](https://platform.fatsecret.com/docs/v1/image.recognition)
- **LogMeal, Calorie Mama, Edamam, Clarifai:** we found nothing documented about portions in grams.

## Other independent evidence

- **Eight general-purpose models were given one photo each of 802 weighed meals from a feeding trial**
  ([arXiv 2610.26538](https://arxiv.org/abs/2610.26538)):
  - five models came within ±10 % on average;
  - only one came within ±30 % on single meals;
  - models gave hundreds of kcal for nearly empty trays.
- **A review of portion-size methods** ([arXiv 2602.05078](https://arxiv.org/html/2602.05078)) finds:
  - a single photo cannot settle portion size;
  - phone LiDAR is too coarse for rice and nuts;
  - turning volume into calories needs a density from text context.

## What we could copy

1. **An ingredient list with a confirm screen, never automatic logging.**
   [FatSecret's rule](https://platform.fatsecret.com/docs/v1/image.recognition); MyFitnessPal and SNAQ do the same.
2. **Ask about the fat, by type and amount.** Missed fat is the largest calorie error in the independent tests. It
   fixes calories, not carbs ([Nutrients 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12655113/)).
3. **For carbs, get the grams.** A separate mass step, or a cheap input from the user, matters more than better
   recognition: a scale, a fist or a known plate in the photo
   ([MacroFactor](https://help.macrofactorapp.com/en/articles/258-ai-food-logging)).
4. **Training data built SnapCalorie's way:** weigh every ingredient and photograph each plate many times. Labels
   people typed after the fact fail, as our recipe photos did
   ([SnapCalorie](https://techcrunch.com/2023/06/26/snapcalorie-computer-vision-health-app-raises-3m/),
   [Nutrition5k](https://arxiv.org/abs/2103.03375)).
5. **Depth where the phone has it, with volume times a density per food.** SNAQ does this, and it is the only photo
   app with a randomised trial ([SNAQ](https://pmc.ncbi.nlm.nih.gov/articles/PMC12538901/)). On Android this means
   ARCore Depth.
6. **The user's own history as a prior.** FatSecret takes the foods a user has eaten before; SnapCalorie says it
   learns from corrections.
7. **Corrections as training data.** MyFoodRepo retrained its model on reviewer-corrected labels
   ([paper](https://arxiv.org/abs/2106.14977)).
8. **Report the spread, not only the mean error, on weighed meals.** Averages look fine while single meals miss by
   30 % or more ([arXiv 2610.26538](https://arxiv.org/abs/2610.26538)).

## Not disclosed or not checked

Cal AI's model and its depth use (second-hand only); Lose It!'s and Foodvisor's current methods; whether LogMeal and
Calorie Mama return grams; any independent accuracy figure for SnapCalorie. The per-app NIH figures come from a
press report of the abstract ([Healio](https://www.healio.com/news/primary-care/20260804/ai-photobased-calorietracking-tools-underestimate-them-by-33)).
