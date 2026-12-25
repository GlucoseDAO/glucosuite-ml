# What each published model is worth, measured

Why this exists: the owner, 2026-12-25, on the food model being put forward for publication: "Why do we publish
shit model? I think we should cut down too shitty models from hf collection overall not only foodwise."

**The bar proposed here, the same for every model.** A model stays in the collection only if it beats the obvious
cheap answer on a dataset it never trained on, and that number is on its card. The cheap answer is guessing the
set's own average for a number, and the commonest class for a label. Beating held-out people of its own training
set is not enough: every model here does that, and several of them fall to chance the moment the dataset changes.

A model that cannot show such a number is not necessarily bad. It is unproven, and the card must not read as
though it were proven. The three outcomes used below are **keep**, **mark** (stays, with its card saying plainly
what is not known) and **cut** (leaves the collection).

Measured on 2026-12-25 from the runs in `RUN_LOG.md`. Nothing here is a new measurement.

**Done on 2026-12-25, on the owner's word ("Sue", answering the proposal below).** The three were taken out of the
collection, which the app's model library reads, and the two were marked. Each model itself stays on the Hub with
its card: taking an item out of a collection can be undone by putting `collection: true` back, and deleting a
model cannot be undone for anyone who already downloaded it. The owner asked to cut the collection down, not to
delete anything, so nothing was deleted. The collection holds nine models now.

| Model | Best test on data it never trained on | Its error | Cheap answer | Outcome |
|---|---|---|---|---|
| face-age-dinov3 | AgeDB, 16,488 faces | 5.6 years | 15.8 years | keep |
| face-age-mivolo | AgeDB, 16,488 faces | 5.7 years | 15.8 years | keep |
| face-expression-emotiefflib | FER2013, 7,178 faces | right 6 times in 10 | commonest answer, about 2.5 in 10 | keep |
| face-heart-rate-selfie | MCD-rPPG, 200 people | 3.8 bpm, best 60 % of windows | 11.1 bpm | keep |
| finger-heart-rate-camera | BUT PPG, 30 people | 5.0 bpm on accepted recordings | 11.8 bpm | keep |
| food-photo-nutrition-finetuned | DFood-TJ, 3,280 dishes | carbs 16 g | 28 g | keep, card fixed |
| watch-exercise-mmfit | MM-Fit, 5 unseen people | right 19 times in 20 | always "rest", 79 % | mark |
| gait-steps-phone-pocket | none: scored on unseen people of its own set | - | - | mark |
| food-photo-nutrition-dinov2 | several, as frozen heads | mostly no better | the set's own mean | cut |
| food-photo-nutrition-dinov2-small | meals unlike its training photos | carbs about 24 g | about 28 g | cut |
| watch-activity-wisdm | ExtraSensory, 55 people | eating 0.52, standing 0.51 | chance, 0.50 | cut |
| kron-ppg-age | wrist readings | worse than guessing | the median | not ours |

## What each outcome rests on

**keep, card fixed, for the food fine-tune.** It reads what is on a plate better than chance on three sets it never
saw, and it cannot weigh one: on the Danish photos its weight is worse than guessing, and on ACETADA it is a wash.
The card says carbs are "about 17 g off on meals it never saw", which is true and incomplete. It must also say that
the model cannot weigh a plate.

**cut, the two frozen-head food models.** On a whole dataset never seen, frozen heads do no better than guessing
that dataset's mean, and on real phone photos every encoder model of ours is worse than guessing. They were
published as a step on the way, and the fine-tune supersedes them.

**cut, the watch activity model.** Its card says it names the right activity about three times in four. That is
held-out people of WISDM, where activities are three-minute scripted blocks. On ExtraSensory's daily life it finds
nothing but walking: eating 0.52, sitting 0.56, standing 0.51, against 0.50 for a coin. A user of the app would be
in daily life, so the card's number does not describe what they would get.

**mark, the exercise and gait models.** Both beat the cheap answer, and both only on unseen people of their own
dataset: MM-Fit for the exercises, the FDA phone-gait set for the steps. No second dataset has been tried, so how
they travel is unknown. Each card says so, in those words.

**not ours, kron-ppg-age.** It is kron-fm's model, and its weakness on a wrist is already recorded in the roadmap.
Reported to them rather than changed here.

## The models outside the collection

Fourteen of the 26 public GlucoseDao models are glucose forecasters (CITRAS, SugarOne, KronSugar, NF-TFT, glumind,
INPAINT, the what-if models). None carries an accuracy line in its card, and none is in the collection, so none is
shown in the app's library. They belong to the glucose side, not to this repository. The same bar should be put to
whoever owns them; this review does not judge them.
