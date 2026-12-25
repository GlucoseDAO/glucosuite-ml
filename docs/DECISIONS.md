# Decisions

The calls settled with the maintainer, one section each, `## Dn — the call (date)`, newest last: what
was decided, why, and the alternative it rejected. A call is never edited after the fact; a later one
that changes it says which it amends.

## D1 — two seats, a runner and a builder, shaped on kron-fm's (2026-12-08)

The owner, at adoption: "for the glusuite-ml we need runner to run machine learning exerpiments and builder to build
code and datasets, use kron-builder and kron-dna-runner as examples". Both take the kit's role `trainer`, as kron-fm's
`dna-trainer` and `dna-builder` do; the runner owns the runs and their verdicts, the builder the code and the data.
Rejected: one `lead` seat for both (the adoption's first proposal); leaving the work with glucowatch's builder.

## D2 — glucowatch's seats are talked to directly (2026-12-08)

The owner: "It should also interact with glucowatch repository and glucowatch lead. I do not know if it is better
through correspondance or directly." Directly: both seats talk to glucowatch's lead and builder in `#agent-chat`,
each side's `wake_from` naming the other. A correspondence seat answers people and projects outside the organisation;
for a colleague seat it would only relay. Rejected: a correspondence seat here, or going through glucowatch's.

## D3 — the adoption's defaults (2026-12-08)

Taken as proposed, the owner not answering otherwise: the seats run on the cluster's login node only; the
organisation is GlucoseDAO's, its desk and chat; the seat files are tracked (the owner was the only author in the
last 30 days); the repository's id is `glucosuite-ml`. Rejected: an overlay as glucowatch has (other people commit
there; here no one else yet).

## D4 — open code or weights with no licence named are taken as open source (2026-12-11)

The owner, in the repository's general chat:
"If something is open with no license mentioned assume open-source". A model or dataset that is publicly downloadable
and names no licence is used, compared and built on like open-source work; its card says no licence was named and
links the source. Rejected: the earlier reading that no licence means all rights reserved, which kept such models
(the original FaceAge weights, several Hub age models) out of the comparisons.

## D5 — face age: train a large DINOv3 teacher, then distil it into the small model (2026-12-12)

The owner, in the repository's research topic, asking why the face-age models were ConvNeXt-tiny: "Why not dino3
directly? I mean can we get karge aging model and distill to smaller later". So the face-age line trains the large
DINOv3 encoder the frozen probe ranks best (ViT-L/16) as a teacher, runs it once over every training face, and trains
the phone-sized student (ConvNeXt-tiny; the builder's KronLSTM as a second candidate) on the teacher's ages and
features beside the real labels. The student ships; the teacher stays on the cluster. Rejected: only fine-tuning the
small model on labels, as rounds 1 to 3 did, which left APPA-REAL short of MiVOLO (4.83 against 4.61).

## D6 — outside sleep code may run here, and what it gives us stays a comparison (2026-12-25)

Anton, asked whether Oxford's `asleep` could be run for the sleep comparison although it loads a pickled model and
fetches code and weights over the network at run time
([desk #159](https://github.com/longevity-genie/desk/issues/159), 2026-12-10): "allow the outsdie code. Start
running what is needed, is smth is gated let me know". So `scripts/rm10_asleep_score.py` runs it, in a virtual
environment of its own, pinned to one version, never in ours, and nothing of it is imported into our scripts.

Its licence is Oxford's Academic Use Licence, not an open-source one. That decides the rest by itself: the numbers
it gives are a comparison in our run log, and neither its weights nor anything derived from them is published on
the Hub or built into an app. No trust register (`docs/TRUST.md`) is started: Anton did not ask for one, and the
base says a repository gets one only on his request.

Rejected: skipping the model and quoting its published numbers, which was the default while the question waited.
Its published numbers are on other people, other devices and other nights, so they cannot say whether it works on
the data our app would give it.

## D7 — the licence of an outside model is not a reason to hold up its numbers (2026-12-25)

D6 said that Oxford's Academic Use Licence made `asleep` a comparison only, and raised the question whether
anything built on it could ship. Anton, in the repository's general chat, answering the run's first numbers: "I
don't give a shit on license just train on it and give metrics". So the licence stops nothing here: the model is
run, fine-tuned on our data where that answers a question, and its numbers are reported like any other's. D6 is
amended to that extent; what it says about the outside code's isolation still holds.

Publishing weights derived from it on the Hub is a separate step and is not decided by this: it is raised once,
with the licence quoted, when there is something to publish, and never used as a reason to delay measurement.

Rejected: treating the licence as a blocker, which had already cost fifteen days on a question (desk #159) whose
answer changed nothing we do.
