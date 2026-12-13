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
