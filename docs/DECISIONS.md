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
