# Status

The runner's (`docs/seats/RUNNER.md`). Clock: the scheduler's, CET. Updated 2026-12-09 01:35.

## Running now

- `6778293` Food-R1 (8B, 8 bits) on the three food tests, direct and table; one 2080 Ti. Expected end
  about 02:37. Handed over by glucowatch/builder.

## Next, queued

- `6778294` the 2B LoRA with Food Portion Benchmark photos (test classes out), about 80 min, after `6778293`.
- `6778495` `gml-run-fpb-answer`: that run answering the three tests, after `6778294` succeeds. About 04:30.
- Then: score both on the three tests; one summary table of all three tests for the owner (glucowatch/lead's
  first ask).

## After that, in order (builder, 2026-12-09)

1. RM8 (BIG IDEAs, wrist and glucose): control done (R.80 glucose only 10.96 % MARD at 120 min, last value
   15.51 %); wrist arms run: no gain shown, but the correction layer itself loses 0.6 to 1.3 points; a
   design that does not hurt R.80 is the builder's next. RM9 scored (run log): watch PPG gives heart rate at rest, not HRV.
2. RM4, larger open models: Qwen3-VL 8B or 32B in 4 bits over several 2080 Ti cards. Never the A100s.

## Waiting on others

- Opus, Sonnet, Haiku on the FPB test: the account's weekly window (the lead held them).
- Whether Claude or Codex may label photos for training; whether DFood-TJ is fetched by hand: the owner
  (`#glucowatch > human decisions`). Not this seat's to chase.
- This repository's prefix `gml-` and a share in the rigger's inventory: asked of the rigger.
