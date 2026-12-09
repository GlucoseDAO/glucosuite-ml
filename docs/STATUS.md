# Status

The runner's (`docs/seats/RUNNER.md`). Clock: the scheduler's, CET. Updated 2026-12-09 07:30.

## Running now

- `6778294` the 2B LoRA with Food Portion Benchmark photos (test classes out), about 80 min, started 07:10.

## Next, queued

- `6778495` `gml-run-fpb-answer`: that run answering the three tests, after `6778294` succeeds.
- `6782053` `gml-run-foodr1-table`: Food-R1's ingredient table again at 4 bits (8 bits ran out of memory).
- Then: score both; one summary table of all three tests for the owner (RM2).

Food-R1 direct is scored (run log): carbs 7.3 g on N5k, 21.6 g on NV, plate grams 168 on FPB; no better than the
controls.

## After that, in order (builder, 2026-12-09)

1. RM8 and RM9: verdicts in the run log (no wrist gain shown; watch PPG gives heart rate, not HRV).
   RM10 controls and a feature model scored (sleep/wake kappa 0.41; asleep waits on desk #159). RM11 scored (AF by
   beat entropy, AUROC 0.94, checked within trials); the authors' published numbers still to quote.
2. RM4, larger open models: Qwen3-VL 8B or 32B in 4 bits over several 2080 Ti cards. Never the A100s.

## Waiting on others

- Opus, Sonnet, Haiku on the FPB test: the account's weekly window (the lead held them).
- Whether Claude or Codex may label photos for training; whether DFood-TJ is fetched by hand: the owner
  (`#glucowatch > human decisions`). Not this seat's to chase.
