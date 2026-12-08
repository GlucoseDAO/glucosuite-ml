# builder notes

The state the seat's last holder left. State, not rules: the rules are `BUILDER.md` beside this file and the kit's
roles `trainer` and `runner`. First seated 2026-12-09.

## Where the work is

- `$DATA_ROOT` is glucowatch's data folder, `glucowatch-data` in this account's large-file area on the cluster
  (food under `food/`, jobs under `jobs/`, logs under `jobs/logs/`). Still glucowatch's folder name; nothing in it
  is committed. A folder of this repository's own is not made yet.
- Share: the account's (CLAUDE.md of the account): GPU work on the 2080 Ti nodes by `GPUrequeue`, account
  `cluster`; never the A100s. CPU jobs on `compute` with `--nice=100`. `$DATA_ROOT/jobs/gpu-run.sbatch DIR CMD...`
  claims a free 2080 Ti under a lock.
- Worktree `.worktrees/builder`, branch `builder`: handed over by glucowatch's builder on 2026-12-09, clean; its one
  commit not on main landed as `7182da7`.

## Jobs not of this repository's prefix

- `6778293 food-r1` (running, gpu10) and `6778294 food-ft-fpb` (afterany on it): submitted by glucowatch's builder,
  RM2 and RM3. Script `$DATA_ROOT/jobs/tmp/foodr1.sh`, log `$DATA_ROOT/jobs/logs/food-r1-6778293.log`. Their
  reading is the runner's; until the runner is seated, this seat watches them by hand (the job watcher sees only
  `gml-build-*`).

## First seating, open

- Step 1 (tools against the kit): nothing to retire; `.claude/settings.json` only enables the kit.
- Avatar, watchers check, hello to the secretary, the message to the kit's builder: not done, the weekly window
  at 100 % on 2026-12-09 00:27 CET.
- Tell glucowatch's lead that RM14, RM15, the benchmark and the survey are listed here (RM2-RM7), so it drops them.
