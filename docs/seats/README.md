# Seats

This repository runs two seats of the seats kit (agent-seat-blueprints), both of the kit's role `trainer`, in this
clone on the cluster's login node:

| Seat | Priming | Does | Its jobs |
|---|---|---|---|
| `runner` | `RUNNER.md` | runs the experiments, keeps the run log and the status, reads each run against its control | `gml-run-*` |
| `builder` | `BUILDER.md` | builds the scripts, the datasets, the model survey and the models published for the app | `gml-build-*` |

The seat table is `.blueprints.toml` at the root. Each seat's working state is its `<SEAT>_NOTES.md` beside its
priming, written by the seat itself. Both talk to glucowatch's seats directly, in `#agent-chat`.
