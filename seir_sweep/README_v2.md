# Construction v2: the rerun of December 2026

Three things in the way the networks were built did not match the survey they are built from.
`../construction_v2.py` corrects them (its docstring gives the detail), and everything is run
again. The original construction is untouched and still reproduces its results from their seeds.

| | Construction v1 | Construction v2 |
|---|---|---|
| Households | compositions list the participant's co-residents only, so every household is one member short; drawn in proportion to size | the participant with the co-residents they list; whole households drawn with weights calibrated so that household sizes are those the participants report and ages are the UK structure; exactly the number of people asked for, no top-up individuals |
| Few-times-week contacts | a stub meets one member of its panel with probability p: 4/7 of the survey's contacts a day | panels are reciprocal and each relationship is active with its own p ~ U(1/7, 3/7): one contact a day for each stub, as the survey's one-day diary records |
| Pairing | the smaller direction scaled up to the larger (everyday layer, static layer: about 118% of the survey) or the surplus discarded (one-time layer: about 82%) | both directions scaled to their mean in every layer: 98-100% of the survey |
| Age groups of household members | boundary ages (5, 12, 18, 30, ...) put in the younger group | grouped as the contact data group them |

All four architectures change, the static arm without households too (its pairing).

## The switch

`SEIR_CONSTRUCTION=v2` in the environment (`config.py`). Without it everything behaves as
before. Results of v2 go to `outputs_v2/` (temporal with households) and
`outputs_structure_v2/` (the other three architectures); the contact fits are shared, read
from `outputs/fits_cache.pkl` and `outputs_structure/fits_cache.pkl`, **which must not be
deleted**.

## Files

| File | What it is |
|---|---|
| `../construction_v2.py` | the constructions; `--prepare` writes `households_v2.json` from the raw survey files |
| `households_v2.json` | 12,684 complete Reconnect households and their calibrated weights |
| `dense_betas_v2.py` | measures R0 at the grid rates on small networks and chooses the dense rates, so that grid and dense rates can be run together |
| `dense_betas_v2_calibration.csv`, `dense_betas_v2.json` | its measurements and the rates chosen |
| `v2_plan.py` | the rates and the jobs, read by the three scripts below |
| `run_v2.slurm`, `submit_v2.sh`, `status_v2.sh` | one job; submit all jobs; progress |

## Running it on the cluster

```bash
cd ~/temporal_networks
git fetch origin && git checkout claude/v2-construction
cd seir_sweep
DRY_RUN=1 bash submit_v2.sh     # lists 38 sbatch commands, submits nothing
bash submit_v2.sh               # submits them
bash status_v2.sh               # progress, as often as you like
```

38 jobs: 36 of 10 CPUs for the two temporal architectures (2 contact models x 3 persistence
levels x 3 chunks of rates each) and one of 20 CPUs for each static architecture. About 6,000
CPU-hours; the longest jobs should take 17 to 20 hours (they ask for 30).
`CHUNKS=4 bash submit_v2.sh` makes 50 shorter jobs. A job that runs out of time is resumed by running `bash submit_v2.sh` again: it
submits only the jobs that still have work and are not already in the queue, and a job skips
the epidemics that are finished.

Transmission logs are kept for the 21 grid rates of the temporal architectures (about 20 GB)
and for nothing else; `V2_LOGS=0 bash submit_v2.sh` keeps none.

When `status_v2.sh` shows 100%:

```bash
module purge; module restore p1; source ~/p1/bin/activate
SEIR_CONSTRUCTION=v2 python run_sweep.py --collect
SEIR_CONSTRUCTION=v2 python run_structure_sweep.py --collect
```

and, on the machine with the analysis, from `seir_sweep/`:

```bash
SEIR_CONSTRUCTION=v2 REMOTE=you@login.cluster ./fetch_results.sh summary
SEIR_CONSTRUCTION=v2 REMOTE=you@login.cluster ./fetch_results.sh shards
SEIR_CONSTRUCTION=v2 REMOTE=you@login.cluster ./fetch_results.sh series
SEIR_CONSTRUCTION=v2 REMOTE=you@login.cluster ./fetch_results.sh logs      # about 20 GB
```

## What follows the sweep

The epidemics at each variant's R0 = 2 rate, with transmission logs (`r0_targets.py`), need the
R0 measured in the finished sweep, so they are a second, small round of jobs (an hour or two).
The static architectures' R0 = 2 rates are located with shortened epidemics on one machine
(`thesis_chapter/r0_precise.py`), and the rewired and household-weight controls are run there.

## The old results on the cluster

Nothing needs deleting: v2 never reads or writes `outputs/` or `outputs_structure/`, apart from
reading the two `fits_cache.pkl` files. If space is short, the transmission logs are what takes
it (`outputs/transmission_logs/`, `outputs_structure/transmission_logs/`), and they can go once
you no longer need the old results there. Leave the two `fits_cache.pkl` files.
