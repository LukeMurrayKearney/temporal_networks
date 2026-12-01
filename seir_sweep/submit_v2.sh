#!/bin/bash
# ---------------------------------------------------------------------------
# Submit the whole sweep under construction v2 at once: every architecture, the
# 21 grid rates and the dense rates together (v2_plan.py; run_v2.slurm). Run on
# the cluster, from seir_sweep/, on the branch that holds construction_v2.py:
#
#     DRY_RUN=1 bash submit_v2.sh        # print the sbatch commands only
#     bash submit_v2.sh                  # submit them: 38 jobs
#     CHUNKS=4 bash submit_v2.sh         # 50 jobs, each about a quarter shorter
#     ARMS="hh_static nohh_static" bash submit_v2.sh     # some architectures only
#     V2_LOGS=0 bash submit_v2.sh        # keep no transmission logs (saves ~20 GB)
#
# 36 temporal jobs of 10 CPUs (2 arms x 2 contact models x 3 persistence levels
# x 3 chunks of rates) and one job of 20 CPUs for each static arm: 400 CPUs if
# everything starts at once, about 5,600 CPU-hours in all. The longest jobs are
# expected to take 17 to 20 hours (they ask for 30).
#
# Nothing of construction v1 is touched: results go to outputs_v2/ and
# outputs_structure_v2/. Do NOT delete outputs/fits_cache.pkl or
# outputs_structure/fits_cache.pkl: the new runs read the contact fits from them.
#
# Progress:   bash status_v2.sh
# Resuming:   run this script again. It submits only the jobs that still have
#             work and are not in the queue, and a job skips the epidemics that
#             are finished, so this is the way to resume jobs that ran out of time.
#             Keep the same CHUNKS as before, or wait until the queue is empty.
# When every job has finished, rebuild the summary tables once:
#     SEIR_CONSTRUCTION=v2 python run_sweep.py --collect
#     SEIR_CONSTRUCTION=v2 python run_structure_sweep.py --collect
# ---------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
mkdir -p slurm_logs

PY=$(command -v python3 || command -v python) || { echo "no python on this node: load your modules first" >&2; exit 1; }
for f in ../construction_v2.py households_v2.json dense_betas_v2.json run_v2.slurm \
         outputs/fits_cache.pkl outputs_structure/fits_cache.pkl; do
    [ -f "$f" ] || { echo "ERROR: $f is missing. Are you on the v2 branch, in seir_sweep/?" >&2; exit 1; }
done

# shellcheck disable=SC2086  # ARMS is intentionally word-split
PLAN=$(SEIR_CONSTRUCTION=v2 "$PY" v2_plan.py jobs --chunks "${CHUNKS:-3}" ${ARMS:+--arms $ARMS})

# A job that is already queued or running is not submitted twice (two copies would
# run the same epidemics), and one whose work is all finished is not submitted at
# all. FORCE=1 submits regardless.
QUEUED=""
if command -v squeue >/dev/null 2>&1; then QUEUED=$(squeue -u "$USER" -h -o "%j" 2>/dev/null || true); fi

n=0; n_queued=0; n_finished=0
while read -r name arm model icc chunk nchunks cpus hours done total; do
    [ -n "$name" ] || continue
    if [ "${FORCE:-0}" != 1 ]; then
        if [ "$done" = "$total" ]; then
            echo "finished, not submitted: $name ($done of $total)"; n_finished=$((n_finished + 1)); continue
        fi
        if grep -qx -- "$name" <<< "$QUEUED"; then
            echo "already in the queue, not submitted: $name"; n_queued=$((n_queued + 1)); continue
        fi
    fi
    [ "$model" = "-" ] && model=""
    [ "$icc" = "-" ] && icc=""
    cmd=(sbatch --job-name="$name" --cpus-per-task="$cpus" --time="${hours}:00:00"
         --export="ALL,V2_ARM=$arm,V2_MODEL=$model,V2_ICC=$icc,V2_CHUNK=$chunk,V2_NCHUNKS=$nchunks,V2_LOGS=${V2_LOGS:-1}"
         run_v2.slurm)
    if [ "${DRY_RUN:-0}" = 1 ]; then echo "${cmd[*]}   # $done of $total units done"; else "${cmd[@]}"; fi
    n=$((n + 1))
done <<< "$PLAN"
if [ "${DRY_RUN:-0}" = 1 ]; then echo "$n job(s) listed, none submitted"; else echo "$n job(s) submitted"; fi
[ "$n_queued" -gt 0 ] && echo "$n_queued job(s) already in the queue"
[ "$n_finished" -gt 0 ] && echo "$n_finished job(s) already finished"
exit 0
