#!/bin/bash
#SBATCH --job-name=v2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-cpu=3700

#SBATCH --time=36:00:00

#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err

# ---------------------------------------------------------------------------
# One job of the sweep under construction v2 (../construction_v2.py: complete
# households, reciprocal few-times-week panels, every layer's pairing balanced to
# the mean). Normally submitted by submit_v2.sh, which sets the variables below
# and each job's CPU count and time limit from v2_plan.py:
#
#     V2_ARM      hh_temporal | nohh_temporal | hh_static | nohh_static
#     V2_MODEL    nb | loggmm_mm            (empty for a static arm: both)
#     V2_ICC      0.0 | 0.365 | 0.95        (empty for a static arm)
#     V2_CHUNK    which chunk of the variant's rates this job runs (0-based) ...
#     V2_NCHUNKS  ... out of this many; chunk i is rates i, i+k, i+2k, ... of the
#                 sorted list of grid and dense rates
#     V2_LOGS     1 (default): a temporal job keeps transmission logs for its grid
#                 rates; 0: no logs at all. Dense rates and static arms never keep
#                 them (a static epidemic can be replayed exactly from its seed).
#
# Results go to outputs_v2/ (hh_temporal) and outputs_structure_v2/ (the other
# three arms). Nothing of construction v1 (outputs/, outputs_structure/) is read
# except the two fits_cache.pkl files, and nothing there is written.
#
# Resuming: progress is recorded per (network, rate). A job that runs out of time
# is resumed by submitting it again with the same variables (or simply by running
# submit_v2.sh again: finished work is skipped in seconds).
# ---------------------------------------------------------------------------

module purge
module restore p1
source ~/p1/bin/activate

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1
# Set here, not left to the submitting shell, so that a job cannot run the old
# construction into the new folders or the reverse.
export SEIR_CONSTRUCTION=v2

mkdir -p "${SLURM_SUBMIT_DIR}/slurm_logs"

if   [ -f "${SLURM_SUBMIT_DIR}/dense_betas_v2.json" ];            then SWEEP_DIR="${SLURM_SUBMIT_DIR}"
elif [ -f "${SLURM_SUBMIT_DIR}/seir_sweep/dense_betas_v2.json" ]; then SWEEP_DIR="${SLURM_SUBMIT_DIR}/seir_sweep"
else
    echo "ERROR: cannot find dense_betas_v2.json from SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR}" >&2
    exit 1
fi
cd "$SWEEP_DIR" || exit 1

: "${V2_ARM:?set V2_ARM}"
CHUNK="${V2_CHUNK:-0}"
NCHUNKS="${V2_NCHUNKS:-1}"
JOBS="${V2_JOBS:-$SLURM_CPUS_PER_TASK}"

for f in ../construction_v2.py households_v2.json outputs/fits_cache.pkl outputs_structure/fits_cache.pkl; do
    [ -f "$f" ] || { echo "ERROR: $f is missing (git checkout the v2 branch; do not delete the fits)" >&2; exit 1; }
done

GRID=$(python v2_plan.py betas "$V2_ARM" "$CHUNK" "$NCHUNKS" grid)   || exit 1
DENSE=$(python v2_plan.py betas "$V2_ARM" "$CHUNK" "$NCHUNKS" dense) || exit 1
[ -n "$GRID$DENSE" ] || { echo "no rates for $V2_ARM chunk $CHUNK/$NCHUNKS" >&2; exit 1; }

ARGS=(--sizes 100000 -j "$JOBS" --no-collect)
[ -n "${V2_MODEL:-}" ] && ARGS+=(--models "$V2_MODEL")
[ -n "${V2_ICC:-}" ]   && ARGS+=(--iccs "$V2_ICC")

# $1 = rates (may be empty), $2.. = further flags for the driver
run() {
    local betas="$1"; shift
    [ -n "$betas" ] || return 0
    # shellcheck disable=SC2086  # the rates are intentionally word-split
    if [ "$V2_ARM" = hh_temporal ]; then
        python run_sweep.py "${ARGS[@]}" "$@" --betas $betas
    else
        python run_structure_sweep.py --arms "$V2_ARM" "${ARGS[@]}" "$@" --betas $betas
    fi
}

echo "host=$(hostname) cpus=${SLURM_CPUS_PER_TASK} construction=${SEIR_CONSTRUCTION} arm=${V2_ARM}" \
     "model=${V2_MODEL:-both} icc=${V2_ICC:-n/a} chunk=${CHUNK}/${NCHUNKS} logs=${V2_LOGS:-1}"
echo "grid rates:  ${GRID:-none}"
echo "dense rates: ${DENSE:-none}"
echo "start $(date)"

status=0
case "$V2_ARM" in
    *temporal)
        if [ "${V2_LOGS:-1}" = 1 ]; then run "$GRID" || status=$?
        else                             run "$GRID" --no-transmission-log || status=$?
        fi
        run "$DENSE" --no-transmission-log || status=$?
        ;;
    *)
        run "$GRID $DENSE" --no-transmission-log || status=$?
        ;;
esac

echo "end $(date) (exit status $status)"
exit "$status"
