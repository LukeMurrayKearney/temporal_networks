#!/bin/bash
# Progress of the sweep under construction v2: finished (network, rate) units
# against the plan, by architecture, contact model and persistence level, and
# the jobs still in the queue. Run from anywhere; reads only.
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
PY=$(command -v python3 || command -v python) || { echo "no python on this node" >&2; exit 1; }
SEIR_CONSTRUCTION=v2 "$PY" v2_plan.py status
if command -v squeue >/dev/null 2>&1; then
    echo
    echo "jobs in the queue:"
    squeue -u "$USER" -o "%.10i %.34j %.8T %.10M %.10l %.6C" 2>/dev/null | grep -E "JOBID| v2_" || true
fi
if ls slurm_logs/v2_* >/dev/null 2>&1; then
    bad=$(grep -l "Traceback\|ERROR\|CANCELLED\|TIME LIMIT" slurm_logs/v2_* 2>/dev/null | wc -l)
    echo
    echo "log files with an error or a time-out: $bad"
    [ "$bad" -gt 0 ] && grep -l "Traceback\|ERROR\|CANCELLED\|TIME LIMIT" slurm_logs/v2_* | head -20
fi
exit 0
