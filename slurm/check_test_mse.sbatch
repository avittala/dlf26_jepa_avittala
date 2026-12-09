#!/bin/bash
#SBATCH --job-name=am_test_mse
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.out
#SBATCH --open-mode=append
# Test-set MSE (linear, ridge, kNN on pooled features) before and after training, for every run folder in $RUNS.
# Submit from the code folder. The test split must be in the cache first; if it is not, build it and chain this job:
#   jid=$(SPLITS=test sbatch --parsable slurm/build_cache.sbatch)
#   sbatch --dependency=afterok:$jid slurm/check_test_mse.sbatch
# If the test cache already exists:  sbatch slurm/check_test_mse.sbatch
# Options via EXTRA, e.g. EXTRA="--only none_res224_s0 vicreg_res224_s0" or EXTRA="--flat" (also flattened features).
# Results: <run>/test_eval.json, $RUNS/test_mse_summary.csv, and the tables at the end of the log.
# A requeued or resubmitted job skips runs that already have test_eval.json with the same settings.
set -euo pipefail
source nyu_env.sh
echo "$(date) host $(hostname) job $SLURM_JOB_ID extra '${EXTRA:-}'"
if [ ! -f "$CACHE/res224/test.npy" ]; then
    echo "missing $CACHE/res224/test.npy: run  SPLITS=test sbatch slurm/build_cache.sbatch  first"; exit 1
fi
./run.sh python check_test_mse.py --runs "$RUNS" --cache "$CACHE" --repo-dir "$REPO" --linear-epochs 1000 ${EXTRA:-}
