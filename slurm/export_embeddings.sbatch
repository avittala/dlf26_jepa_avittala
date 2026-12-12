#!/bin/bash
#SBATCH --job-name=am_export
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.out
#SBATCH --open-mode=append
# Embeddings of every run in $RUNS (plus the untrained encoder of each seed) in score.py's .npz format,
# written to $EMB (default $SCR/am_embeddings). Submit from the code folder:
#   sbatch slurm/export_embeddings.sbatch
# Only some runs: EXTRA="--only vicreg_slow_per_channel_k4_ls5_res224_s0 none_res224_s0" sbatch slurm/export_embeddings.sbatch
# Runs whose .npz already exists are skipped (so a requeued job resumes); EXTRA="--overwrite" re-exports.
set -euo pipefail
source nyu_env.sh
EMB=${EMB:-$SCR/am_embeddings}
echo "$(date) host $(hostname) job $SLURM_JOB_ID -> $EMB  extra '${EXTRA:-}'"
./run.sh python export_embeddings.py --runs "$RUNS" --cache "$CACHE" --repo-dir "$REPO" --out "$EMB" ${EXTRA:-}
ls -l "$EMB"
