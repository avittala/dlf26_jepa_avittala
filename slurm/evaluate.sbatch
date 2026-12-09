#!/bin/bash
#SBATCH --job-name=am_eval
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.out
#SBATCH --open-mode=append
# Same diagnostics + probes as am_jepa.py train, for every checkpoint in a folder (e.g. a repo run):
#   sbatch --export=ALL,CKPT_DIR=/scratch/$USER/fall26/checkpoints/<run>_<date>,LABEL=repo_vicreg slurm/evaluate.sbatch
# Writes $RUNS/history_<LABEL>.json in the same format as history.json (plot it with collapse_check.ipynb).
set -euo pipefail
source nyu_env.sh
: "${CKPT_DIR:?set CKPT_DIR}"; : "${LABEL:?set LABEL}"
./run.sh python am_jepa.py evaluate --ckpt-dir "$CKPT_DIR" --label "$LABEL" --out "$RUNS/history_$LABEL.json" \
    --include-init --linear-epochs 400 --cache "$CACHE" --repo-dir "$REPO"
