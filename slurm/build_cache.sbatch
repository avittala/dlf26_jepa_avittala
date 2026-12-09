#!/bin/bash
#SBATCH --job-name=am_cache
#SBATCH --cpus-per-task=16
#SBATCH --mem=20G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.out
#SBATCH --open-mode=append
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=n2c48m24
# Full 224x224 cache from train + valid (bilinear 256->224 like the repo), checked against the repo loader.
# Other resolutions: sbatch --export=ALL,RES=64 slurm/build_cache.sbatch
# Test split only (for check_test_mse.py): SPLITS=test sbatch slurm/build_cache.sbatch
set -euo pipefail
source nyu_env.sh
RES=${RES:-224}
./run.sh python am_jepa.py build-cache --raw "$RAW" --out "$CACHE" --res "$RES" --repo-dir "$REPO" --splits ${SPLITS:-train valid}
ls -lh "$CACHE/res$RES"
