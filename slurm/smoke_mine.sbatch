#!/bin/bash
#SBATCH --job-name=am_smoke_mine
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=n2c48m24
# CPU smoke test of the 'mine' criterion. Submit from the code folder:
#   cd /scratch/$USER/am_jepa && sbatch slurm/smoke_mine.sbatch
#   CRIT=vicreg_slow_per_channel sbatch slurm/smoke_mine.sbatch      # the per-channel VICReg variant
#   CRIT=svreg_slow_whitened sbatch slurm/smoke_mine.sbatch          # whitened ratio + SVReg on the slow channels
# Follow it with: squeue --me ; tail -f logs/am_smoke_mine_<jobid>.out
# Success = the log ends with "smoke test passed".
set -euo pipefail
echo "$(date) host $(hostname) job $SLURM_JOB_ID criterion ${CRIT:-mine}"
bash smoke_mine.sh
