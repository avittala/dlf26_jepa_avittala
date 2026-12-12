#!/bin/bash
#SBATCH --job-name=am_channels
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out
# Ridge and kNN on channel subsets (slow / rest / all / random-rest control) of one slow-channel run.
# Submit from the code folder with the run folder name in RUN, e.g.
#   RUN=vicreg_slow_per_channel_k4_ls5_res224_s0 sbatch slurm/channel_subsets.sbatch
# Several runs in one job: RUN="vicreg_slow_per_channel_k4_ls5_res224_s0 svreg_slow_whitened_k4_res224_s0"
# Result: the table at the end of the log, and <run>/channel_subsets.json.
set -euo pipefail
source nyu_env.sh
: "${RUN:?set RUN to a run folder name in $RUNS}"
echo "$(date) host $(hostname) job $SLURM_JOB_ID runs: $RUN"
for r in $RUN; do
    ./run.sh python probe_channel_subsets.py --run "$RUNS/$r" --cache "$CACHE" --repo-dir "$REPO" ${EXTRA:-}
done
