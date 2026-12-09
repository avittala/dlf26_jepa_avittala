#!/bin/bash
#SBATCH --job-name=am_jepa
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=16:00:00
#SBATCH --array=0-2
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --open-mode=append
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
# One GPU per criterion. Spot preemption: Slurm requeues (--requeue) and the run resumes from its last checkpoint
# (every epoch, and every 15 min inside an epoch). Time limit: 5 min before it, the job checkpoints and requeues.
#   sbatch slurm/train_array.sbatch                                              # none, vicreg, svreg
#   sbatch --export=ALL,CRITERIA="mine" --array=0 slurm/train_array.sbatch
#   sbatch --export=ALL,CRITERIA="svreg",EXTRA='--hp {"coeff":50} --tag _c50' --array=0 slurm/train_array.sbatch
# JSON with several keys has commas, which --export would split, so set HP in the environment instead:
#   CRITERIA=mine HP='{"K": 4, "lambda_s": 1.0, "lambda_r": 10.0}' EXTRA="--tag _k4 --linear-epochs 400" \
#       sbatch --array=0 slurm/train_array.sbatch
set -uo pipefail
source nyu_env.sh
read -r -a CRIT <<< "${CRITERIA:-none vicreg svreg}"
NAME=${CRIT[$SLURM_ARRAY_TASK_ID]}
RES=${RES:-224}

on_time_limit() {
    echo "$(date) time limit near: checkpointing, then requeueing ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    kill -TERM "$PID" 2>/dev/null; wait "$PID"
    scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    exit 0
}
trap on_time_limit USR1

echo "$(date) host $(hostname) job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} criterion $NAME res $RES restart ${SLURM_RESTART_COUNT:-0} hp '${HP:-}' extra '${EXTRA:-}'"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
./run.sh python am_jepa.py train --criterion "$NAME" --res "$RES" --precision auto \
    --cache "$CACHE" --runs "$RUNS" --repo-dir "$REPO" --hp "${HP:-}" ${EXTRA:-} &
PID=$!
wait "$PID"; wait "$PID"
