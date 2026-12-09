#!/bin/bash
#SBATCH --job-name=repo_jepa
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.out
#SBATCH --open-mode=append
# Reference baseline trained by the COURSE REPO's own code (physics_jepa.train_jepa), unmodified, with
# configs/train_activematter_fall26.yaml on one GPU (fp32, its HDF5 loader, its optimizer and schedule).
#   sbatch slurm/train_repo.sbatch                          # VICReg (the config's default objective)
#   sbatch --export=ALL,VARIANT=none slurm/train_repo.sbatch  # no anti-collapse term (std_coeff = cov_coeff = 0)
# The repo saves ConvEncoder_<epoch>.pth / ConvPredictor_<epoch>.pth every 2 epochs (0-based epoch numbers) to
#   $SCR/fall26/checkpoints/<run name>_<date>/ ; evaluate them with slurm/evaluate.sbatch.
# Caveat: the repo cannot resume. If a spot preemption requeues this job, training restarts from epoch 0.
set -uo pipefail
source nyu_env.sh
VARIANT=${VARIANT:-vicreg}
case "$VARIANT" in
    vicreg) OVR="" ;;
    none)   OVR="train.std_coeff=0 train.cov_coeff=0" ;;
    *) echo "VARIANT must be vicreg or none"; exit 1 ;;
esac
cp "$PROJ/configs/train_activematter_fall26.yaml" "$REPO/configs/train_activematter_fall26.yaml"
export WANDB_MODE=offline WANDB_DIR=$SCR/wandb THE_WELL_DATA_DIR=$SCR/data
mkdir -p "$WANDB_DIR" "$SCR/fall26/checkpoints"
echo "$(date) host $(hostname) job $SLURM_JOB_ID variant $VARIANT restart ${SLURM_RESTART_COUNT:-0} repo $(git -C "$REPO" rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 60 > "$PROJ/logs/gpu_repo_${SLURM_JOB_ID}.csv" &
cd "$REPO"
python -m physics_jepa.train_jepa configs/train_activematter_fall26.yaml \
    train.run_name="repo-$VARIANT" out_path="$SCR/fall26/checkpoints" $OVR
