#!/bin/bash
#SBATCH --job-name=am_score
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
# Scores every .npz in $EMB (default $SCR/am_embeddings) with the course's score.py (in the code folder, unmodified):
# validation MSE first, then test MSE with the receipts to submit. Tables also go to $EMB/scores_{val,test}.txt.
# Submit from the code folder:          sbatch slurm/score.sbatch
# Right after the export job:           sbatch --dependency=afterok:<export_jobid> slurm/score.sbatch
# Validation only (while still choosing): SPLITS=val sbatch slurm/score.sbatch
set -euo pipefail
source nyu_env.sh
EMB=${EMB:-$SCR/am_embeddings}
shopt -s nullglob
files=("$EMB"/*.npz)
[ ${#files[@]} -gt 0 ] || { echo "no .npz files in $EMB"; exit 1; }
[ -f score.py ] || { echo "score.py not found in $(pwd): put the course's score.py in the code folder"; exit 1; }
./run.sh python -c "import sklearn" 2>/dev/null || ./run.sh pip install -q scikit-learn
export THE_WELL_DATA_DIR                                   # score.py reads $THE_WELL_DATA_DIR/active_matter
echo "$(date) host $(hostname) job $SLURM_JOB_ID: ${#files[@]} files in $EMB"
for split in ${SPLITS:-val test}; do
    flag=$([ "$split" = test ] && echo --test || true)
    ./run.sh python score.py $flag "${files[@]}" | tee "$EMB/scores_${split}.txt"
    echo
done
