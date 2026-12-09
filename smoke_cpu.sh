#!/bin/bash
# CPU smoke test of the full pipeline on 2 files per split at 224x224 (interactive CPU job, ~15-30 min), e.g.
#   srun --cpus-per-task=8 --mem=32GB --time=02:00:00 --pty /bin/bash
#   cd /scratch/$USER/am_jepa && bash smoke_cpu.sh
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source nyu_env.sh
SMOKE_CACHE=$SCR/am_cache_smoke; SMOKE_RUNS=$SCR/am_runs_smoke
./run.sh python am_jepa.py build-cache --raw "$RAW" --out "$SMOKE_CACHE" --res 224 --max-files 2 --repo-dir "$REPO"
for C in none vicreg svreg; do
    ./run.sh python am_jepa.py train --criterion "$C" --cache "$SMOKE_CACHE" --runs "$SMOKE_RUNS" --repo-dir "$REPO" \
        --precision fp32 --epochs 1 --max-steps-per-epoch 4 --micro-batch 4 --global-batch 8 \
        --diag-windows 32 --linear-epochs 20 --probe-window-stride 8 --tag _smoke
done
./run.sh python am_jepa.py summarize --runs "$SMOKE_RUNS" --res 224
echo "smoke test passed. Clean up with: rm -rf $SMOKE_CACHE $SMOKE_RUNS"
