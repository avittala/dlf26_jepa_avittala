#!/bin/bash
# Smoke test for a slow-channel criterion: CRIT=mine (default), vicreg_slow_per_channel or svreg_slow_whitened, on the 2-file smoke cache (CPU, ~10-20 min), e.g.
#   srun --account=ds_ga_1008_002-2026fa --partition=n2c48m24 --cpus-per-task=8 --mem=20G --time=01:00:00 --pty /bin/bash
#   cd /scratch/$USER/am_jepa && bash smoke_mine.sh
# Checks: default hyperparameters train and log; --hp overrides reach the criterion; a typo in --hp fails loudly;
# the run resumes from its checkpoint.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source nyu_env.sh
CRIT=${CRIT:-mine}
SMOKE_CACHE=$SCR/am_cache_smoke; SMOKE_RUNS=$SCR/am_runs_smoke_$CRIT
rm -rf "$SMOKE_RUNS"
./run.sh python am_jepa.py build-cache --raw "$RAW" --out "$SMOKE_CACHE" --res 224 --max-files 2 --repo-dir "$REPO"  # skips if built
COMMON=(--cache "$SMOKE_CACHE" --runs "$SMOKE_RUNS" --repo-dir "$REPO" --precision fp32 --max-steps-per-epoch 4
        --micro-batch 8 --global-batch 16 --diag-windows 32 --linear-epochs 20 --probe-window-stride 8)

echo "== 1. $CRIT with default hyperparameters, 2 epochs"
./run.sh python am_jepa.py train --criterion "$CRIT" --epochs 2 --tag _smoke "${COMMON[@]}"

echo "== 2. rerun the same command: should print 'resumed ... after epoch 2' and add no epochs"
./run.sh python am_jepa.py train --criterion "$CRIT" --epochs 2 --tag _smoke "${COMMON[@]}"

echo "== 3. overrides reach the criterion"
./run.sh python am_jepa.py train --criterion "$CRIT" --epochs 1 --tag _smoke_k2 \
    --hp '{"K": 2, "lambda_s": 5.0, "lambda_r": 1.0}' "${COMMON[@]}"

echo "== 4. a misspelt key must fail"
if ./run.sh python am_jepa.py train --criterion "$CRIT" --epochs 1 --tag _smoke_typo \
       --hp '{"k": 2}' "${COMMON[@]}" > /dev/null 2>&1; then
    echo "FAIL: misspelt hyperparameter was accepted"; exit 1
else
    echo "ok: misspelt hyperparameter rejected"
fi

echo "== results"
./run.sh python - "$SMOKE_RUNS" "$CRIT" <<'PY'
import json, sys, math
from pathlib import Path
for d in sorted(Path(sys.argv[1]).glob(f"{sys.argv[2]}_smoke*")):
    h = json.loads((d / "history.json").read_text())
    print(d.name, "criterion_hp", h["config"]["criterion_hp"])
    for r in h["history"]:
        tr = r.get("train", {})
        assert all(math.isfinite(v) for v in tr.values()), f"non-finite train log in {d.name}"
        keys = ["slow_ratio", "svreg_b_term", "svreg_b_min_std", "svreg_r_term", "slow_ratio_max", "b_min_std", "r_min_std"]
        print(f"  epoch {r['epoch']}: " + ", ".join(f"{k} {tr[k]:.4g}" for k in keys if k in tr)
              + f" | share_between_trace {r['share_between_trace']:.4f}, slow {r.get('share_between_slow', float('nan')):.4f}")
        if "probe" in r and "ridge" in r["probe"]["pooled"]:
            print("    ridge (pooled):", r["probe"]["pooled"]["ridge"])
    assert [r["epoch"] for r in h["history"]] == list(range(len(h["history"]))), "epochs not contiguous"
print("smoke test passed")
PY
echo "Clean up with: rm -rf $SMOKE_RUNS"
