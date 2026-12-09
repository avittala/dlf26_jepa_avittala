#!/bin/bash
# One-time setup: Miniforge in $SCR/miniforge3, a conda env with PyTorch, and the course repo.
# Run it on a compute node (login nodes allow only 2 GB of memory and may run a different OS):
#   srun --cpus-per-task=4 --mem=16GB --time=02:00:00 --pty /bin/bash
#   cd /scratch/$USER/am_jepa && bash setup_env.sh
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/nyu_env.sh"
mkdir -p "$CACHE" "$RUNS" "$PROJ/logs" "$PIP_CACHE_DIR"

# 1. course repo
[ -d "$REPO" ] || git clone https://github.com/helenqu/physical-representation-learning "$REPO"
git -C "$REPO" log -1 --format="course repo at %h %s"

# 2. Miniforge (skipped if already installed)
if [ ! -x "$CONDA_DIR/bin/conda" ]; then
    url=https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    (command -v wget >/dev/null && wget -q -O "$SCR/miniforge.sh" "$url") || curl -fsSL -o "$SCR/miniforge.sh" "$url"
    bash "$SCR/miniforge.sh" -b -p "$CONDA_DIR"
    rm "$SCR/miniforge.sh"
fi
source "$CONDA_DIR/etc/profile.d/conda.sh"

# 3. environment + packages
conda env list | grep -q "^$CONDA_ENV " || conda create -y -n "$CONDA_ENV" python=3.11
conda activate "$CONDA_ENV"
pip install --upgrade pip
pip install ${TORCH_SPEC:-torch}        # PyPI wheel: CUDA 12.x build, bundles CUDA/cuDNN, also runs on CPU
pip install hydra-core omegaconf einops timm h5py "huggingface_hub>=0.25" pandas matplotlib wandb   # wandb: imported by the repo
pip install --no-deps the-well
python -c "import torch, h5py, timm, the_well; print('torch', torch.__version__, '| CUDA build', torch.version.cuda, '| GPU visible:', torch.cuda.is_available())"
conda clean -y --all >/dev/null
echo "environment ready. Run commands with: ./run.sh python am_jepa.py ..."
