# Paths and Python environment for NYU HPC. Sourced by every script here.
export SCR=${SCR:-/scratch/$USER}
export PROJ=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)  # this folder (wherever it is unpacked)
export THE_WELL_DATA_DIR=$SCR/data                        # the course repo reads $THE_WELL_DATA_DIR/active_matter/...
export RAW=$SCR/data/active_matter                        # data/{train,valid,test}/*.hdf5 (already downloaded)
export CACHE=$SCR/am_cache                                # resized arrays: $CACHE/res224/{train,valid}.npy (~33 GB)
export RUNS=$SCR/am_runs                                  # checkpoints, history.json, summaries
export REPO=$SCR/physical-representation-learning         # course repo (imported for model blocks and VICReg)
export CONDA_DIR=$SCR/miniforge3                          # conda installation (Miniforge: conda-forge channel)
export CONDA_ENV=amjepa
export HF_HOME=$SCR/.hf_cache
export PIP_CACHE_DIR=$SCR/.cache/pip                      # keep pip's cache out of the small home quota
export PYTHONUNBUFFERED=1
if [ -f "$CONDA_DIR/etc/profile.d/conda.sh" ]; then
    source "$CONDA_DIR/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV" 2>/dev/null || true
fi
