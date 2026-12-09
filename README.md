# active_matter JEPA baselines on NYU HPC (burst), conda in /scratch

Unzip into `/scratch/$USER/` and run everything from inside the unpacked folder (any folder name works; paths
follow the folder). Keep a running job's folder untouched: requeued jobs re-read its code.
Data is expected at `/scratch/$USER/data/active_matter/data/{train,valid,test}` (already downloaded).

| file | what it does |
|---|---|
| `nyu_env.sh` | all paths; activates the conda env |
| `setup_env.sh` | one-time: course repo, Miniforge in `$SCR/miniforge3`, conda env `amjepa` with PyTorch |
| `run.sh` | runs a command in the env from this folder: `./run.sh python am_jepa.py ...` |
| `smoke_cpu.sh` | CPU smoke test on 2 files per split |
| `slurm/build_cache.sbatch` | full 224x224 cache (CPU job) |
| `slurm/train_array.sbatch` | none / VICReg / SVReg, one GPU each |
| `am_jepa.py` | build-cache, train, summarize (your criterion: `my_criterion()`) |

## 1. One-time environment (interactive CPU job, ~10-15 min)
```bash
srun --cpus-per-task=4 --mem=16GB --time=02:00:00 --pty /bin/bash
cd /scratch/$USER/am_jepa && bash setup_env.sh
```
If `conda init` from an older install added a block to `~/.bashrc`, comment it out so it can't shadow this one.

**GPU driver check (first time you get a GPU node):** `nvidia-smi` shows the driver version. The default PyPI
PyTorch is a CUDA 13.x build and needs driver >= 580. With an older driver, install a CUDA 12 build into the env:
`./run.sh pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu126` (driver >= 525).
Training stops with this hint if it finds a GPU it cannot use.

## 2. CPU smoke test (same interactive job is fine, ~15-30 min)
```bash
bash smoke_cpu.sh
```
Builds a 224x224 cache from 2 files per split (checked against the repo's loader), runs 4 training steps +
evaluation for none, VICReg and SVReg, and prints a summary table. Remove `$SCR/am_cache_smoke` and
`$SCR/am_runs_smoke` afterwards.

## 3. Full cache, then training
First set the course account and allowed partitions in both `slurm/*.sbatch` (lines starting `##SBATCH`:
remove one `#`). To find them: `sacctmgr -nP show assoc user=$USER format=account,partition,qos` and `sinfo -s`.
```bash
sbatch slurm/build_cache.sbatch                # ~33 GB in $SCR/am_cache/res224
sbatch slurm/train_array.sbatch                # after the cache job finishes
squeue -u $USER; tail -f logs/am_jepa_<jobid>_1.out
./run.sh python am_jepa.py summarize --runs $RUNS --res 224    # table + curves in $RUNS
```
Spot preemption is handled: jobs carry `--requeue`, and training checkpoints every epoch, every 15 minutes inside
an epoch, and on SIGTERM; a requeued job resumes where it stopped. The first log lines show the GPU, the precision
chosen (`auto`: bf16 on A100/L4/H100, fp16 on V100/T4) and a measured time per step with a projected run time.

## 5. Reference baseline with the course repo's own code (v2)
```bash
./run.sh pip install wandb                       # the repo imports wandb (logged offline)
sbatch slurm/train_repo.sbatch                   # VICReg via physics_jepa.train_jepa + configs/train_activematter_fall26.yaml
sbatch --export=ALL,VARIANT=none slurm/train_repo.sbatch    # optional: same without anti-collapse terms
# when it finishes (checkpoints every 2 epochs in /scratch/$USER/fall26/checkpoints/<run>_<date>/):
sbatch --export=ALL,CKPT_DIR=/scratch/$USER/fall26/checkpoints/<run>_<date>,LABEL=repo_vicreg slurm/evaluate.sbatch
```
`evaluate` runs the identical diagnostics and probes (same held-out trajectories, same z-scoring) and writes
`$RUNS/history_repo_vicreg.json` for `collapse_check.ipynb`. The repo cannot resume: a spot preemption restarts it.

`am_jepa.py train` now matches the repo's optimizer: AdamW betas (0.9, 0.95) and no warmup (the repo only applies
`lr_scheduler_warmup_epochs` to streaming datasets, so with this dataset its warmup is 0). Runs from v1 used
betas (0.9, 0.999) and 2 warmup epochs; give new runs a `--tag`.
