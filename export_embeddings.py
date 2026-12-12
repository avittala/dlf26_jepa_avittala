#!/usr/bin/env python
"""Export frozen-encoder embeddings in the course scorer's format (score.py), one .npz per run.

For every run folder in --runs that has a last.pt, the trained encoder embeds every window of every split:
  X_train, X_val, X_test         pooled 128-d features of the context window (frames t0 .. t0+F-1), float32
  y_train, y_val, y_test         raw labels (alpha, zeta), read from the cache metadata (taken from the HDF5 files)
  ids_train, ids_val, ids_test   "file:object:t0", the ids score.py expects
  num_frames                     F
Windows are all t0 = 0 .. T - 2F (stride 1), i.e. 12,950 / 1,776 / 1,924 with F = 4, as score.py requires.
With --include-init (default on), the untrained encoder of each seed is exported too (untrained_s<seed>.npz), as the
"before training" reference for the scorer.

  python export_embeddings.py --runs $RUNS --cache $CACHE --repo-dir $REPO --out $SCR/am_embeddings
Then: python score.py $SCR/am_embeddings/*.npz           (validation MSE)
      python score.py --test $SCR/am_embeddings/*.npz    (test MSE, final numbers only)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import am_jepa as A                                                    # noqa: E402
from check_test_mse import namespace, run_dirs                         # noqa: E402

SPLIT_NAMES = {"train": "train", "val": "valid", "test": "test"}       # score.py name -> our name


def export(enc, pred, S, a, device, amp, out_file):
    F_ = a.num_frames
    arrays = {"num_frames": np.int64(F_)}
    for s, ours in SPLIT_NAMES.items():
        sp = S[ours]
        W = sp.windows(range(sp.X.shape[0]), 1, F_)                    # every window, stride 1
        pooled = A.embed(enc, pred, sp, W, F_, device, amp)[0]
        trajs, labels = sp.meta["trajectories"], sp.meta["labels"]
        tr, t0 = W[:, 0].tolist(), W[:, 1].tolist()
        arrays[f"X_{s}"] = pooled.numpy().astype(np.float32)
        arrays[f"y_{s}"] = np.array([labels[i] for i in tr], dtype=np.float64)
        arrays[f"ids_{s}"] = np.array([f"{trajs[i][0]}:{trajs[i][1]}:{t}" for i, t in zip(tr, t0)])
        assert np.isfinite(arrays[f"X_{s}"]).all(), f"non-finite embeddings in {s}"
        A.log(f"  {s}: {len(W)} windows x {pooled.shape[1]} dims")
    tmp = out_file.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(out_file)
    A.log(f"wrote {out_file}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--repo-dir", required=True)
    p.add_argument("--out", required=True, help="folder for the .npz files")
    p.add_argument("--only", nargs="*", default=None, help="export only these run folder names")
    p.add_argument("--include-init", action=argparse.BooleanOptionalAction, default=True,
                   help="also export the untrained encoder of each seed (untrained_s<seed>.npz)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--precision", default="fp32", choices=["auto", "fp32", "fp16", "bf16"],
                   help="fp32 by default: exact embeddings for the final scores (bf16 is faster)")
    p.add_argument("--data-device", default="auto")
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    args.linear_epochs, args.test_window_stride, args.also_valid, args.flat = 1, 1, False, False   # unused here

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    mu, _ = A.import_repo(args.repo_dir)
    dirs = run_dirs(args.runs, args.only)
    A.log(f"{len(dirs)} runs: {', '.join(d.name for d in dirs)}")
    device = amp = None
    data_key = arch_key = S = build = None
    done_init = set()
    for d in dirs:
        targets = [(out / f"{d.name}.npz", "trained")]
        ck = torch.load(d / "last.pt", map_location="cpu", weights_only=False)
        cfg = ck["config"]
        if args.include_init:
            targets.append((out / f"untrained_s{cfg['seed']}.npz", "untrained"))
        todo = [(f, kind) for f, kind in targets if args.overwrite or not f.exists()]
        todo = [(f, kind) for f, kind in todo if not (kind == "untrained" and f in done_init)]
        if not todo:
            A.log(f"{d.name}: already exported"); continue
        if ck.get("mid") is not None or ck["epoch"] < cfg["epochs"]:
            A.log(f"warning: {d.name} is not finished (epoch {ck['epoch']}/{cfg['epochs']}); exporting its latest weights")
        a = namespace(cfg, args)
        if device is None:
            device, amp = A.setup_device(a)
        dk = json.dumps({k: cfg.get(k) for k in A.TEST_DATA_KEYS}, sort_keys=True)
        if dk != data_key:
            S, data_dev, C_in = A.setup_data(a, device)
            if not A.attach_test_split(S, a, data_dev, 1):
                raise SystemExit(f"no test split in {Path(a.cache) / f'res{a.res}'}: SPLITS=test sbatch slurm/build_cache.sbatch")
            data_key, arch_key = dk, None
        ak = json.dumps({k: cfg.get(k) for k in A.TEST_ARCH_KEYS}, sort_keys=True)
        if ak != arch_key:
            build, _, _ = A.model_builder(a, mu, C_in, device)
            arch_key = ak
        for f, kind in todo:
            enc, pred = build(a.seed)                                 # same seed -> the run's exact initial weights
            if kind == "trained":
                enc.load_state_dict(ck["enc"]); pred.load_state_dict(ck["pred"])
            A.log(f"{d.name}: exporting the {kind} encoder -> {f.name}")
            export(enc, pred, S, a, device, amp, f)
            if kind == "untrained":
                done_init.add(f)
            del enc, pred
            if device.type == "cuda":
                torch.cuda.empty_cache()
        del ck


if __name__ == "__main__":
    main()
