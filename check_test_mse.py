#!/usr/bin/env python
"""Test-set MSE of the course probes, before and after training, for every run folder in --runs.

For each run folder that has a last.pt (e.g. none_res224_s0, svreg_slow_whitened_k4_res224_s0, ...):
  init  : the encoder as it was before training (rebuilt from the run's seed, i.e. the exact initial weights)
  final : the encoder in last.pt (normally the last epoch)
and for each, the frozen encoder's pooled 128-d features (mean over the 14x14 map) are probed for z-scored alpha and zeta:
  linear: a single linear layer trained with MSE (AdamW, --linear-epochs), weight decay chosen from the run's wd grid
  ridge : the same linear layer solved in closed form (lambda chosen from a small grid)
  kNN   : k and metric (euclidean / cosine) chosen from the run's k grid
Protocol = the one used during training: probes are fit on train trajectories, hyperparameters are chosen on held-out
train trajectories (same seed -> same split), and the chosen probe is scored on every window of the test split.
The valid split is not used for fitting or selection; with --also-valid the same probes are also scored on valid, which
should reproduce the history.json numbers of the last epoch (a sanity check that nothing changed).

Needs the test split in the cache:  python am_jepa.py build-cache --raw $RAW --out $CACHE --res 224 --splits test ...
Writes <run>/test_eval.json for each run and <runs>/test_mse_summary.csv; prints a table. Runs that already have a
test_eval.json with the same settings are skipped (so a preempted job resumes), unless --overwrite.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import am_jepa as A                                                    # noqa: E402

ARCH_KEYS = ["seed", "dims", "num_res_blocks", "res", "out_hw", "num_frames"]
DATA_KEYS = ["res", "seed", "probe_holdout_frac", "probe_window_stride", "num_frames", "window_stride"]


def run_dirs(runs, only):
    ds = sorted(d for d in Path(runs).iterdir() if d.is_dir() and (d / "last.pt").exists())
    if only:
        ds = [d for d in ds if d.name in set(only)]
        missing = set(only) - {d.name for d in ds}
        if missing:
            raise SystemExit(f"no last.pt in: {sorted(missing)}")
    if not ds:
        raise SystemExit(f"no run folders with last.pt in {runs}")
    return ds


def namespace(cfg, args):
    """Run config + this script's settings, in the shape am_jepa's helpers expect."""
    a = argparse.Namespace(**cfg)
    a.cache, a.repo_dir, a.threads = args.cache, args.repo_dir, args.threads
    a.precision, a.data_device, a.cudnn_benchmark = args.precision, args.data_device, cfg.get("cudnn_benchmark", True)
    a.linear_epochs, a.diag_windows = args.linear_epochs, 64
    a.out_hw = cfg.get("out_hw")
    return a


def probe_all(enc, pred, S, a, device, amp, args):
    """Fit on train (W_fit), select on held-out train (W_sel), score on test (and valid)."""
    F_ = a.num_frames
    keep_flat = args.flat
    emb = lambda split, W: A.embed(enc, pred, split, W, F_, device, amp, keep_flat=keep_flat)[:2]
    pf, ff = emb(S["train"], S["W_fit"])
    ps, fs = emb(S["train"], S["W_sel"])
    yfit, ysel = S["train"].y[S["W_fit"][:, 0]], S["train"].y[S["W_sel"][:, 0]]
    out = {}
    for name in ["test"] + (["valid"] if args.also_valid else []):
        split, W = S[name], S[f"W_{name}"]
        pe, fe = emb(split, W)
        ye = split.y[W[:, 0]]
        out[name] = {"pooled": A.probe_features(pf, ps, pe, yfit, ysel, ye, a, device, with_ridge=True)}
        if keep_flat:
            out[name]["flat"] = A.probe_features(ff, fs, fe, yfit, ysel, ye, a, device, with_ridge=False)
    return out


def rows(run, stage, epoch, res):
    for split, r in res.items():
        for feat, p in r.items():
            for probe in ["linear", "ridge", "knn"]:
                if probe in p:
                    q = p[probe]
                    yield {"run": run, "stage": stage, "epoch": epoch, "split": split, "features": feat, "probe": probe,
                           "alpha": q["alpha"], "zeta": q["zeta"], "mean": q["mean"],
                           "chosen": {"linear": f"wd={q.get('wd')}", "ridge": f"lam={q.get('lam')}",
                                      "knn": f"k={q.get('k')} {q.get('metric')}"}[probe]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True, help="folder that contains the run folders (e.g. $RUNS)")
    p.add_argument("--cache", required=True, help="cache root (the folder with res224/{train,valid,test}.npy)")
    p.add_argument("--repo-dir", required=True)
    p.add_argument("--only", nargs="*", default=None, help="evaluate only these run folder names")
    p.add_argument("--linear-epochs", type=int, default=1000, help="same for every run, so linear numbers compare")
    p.add_argument("--test-window-stride", type=int, default=1, help="1 = every window of the test split (like valid)")
    p.add_argument("--also-valid", action=argparse.BooleanOptionalAction, default=True,
                   help="also score on valid (reproduces history.json's last epoch; a sanity check)")
    p.add_argument("--flat", action="store_true", help="also probe flattened 128x14x14 features (slow; SGD linear only)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--precision", default="auto", choices=["auto", "fp32", "fp16", "bf16"])
    p.add_argument("--data-device", default="auto")
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()

    mu, _ = A.import_repo(args.repo_dir)
    dirs = run_dirs(args.runs, args.only)
    A.log(f"{len(dirs)} runs: {', '.join(d.name for d in dirs)}")
    settings = {"linear_epochs": args.linear_epochs, "test_window_stride": args.test_window_stride,
                "also_valid": args.also_valid, "flat": args.flat}
    init_cache_file = Path(args.runs) / "_test_eval_init.json"
    init_cache = json.loads(init_cache_file.read_text()) if init_cache_file.exists() and not args.overwrite else {}

    device = amp = None
    data_key = S = None
    arch_key = build = None
    all_rows = []
    for d in dirs:
        out_file = d / "test_eval.json"
        if out_file.exists() and not args.overwrite:
            prev = json.loads(out_file.read_text())
            if prev.get("settings") == settings:
                A.log(f"{d.name}: {out_file.name} exists with the same settings, reusing it")
                all_rows += list(rows(d.name, "init", 0, prev["init"])) + list(rows(d.name, "final", prev["final_epoch"], prev["final"]))
                continue
        ck = torch.load(d / "last.pt", map_location="cpu", weights_only=False)
        cfg = ck["config"]
        finished = ck.get("mid") is None and ck["epoch"] >= cfg["epochs"]
        if not finished:
            A.log(f"warning: {d.name} is not finished (epoch {ck['epoch']}/{cfg['epochs']}"
                  f"{', mid-epoch' if ck.get('mid') else ''}); evaluating its latest weights anyway")
        a = namespace(cfg, args)
        if device is None:
            device, amp = A.setup_device(a)

        dk = json.dumps({k: cfg.get(k) for k in DATA_KEYS}, sort_keys=True)
        if dk != data_key:                                             # (re)load data only when the split setup differs
            S, data_dev, C_in = A.setup_data(a, device)
            S["W_valid"] = S["W_val"]
            S["test"] = A.Split(Path(a.cache) / f"res{a.res}", "test", data_dev)
            S["W_test"] = S["test"].windows(range(S["test"].X.shape[0]), args.test_window_stride, a.num_frames)
            A.log(f"test: {S['test'].X.shape[0]} trajectories, {len(S['W_test'])} windows")
            data_key, arch_key = dk, None
        ak = json.dumps({k: cfg.get(k) for k in ARCH_KEYS}, sort_keys=True)
        if ak != arch_key:
            build, _, _ = A.model_builder(a, mu, C_in, device)
            arch_key = ak

        # init: identical for runs that share architecture, seed, data split and probe settings -> computed once
        ik = json.dumps({"arch": ak, "data": dk, "settings": settings, "wd": cfg["wd_grid"], "k": cfg["k_grid"]}, sort_keys=True)
        if ik not in init_cache:
            enc, pred = build(a.seed)                                  # same seed as training -> same initial weights
            A.log(f"{d.name}: probing the untrained encoder (seed {a.seed})")
            init_cache[ik] = probe_all(enc, pred, S, a, device, amp, args)
            init_cache_file.write_text(json.dumps(init_cache, indent=1))
        else:
            A.log(f"{d.name}: untrained-encoder results reused (same architecture, seed and probe settings)")
        init_res = init_cache[ik]

        enc, pred = build(a.seed)
        enc.load_state_dict(ck["enc"]); pred.load_state_dict(ck["pred"])
        A.log(f"{d.name}: probing the trained encoder (epoch {ck['epoch']})")
        final_res = probe_all(enc, pred, S, a, device, amp, args)
        rec = {"run": d.name, "criterion": cfg["criterion"], "criterion_hp": cfg.get("criterion_hp"),
               "final_epoch": ck["epoch"], "finished": finished, "settings": settings,
               "n_test_windows": len(S["W_test"]), "init": init_res, "final": final_res}
        out_file.write_text(json.dumps(rec, indent=1))
        all_rows += list(rows(d.name, "init", 0, init_res)) + list(rows(d.name, "final", ck["epoch"], final_res))
        t, i = final_res["test"]["pooled"], init_res["test"]["pooled"]
        A.log(f"{d.name}: test pooled  ridge {i['ridge']['mean']:.3f} -> {t['ridge']['mean']:.3f} | "
              f"linear {i['linear']['mean']:.3f} -> {t['linear']['mean']:.3f} | kNN {i['knn']['mean']:.3f} -> {t['knn']['mean']:.3f}")
        del enc, pred, ck
        if device.type == "cuda":
            torch.cuda.empty_cache()

    import pandas as pd
    df = pd.DataFrame(all_rows)
    csv = Path(args.runs) / "test_mse_summary.csv"
    df.to_csv(csv, index=False)
    A.log(f"wrote {csv}")
    for split in df["split"].unique():
        for feat in df["features"].unique():
            sub = df[(df["split"] == split) & (df["features"] == feat)]
            if sub.empty:
                continue
            wide = sub.pivot_table(index="run", columns=["probe", "stage"], values=["alpha", "zeta", "mean"])
            tab = pd.DataFrame(index=wide.index)
            for probe in ["linear", "ridge", "knn"]:
                if ("mean", probe, "init") not in wide:
                    continue
                for t in ["alpha", "zeta", "mean"]:
                    ini, fin = wide[(t, probe, "init")], wide[(t, probe, "final")]
                    tab[f"{probe} {t}"] = [f"{x:.3f} -> {y:.3f}" for x, y in zip(ini, fin)]
            print(f"\n=== {split} split, {feat} features: MSE on z-scored targets, untrained -> trained "
                  f"(lower is better; 1.0 ~ predicting the mean) ===")
            with pd.option_context("display.width", 250, "display.max_columns", 20):
                print(tab.to_string())


if __name__ == "__main__":
    main()
