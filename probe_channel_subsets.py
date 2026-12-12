#!/usr/bin/env python
"""Which channels carry alpha and zeta? Ridge and kNN on subsets of a slow-channel run's pooled features.

For one run folder (a slow-channel criterion, so its config has K), the frozen encoder in last.pt is embedded once and
the pooled 128-d features are probed on these channel subsets:
  slow        channels [:K]          (the slow channels)
  rest        channels [K:]          (the other 128-K channels)
  all         all 128 channels       (what the reported probes use)
  rand_rest   K random rest channels, averaged over --n-random draws (a size-matched control for "slow")
Probes are the course ones without the SGD linear layer: closed-form ridge (lambda chosen on held-out train
trajectories) and kNN (k and metric chosen the same way); features are standardized with fit-set statistics, exactly
as in am_jepa.probe_features. Fit on train, select on held-out train, score on valid and test (test if cached).

Reading it: if `slow` ~ `all`, alpha/zeta live in the slow channels and the rest channels add nothing to the probes;
if `rest` is good too (or `all` clearly beats `slow`), the rest channels carry real information. `rand_rest` tells
whether the slow channels beat an equally small set of ordinary channels.

It also splits each channel's token variance (validation and test windows) into three parts,
  Var(z) = Var_l(mu_l)            positional: the map that is the same in every window (mu_l = mean over windows at l)
         + Var_w(zbar_w)          between-window: differences of the window means (what pooled probes see)
         + remainder              content-dependent spatial structure
and reports each part's share of the total for the slow / rest / all channels. Because mu_l is estimated from a finite
set of trajectories, the plain positional share includes sampling noise; the split-half estimate (the covariance of
mu_l computed from two disjoint halves of the trajectories) removes that noise. The same numbers for the untrained
encoder are given as a reference (--no-init to skip). A large positional share in the rest channels means VICReg's
token floor is being met by a fixed spatial map, which is what subtracting the location mean would remove.

Writes <run>/channel_subsets.json and prints the tables.
  python probe_channel_subsets.py --run $RUNS/vicreg_slow_per_channel_k4_ls5_res224_s0 --cache $CACHE --repo-dir $REPO
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import am_jepa as A                                                    # noqa: E402
from check_test_mse import namespace                                   # noqa: E402


def probe_subset(cols, E, Y, splits, a, device):
    """Ridge + kNN on the given columns; returns {split: {"ridge": {...}, "knn": {...}}}."""
    sub = {k: v[:, cols] for k, v in E.items()}
    mu, sd = sub["fit"].mean(0), sub["fit"].std(0).clamp_min(1e-6)
    sub = {k: (v - mu) / sd for k, v in sub.items()}
    lam = min((float(np.mean(A._mse(A.ridge(sub["fit"], Y["fit"], [sub["sel"]], l)[0], Y["sel"]))), l)
              for l in [1e-6, 1e-4, 1e-2, 1e-1])[1]
    best = None
    for metric in ["euclidean", "cosine"]:
        for k in [k for k in a.k_grid if k <= len(sub["fit"])]:
            m = float(np.mean(A._mse(A.knn(sub["fit"], Y["fit"], sub["sel"], k, metric, device), Y["sel"])))
            if best is None or m < best[0]:
                best = (m, k, metric)
    out = {}
    for s in splits:
        rv = A._mse(A.ridge(sub["fit"], Y["fit"], [sub[s]], lam)[0], Y[s])
        kv = A._mse(A.knn(sub["fit"], Y["fit"], sub[s], best[1], best[2], device), Y[s])
        out[s] = {"ridge": {"alpha": rv[0], "zeta": rv[1], "mean": float(np.mean(rv)), "lam": lam},
                  "knn": {"alpha": kv[0], "zeta": kv[1], "mean": float(np.mean(kv)), "k": best[1], "metric": best[2]}}
    return out


def variance_parts(Z, traj):
    """Z: (N windows, L locations, D channels) tokens; traj: (N,) trajectory index of each window.
    Per-channel parts of the token variance: positional, positional (split-half, noise-free), between-window, rest."""
    Z = Z.double()
    g = Z.mean((0, 1))
    mu = Z.mean(0)                                                      # (L, D) location means over windows
    zbar = Z.mean(1)                                                    # (N, D) window means
    total = ((Z - g) ** 2).mean((0, 1))
    pos = ((mu - g) ** 2).mean(0)
    btw = ((zbar - g) ** 2).mean(0)
    ids = torch.unique(traj)
    half = torch.isin(traj, ids[0::2])                                  # split by trajectory, not by window
    muA, muB = Z[half].mean(0), Z[~half].mean(0)
    pos_sh = ((muA - muA.mean(0)) * (muB - muB.mean(0))).mean(0)       # E[(muA-gA)(muB-gB)]: noise cancels
    return {"total": total, "positional": pos, "positional_split_half": pos_sh, "between": btw,
            "content_spatial": total - pos - btw}


def shares(parts, cols):
    t = float(parts["total"][cols].sum())
    return {k: float(v[cols].sum()) / t for k, v in parts.items() if k != "total"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run folder with last.pt (a slow-channel criterion)")
    p.add_argument("--cache", required=True)
    p.add_argument("--repo-dir", required=True)
    p.add_argument("--k", type=int, default=None, help="number of slow channels (default: K from the run's config)")
    p.add_argument("--n-random", type=int, default=10, help="draws for the size-matched random-rest control")
    p.add_argument("--init", action=argparse.BooleanOptionalAction, default=True,
                   help="also decompose the untrained encoder's variance (valid only), as a reference")
    p.add_argument("--precision", default="auto", choices=["auto", "fp32", "fp16", "bf16"])
    p.add_argument("--data-device", default="auto")
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    args.linear_epochs, args.test_window_stride, args.also_valid, args.flat = 1, 1, False, False   # unused here

    run = Path(args.run)
    ck = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    K = args.k or (cfg.get("criterion_hp") or {}).get("K")
    if not K:
        raise SystemExit(f"{run.name}: no K in its config ({cfg['criterion']}); pass --k")
    a = namespace(cfg, args)
    mu, _ = A.import_repo(args.repo_dir)
    device, amp = A.setup_device(a)
    S, data_dev, C_in = A.setup_data(a, device)
    splits = ["valid"] + (["test"] if A.attach_test_split(S, a, data_dev, 1) else [])
    if "test" not in splits:
        A.log("warning: no test split cached; reporting valid only")
    build, _, _ = A.model_builder(a, mu, C_in, device)
    enc, pred = build(a.seed)
    enc.load_state_dict(ck["enc"]); pred.load_state_dict(ck["pred"])
    A.log(f"{run.name}: epoch {ck['epoch']}, K = {K}; embedding train (fit + held-out) and {', '.join(splits)}")

    emb = lambda split, W: A.embed(enc, pred, S[split], W, a.num_frames, device, amp)[0]
    E = {"fit": emb("train", S["W_fit"]), "sel": emb("train", S["W_sel"])}
    Y = {"fit": S["train"].y[S["W_fit"][:, 0]], "sel": S["train"].y[S["W_sel"][:, 0]]}
    Wof = lambda s: S["W_val"] if s == "valid" else S["W_test"]
    var = {}
    for s in splits:
        W = Wof(s)
        pooled, flat, _, _ = A.embed(enc, pred, S[s], W, a.num_frames, device, amp, keep_flat=True)
        E[s], Y[s] = pooled, S[s].y[W[:, 0]]
        D = pooled.shape[1]
        var[s] = variance_parts(flat.view(len(W), -1, D), torch.as_tensor(W[:, 0]).cpu())
        del flat
    D = E["fit"].shape[1]
    if args.init:
        e0, p0 = build(a.seed)
        _, flat, _, _ = A.embed(e0, p0, S["valid"], S["W_val"], a.num_frames, device, amp, keep_flat=True)
        var["valid_untrained"] = variance_parts(flat.view(len(S["W_val"]), -1, D), torch.as_tensor(S["W_val"][:, 0]).cpu())
        del flat, e0, p0

    subsets = {"slow": list(range(K)), "rest": list(range(K, D)), "all": list(range(D))}
    res = {name: probe_subset(cols, E, Y, splits, a, device) for name, cols in subsets.items()}
    rng = np.random.default_rng(0)
    draws = [probe_subset(sorted(rng.choice(np.arange(K, D), K, replace=False).tolist()), E, Y, splits, a, device)
             for _ in range(args.n_random)]
    res["rand_rest"] = {s: {pr: {t: float(np.mean([d[s][pr][t] for d in draws])) for t in ["alpha", "zeta", "mean"]}
                            for pr in ["ridge", "knn"]} for s in splits}
    for s in splits:
        for pr in ["ridge", "knn"]:
            res["rand_rest"][s][pr]["sd_mean"] = float(np.std([d[s][pr]["mean"] for d in draws]))

    subsets_v = {"slow": list(range(K)), "rest": list(range(K, D)), "all": list(range(D))}
    variance = {s: {name: shares(var[s], cols) for name, cols in subsets_v.items()} for s in var}
    out = {"run": run.name, "epoch": ck["epoch"], "K": K, "n_random": args.n_random, "results": res,
           "variance_shares": variance}
    (run / "channel_subsets.json").write_text(json.dumps(out, indent=1))
    A.log(f"wrote {run / 'channel_subsets.json'}")
    for s in splits:
        print(f"\n=== {run.name}, {s} split: MSE on z-scored targets (lower is better) ===")
        print(f"{'subset':12s} {'dims':>5s} | {'ridge a':>8s} {'ridge z':>8s} {'ridge mean':>10s} | "
              f"{'kNN a':>8s} {'kNN z':>8s} {'kNN mean':>9s}")
        for name in ["slow", "rand_rest", "rest", "all"]:
            r, k = res[name][s]["ridge"], res[name][s]["knn"]
            dims = K if name in ("slow", "rand_rest") else len(subsets[name])
            extra = f"  (+/- {r['sd_mean']:.3f} / {k['sd_mean']:.3f} over draws)" if name == "rand_rest" else ""
            print(f"{name:12s} {dims:5d} | {r['alpha']:8.3f} {r['zeta']:8.3f} {r['mean']:10.3f} | "
                  f"{k['alpha']:8.3f} {k['zeta']:8.3f} {k['mean']:9.3f}{extra}")
    print("\n=== share of each channel group's token variance (sums over channels; positional split-half = noise-free) ===")
    print(f"{'split':16s} {'subset':6s} | {'positional':>10s} {'pos. split-half':>15s} {'between-window':>14s} "
          f"{'content-spatial':>15s}")
    for s in var:
        for name in ["slow", "rest", "all"]:
            v = variance[s][name]
            print(f"{s:16s} {name:6s} | {v['positional']:10.3f} {v['positional_split_half']:15.3f} "
                  f"{v['between']:14.3f} {v['content_spatial']:15.3f}")


if __name__ == "__main__":
    main()
