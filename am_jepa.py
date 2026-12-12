#!/usr/bin/env python
"""JEPA anti-collapse experiments on The Well's active_matter (BigPurple / Slurm version of the Colab notebook).

Subcommands
  download     fetch the train + valid HDF5 files from Hugging Face (needs internet: run on a login node)
  build-cache  resize every trajectory once and store one array per split: (n_traj, T=81, C=11, R, R)
  train        one criterion, checkpointed every epoch, resumes automatically
  summarize    table + plots across finished/ongoing runs

Defaults reproduce configs/train_activematter_fall26.yaml from the course repo: 4-frame context/target windows
at every start frame, 224x224 inputs (bilinear 256->224, as the repo's loader does), dims [16,32,64,128,128],
res blocks [3,3,3,9,3], 30 epochs, micro-batch 8 accumulated to 256, AdamW lr 1e-3 / wd 0.05, 2 warmup
epochs then cosine to 1e-6, prediction-loss weight 2, VICReg std 40 / cov 2, SIGReg weight 1 with 1024 slices,
input noise std 1.0. Training, probe fitting and model diagnostics use only train and valid. After the last epoch,
train also scores the probes on the test split (untrained vs trained encoder -> <run>/test_eval.json), if that split
has been cached (build-cache --splits test); nothing is ever fit or selected on test.

Evaluation (course protocol): frozen encoder, no input noise; alpha and zeta z-scored with fixed grid constants;
(1) one nn.Linear trained with MSE and (2) kNN regression, on mean-pooled (128-d) and flattened (D*h*w) features.
Probe hyperparameters are chosen on held-out *train* trajectories; MSE is reported on *valid*.
"""
import argparse, inspect, json, math, os, queue, re, shutil, signal, sys, threading, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FALL26 = dict(num_frames=4, window_stride=1, res=224, dims=[16, 32, 64, 128, 128], num_res_blocks=[3, 3, 3, 9, 3],
              epochs=30, micro_batch=8, global_batch=256, lr=1e-3, min_lr=1e-6, weight_decay=0.05, warmup_epochs=2,
              sim_coeff=2.0, std_coeff=40.0, cov_coeff=2.0, bcs_coeff=1.0, num_slices=1024, noise_std=1.0)
HF_REPO = "polymathic-ai/active_matter"
GROUPS = ["t0_fields", "t1_fields", "t2_fields"]
LABEL_MU = torch.tensor([-3.0, 9.0])                                   # mean / std over the 5 x 9 parameter grid
LABEL_SD = torch.tensor([math.sqrt(2.0), math.sqrt(80.0 / 3.0)])       # (same constants as the repo finetuner)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def import_repo(repo_dir):
    sys.path.insert(0, str(repo_dir))
    import physics_jepa.utils.model_utils as mu
    import physics_jepa.model as pm
    return mu, pm


# ============================================================ download
def cmd_download(a):
    from huggingface_hub import snapshot_download
    pats = [f"data/{s}/*.hdf5" for s in a.splits]
    log(f"downloading {pats} from {HF_REPO} to {a.out} (~49 GB for train+valid)")
    snapshot_download(HF_REPO, repo_type="dataset", local_dir=a.out, allow_patterns=pats, max_workers=a.workers)
    for s in a.splits:
        files = sorted(Path(a.out, "data", s).glob("*.hdf5"))
        log(f"{s}: {len(files)} files, {sum(f.stat().st_size for f in files) / 1e9:.1f} GB")


# ============================================================ build-cache
def parse_labels(name):
    m = re.search(r"zeta_(-?\d+(?:\.\d+)?)_alpha_(-?\d+(?:\.\d+)?)", name)
    return [float(m.group(2)), float(m.group(1))]                      # [alpha, zeta]


def read_schema(f):
    import h5py
    schema = []
    for g in GROUPS:
        if g in f:
            for name, ds in f[g].items():
                if isinstance(ds, h5py.Dataset):
                    comp = tuple(ds.shape[4:])
                    d = int(np.prod(comp)) if comp else 1
                    names = [name] if not comp else [f"{name}_{''.join(map(str, ix))}" for ix in np.ndindex(*comp)]
                    schema.append((f"{g}/{name}", d, names))
    return schema


def resize(x, res, method):                                             # x: (T, C, H, W) float32
    if x.shape[-1] == res:
        return x
    if method == "area":
        assert x.shape[-1] % res == 0, "area resize needs an integer factor"
        return F.avg_pool2d(x, x.shape[-1] // res)
    return F.interpolate(x, size=(res, res), mode="bilinear", align_corners=False)   # the repo's resize


def cmd_build_cache(a):
    import h5py
    torch.set_num_threads(a.threads)
    out_dir = Path(a.out) / f"res{a.res}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in a.splits:
        files = sorted(Path(a.raw, "data", split).glob("*.hdf5"))
        assert files, f"no HDF5 files in {Path(a.raw, 'data', split)}; run download first"
        if a.max_files:
            files = files[:a.max_files]
        out_npy = out_dir / f"{split}.npy"
        if out_npy.exists() and (out_dir / f"{split}.json").exists() and not a.overwrite:
            log(f"{split}: {out_npy} exists (use --overwrite to rebuild)"); continue
        with h5py.File(files[0], "r") as f:
            schema = read_schema(f)
            _, T, H, W = f[schema[0][0]].shape
        method = a.resize if a.resize != "auto" else ("bilinear" if (H % a.res or a.res == 224) else "area")
        counts = []
        for p in files:
            with h5py.File(p, "r") as f:
                counts.append(f[schema[0][0]].shape[0])
        C = sum(d for _, d, _ in schema)
        log(f"{split}: {len(files)} files, {sum(counts)} trajectories, T={T}, C={C}, {H}x{W} -> {a.res}x{a.res} "
            f"({method}), {a.dtype}: {sum(counts) * T * C * a.res ** 2 * np.dtype(a.dtype).itemsize / 2**30:.1f} GiB")
        tmp = out_dir / f"{split}.partial.npy"
        arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=a.dtype, shape=(sum(counts), T, C, a.res, a.res))
        trajs, labels, k, t0 = [], [], 0, time.time()
        for i, p in enumerate(files):
            with h5py.File(p, "r") as f:
                assert read_schema(f) == schema, f"{p.name}: field layout differs"
                scal = {kk: float(np.array(f["scalars"][kk])) for kk in f["scalars"]}
                lab = [scal["alpha"], scal["zeta"]]
                assert np.allclose(lab, parse_labels(p.name)), (p.name, scal)
                for obj in range(counts[i]):
                    parts = [f[path][obj].reshape(T, H, W, d) for path, d, _ in schema]
                    x = torch.from_numpy(np.concatenate(parts, -1)).permute(0, 3, 1, 2).float()
                    arr[k] = resize(x, a.res, method).numpy().astype(a.dtype)
                    trajs.append([p.name, obj]); labels.append(lab); k += 1
            log(f"[{split}] {i + 1}/{len(files)} {p.name} ({time.time() - t0:.0f}s)")
        arr.flush()
        rel = verify_cache_against_repo(a, split, arr, method, [p.name for p in files]) if a.repo_dir else None
        del arr
        os.replace(tmp, out_npy)
        meta = {"split": split, "trajectories": trajs, "labels": labels, "channels": [n for _, _, ns in schema for n in ns],
                "T": T, "src_res": H, "res": a.res, "resize": method, "dtype": a.dtype, "source": HF_REPO,
                "verified_rel_diff_vs_repo": rel}
        (out_dir / f"{split}.json").write_text(json.dumps(meta))
        log(f"{split}: wrote {out_npy}")


def verify_cache_against_repo(a, split, arr, method, used):
    sys.path.insert(0, str(a.repo_dir))
    from physics_jepa.data import WellDatasetForJEPA
    ds = WellDatasetForJEPA(a.raw, num_frames=a.num_frames, split=split,
                            resolution=(a.res, a.res) if method == "bilinear" else None, stride=1)
    worst = 0.0
    order = {}
    for name in used:                                                     # trajectory -> row in our array
        import h5py
        with h5py.File(Path(a.raw, "data", split, name), "r") as f:
            n = f[read_schema(f)[0][0]].shape[0]
        for o in range(n):
            order[(name, o)] = len(order)
    cand = [i for i, (fn, _, _) in enumerate(ds.index) if Path(fn).name in set(used)]
    for i in [cand[0], cand[len(cand) // 2], cand[-1]]:
        fname, obj, t0 = ds.index[i]
        k = order[(Path(fname).name, int(obj))]
        s = ds[i]
        ref = s["context"].permute(1, 0, 2, 3).float()                  # (F, C, R, R)
        if method == "area":
            ref = resize(ref, a.res, "area")
        ours = torch.from_numpy(np.asarray(arr[k, t0:t0 + a.num_frames], dtype=np.float32))
        assert ref.shape == ours.shape, (ref.shape, ours.shape)
        assert np.allclose(np.ravel(s["physical_params"]), parse_labels(fname))
        worst = max(worst, float((ref - ours).abs().max() / ref.abs().max().clamp_min(1e-12)))
    tol = 2e-3 if a.dtype == "float16" else 1e-5
    assert worst < tol, f"cache differs from the repo loader: max rel diff {worst:.2e}"
    log(f"  {split}: matches the repo loader on 3 windows (max rel diff {worst:.1e}), labels match")
    return worst


# ============================================================ data in memory
class Split:
    def __init__(self, cache_dir, split, device):
        meta = json.loads(Path(cache_dir, f"{split}.json").read_text())
        mm = np.load(Path(cache_dir, f"{split}.npy"), mmap_mode="r")
        log(f"loading {split} {mm.shape} {mm.dtype} ({mm.nbytes / 2**30:.1f} GiB) into {device}")
        X = torch.empty(mm.shape, dtype=torch.from_numpy(mm[:1].copy()).dtype, device=device)
        for i in range(0, mm.shape[0], 8):
            X[i:i + 8] = torch.from_numpy(np.ascontiguousarray(mm[i:i + 8]))
        self.X, self.meta = X, meta
        self.y = (torch.tensor(meta["labels"], dtype=torch.float32) - LABEL_MU) / LABEL_SD
        self.T = mm.shape[1]

    def windows(self, traj_ids, stride, F_):
        t0s = torch.arange(0, self.T - 2 * F_ + 1, stride)
        tr = torch.as_tensor(list(traj_ids))
        return torch.stack([tr.repeat_interleave(len(t0s)), t0s.repeat(len(tr))], 1)

    def batch(self, w, F_, device):
        X = self.X
        t = w[:, 1:2].to(X.device) + torch.arange(2 * F_, device=X.device)
        x = X[w[:, 0:1].to(X.device), t]                                 # (B, 2F, C, R, R)
        if x.device != device:
            x = x.pin_memory().to(device, non_blocking=True)
        x = x.float().permute(0, 2, 1, 3, 4)                             # (B, C, 2F, R, R)
        return x[:, :, :F_].contiguous(), x[:, :, F_:].contiguous()


class Prefetcher:
    """Builds the next micro-batches on a background thread while the GPU works (CPU-resident data)."""
    def __init__(self, split, W, mb, F_, device, depth=6):
        self.q, self.n = queue.Queue(depth), len(W) // mb
        def work():
            for j in range(self.n):
                self.q.put(split.batch(W[j * mb:(j + 1) * mb], F_, device))
            self.q.put(None)
        threading.Thread(target=work, daemon=True).start()

    def __iter__(self):
        while (b := self.q.get()) is not None:
            yield b


# ============================================================ model
def build_encoder_class(mu):
    class ScalableConvEncoder(nn.Module):
        """The repo's ConvEncoder (num_frames=4) with a configurable spatial stride per stage, so it also runs on
        downsampled inputs. With every stride 2 it is the repo encoder (same modules; checked at startup)."""
        def __init__(self, in_chans, dims, num_res_blocks, spatial_strides):
            super().__init__()
            self.dims = dims
            stem = nn.Sequential(nn.Conv3d(in_chans, dims[0], kernel_size=(1, 4, 4), padding="same"),
                                 mu.LayerNorm(dims[0], data_format="channels_first"))
            self.downsample_layers = nn.ModuleList([stem])
            for i, ts in enumerate([2, 1, 2]):
                k = (ts, spatial_strides[i], spatial_strides[i])
                self.downsample_layers.append(nn.Sequential(mu.LayerNorm(dims[i], data_format="channels_first"),
                                                            nn.Conv3d(dims[i], dims[i + 1], kernel_size=k, stride=k)))
            for i in range(3, len(dims) - 1):
                s = spatial_strides[i]
                self.downsample_layers.append(nn.Sequential(mu.LayerNorm(dims[i], data_format="channels_first"),
                                                            nn.Conv2d(dims[i], dims[i + 1], kernel_size=s, stride=s)))
            self.res_blocks = nn.ModuleList([nn.Sequential(*[mu.ResidualBlock(dims[i], num_spatial_dims=3 if i < 3 else 2)
                                                             for _ in range(num_res_blocks[i])]) for i in range(len(dims))])

        def forward(self, x):
            for i in range(len(self.dims)):
                x = self.downsample_layers[i](x)
                if x.dim() == 5:          # squeeze time only (the repo's squeeze(2) also drops a 1x1 spatial axis)
                    x = x.squeeze(2)
                x = self.res_blocks[i](x)
            return x
    return ScalableConvEncoder


# ============================================================ regularizers
# fn(emb, step, **hp) -> (loss, logs). emb: 'ctx', 'tgt', 'pred' maps (B, D, h, w) in fp32; step: micro-step index.
def to_Z(x, mode):
    if mode == "tokens":
        return x.permute(0, 2, 3, 1).reshape(-1, x.shape[1])            # (B*h*w, D)
    if mode == "flat":
        return x.permute(0, 2, 3, 1).flatten(1)                          # (B, h*w*D), repo order
    if mode == "pooled":
        return x.mean(dim=(2, 3))                                        # (B, D)
    raise ValueError(mode)


def random_directions(dim, k, step, seed, device):
    g = torch.Generator(device=device).manual_seed(int(seed) * 1_000_003 + int(step))
    A = torch.randn(dim, k, device=device, generator=g)
    return A / A.norm(dim=0, keepdim=True)


def no_reg(emb, step, **hp):
    return emb["pred"].new_zeros(()), {}


def make_vicreg(pm):
    def vicreg_reg(emb, step, std_coeff=40.0, cov_coeff=2.0, n_chunks=5, min_rows_per_chunk=16):
        # The repo's vicreg_loss_3d on (pred, tgt), sim_coeff=0 (prediction MSE is added once for all criteria).
        # Fewer chunks only if a chunk would have < min_rows_per_chunk rows (never at 224: 1568 rows / 5).
        rows = emb["pred"].shape[0] * emb["pred"].shape[2] * emb["pred"].shape[3]
        if min_rows_per_chunk:
            n_chunks = max(1, min(n_chunks, rows // min_rows_per_chunk))
        out = pm.vicreg_loss_3d(emb["pred"].unsqueeze(2), emb["tgt"].unsqueeze(2), sim_coeff=0.0,
                                std_coeff=std_coeff, cov_coeff=cov_coeff, n_chunks=n_chunks)
        return out["loss"], {"std_loss": out["std_loss"].detach(), "cov_loss": out["cov_loss"].detach()}
    return vicreg_reg


def epps_pulley(P, t_max=4.0, n_t=17):
    t = torch.linspace(-t_max, t_max, n_t, device=P.device)
    phi = torch.exp(-0.5 * t ** 2)
    xt = P.unsqueeze(-1) * t
    err = phi * ((torch.cos(xt).mean(0) - phi) ** 2 + torch.sin(xt).mean(0) ** 2)
    return torch.trapezoid(err, t, dim=-1)


def sigreg_reg(emb, step, coeff=1.0, num_slices=1024, z_mode="flat", views=("pred", "tgt"), resample=True, seed=0):
    # Epps-Pulley on random unit directions (repo grid/scale/views), directions redrawn every step.
    # Note: its value at full collapse (all projections 0) is 0.4087 and its gradient vanishes there.
    Zs = [to_Z(emb[v], z_mode) for v in views]
    A = random_directions(Zs[0].shape[1], num_slices, step if resample else 0, seed, Zs[0].device)
    stat = sum(epps_pulley(Z @ A).mean() for Z in Zs) / len(Zs)
    return coeff * stat, {"sigreg_stat": stat.detach()}


def svreg_reg(emb, step, coeff=10.0, num_slices=1024, z_mode="tokens", views=("ctx", "tgt"), floor=1.0, eps=1e-4, seed=1):
    # SVReg (agenticlearning.ai/content-geometry-tradeoff): E_u[max(0, 1 - std(Zu))^2], u uniform on the sphere,
    # on encoder outputs, no stop-gradient. Directions per step, count and eps are this implementation's choices.
    Zs = [to_Z(emb[v], z_mode) for v in views]
    A = random_directions(Zs[0].shape[1], num_slices, step, seed, Zs[0].device)
    terms, mins = [], []
    for Z in Zs:
        std = torch.sqrt((Z @ A).var(dim=0, unbiased=False) + eps)
        terms.append(F.relu(floor - std).pow(2).mean()); mins.append(std.min().detach())
    r = sum(terms) / len(terms)
    return coeff * r, {"svreg_term": r.detach(), "svreg_min_std": torch.stack(mins).min()}


def sliced_floor(Z, A, floor=1.0, eps=1e-4):
    """SVReg core: mean over directions u of max(0, floor - std(Z u))^2, std over the rows of Z. Returns (term, min std)."""
    std = torch.sqrt((Z @ A).var(dim=0, unbiased=False) + eps)
    return F.relu(floor - std).pow(2).mean(), std.min().detach()


def vicreg_var_cov(Z, std_coeff, cov_coeff, eps=1e-4):
    """VICReg variance + covariance terms on the rows of Z (n, D), in the repo's scaling:
    std_coeff * mean_d relu(1 - sqrt(Var_d + eps)) + cov_coeff * sum_{d != d'} C_dd'^2 / D.
    Returns (loss, std term, cov term, min std over dims)."""
    Z = Z - Z.mean(0)
    std = torch.sqrt(Z.var(0, unbiased=True) + eps)
    std_loss = F.relu(1 - std).mean()
    C = (Z.T @ Z) / (Z.shape[0] - 1)
    off = C - torch.diag(torch.diagonal(C))
    cov_loss = off.pow(2).sum() / Z.shape[1]
    return std_coeff * std_loss + cov_coeff * cov_loss, std_loss.detach(), cov_loss.detach(), std.min().detach()


def vicreg_slow_per_channel(emb, step, K=4, lambda_s=1.0, lambda_b=1.0, lambda_r=1.0, std_coeff=40.0, cov_coeff=2.0,
                            eps=1e-4, eps_slow=1e-8):
    """Slow channels with a per-channel slowness ratio, VICReg variance/covariance everywhere.
    Channels [:K] are slow channels b, mean-pooled over space to b_bar (B, K) per view; channels [K:] are the rest r.
      R_slow = (1/K) sum_k E_w[(b_bar_tgt,k - b_bar_ctx,k)^2] / (Var_w(b_bar_ctx,k) + Var_w(b_bar_tgt,k) + eps_slow)
               each channel is normalized by its own variance, so inflating one channel cannot lower the others' ratios
      R_b    = VICReg var + cov on b_bar (rows = the B windows), per view: floor + decorrelation of the slow channels
      R_r    = VICReg var + cov on r tokens (rows = B*h*w locations, not pooled), per view
    loss = lambda_s R_slow + lambda_b R_b + lambda_r R_r   (the prediction MSE is added outside, as for all criteria).
    The covariance of b_bar over B windows has rank <= B-1, so keep K <= micro_batch - 1.
    """
    ctx, tgt = emb["ctx"], emb["tgt"]
    D = ctx.shape[1]
    if not 1 <= K < D:
        raise ValueError(f"K must be in [1, {D - 1}], got {K}")
    if K > ctx.shape[0] - 1 and step == 0:
        print(f"[vicreg_slow_per_channel] warning: K={K} > micro_batch-1={ctx.shape[0] - 1}; "
              f"the b_bar variance floor cannot be met", flush=True)

    b_ctx, b_tgt = to_Z(ctx[:, :K], "pooled"), to_Z(tgt[:, :K], "pooled")             # (B, K) each
    num = (b_tgt - b_ctx).pow(2).mean(0)                                                # (K,)
    var = b_ctx.var(0, unbiased=False) + b_tgt.var(0, unbiased=False)                   # (K,)
    ratio = num / (var + eps_slow)
    r_slow = ratio.mean()

    vb = [vicreg_var_cov(b, std_coeff, cov_coeff, eps) for b in (b_ctx, b_tgt)]
    vr = [vicreg_var_cov(to_Z(z[:, K:], "tokens"), std_coeff, cov_coeff, eps) for z in (ctx, tgt)]
    r_b = (vb[0][0] + vb[1][0]) / 2
    r_r = (vr[0][0] + vr[1][0]) / 2

    loss = lambda_s * r_slow + lambda_b * r_b + lambda_r * r_r
    avg = lambda v, i: (v[0][i] + v[1][i]) / 2
    return loss, {"slow_ratio": r_slow.detach(), "slow_ratio_max": ratio.max().detach(),
                  "slow_num": num.sum().detach(), "slow_var": (var.sum() / 2).detach(),
                  "b_std_loss": avg(vb, 1), "b_cov_loss": avg(vb, 2), "b_min_std": torch.minimum(vb[0][3], vb[1][3]),
                  "r_std_loss": avg(vr, 1), "r_cov_loss": avg(vr, 2), "r_min_std": torch.minimum(vr[0][3], vr[1][3])}


def svreg_slow_whitened(emb, step, K=4, lambda_s=5.0, lambda_b=10.0, lambda_r=1.0, std_coeff=40.0, cov_coeff=2.0,
                        slices_b=256, delta=0.1, floor=1.0, eps=1e-4):
    """Slow channels with a whitened slowness ratio and SVReg on the pooled slow channels; VICReg on the rest tokens.
    Channels [:K] are slow channels b, mean-pooled over space to b_bar (B, K) per view; channels [K:] are the rest r.
      C      = (Cov_w(b_bar_ctx) + Cov_w(b_bar_tgt)) / 2                       (K, K), over the B windows
      C_d    = E_w[(b_bar_tgt - b_bar_ctx)(b_bar_tgt - b_bar_ctx)^T]           (K, K)
      R_slow = tr[(C + delta * min(tr(C)/K, floor^2) * I)^-1 C_d] / (2K)
               every direction is normalized by its own variance, so inflating one direction cannot lower the
               others' ratios; the shrinkage scales with b_bar while it is below the floor, so shrinking b_bar
               toward 0 is not rewarded, and is fixed above it, so inflating is not rewarded. Equals the per-channel ratio of
               vicreg_slow_per_channel when the slow channels are uncorrelated (and delta = 0).
      R_b    = SVReg on b_bar (rows = windows, random directions in R^K), per view: floor on every direction
      R_r    = VICReg var + cov on r tokens (rows = B*h*w locations, not pooled), per view (as vicreg_slow_per_channel)
    loss = lambda_s R_slow + lambda_b R_b + lambda_r R_r   (the prediction MSE is added outside, as for all criteria).
    C has rank <= B-1 before shrinkage, so keep K <= micro_batch - 1.
    """
    ctx, tgt = emb["ctx"], emb["tgt"]
    D = ctx.shape[1]
    if not 1 <= K < D:
        raise ValueError(f"K must be in [1, {D - 1}], got {K}")
    if K > ctx.shape[0] - 1 and step == 0:
        print(f"[svreg_slow_whitened] warning: K={K} > micro_batch-1={ctx.shape[0] - 1}; "
              f"the b_bar variance floor cannot be met", flush=True)

    b_ctx, b_tgt = to_Z(ctx[:, :K], "pooled"), to_Z(tgt[:, :K], "pooled")             # (B, K) each
    cov = lambda b: (lambda c: c.T @ c / b.shape[0])(b - b.mean(0))                    # biased, as in vsp
    C = (cov(b_ctx) + cov(b_tgt)) / 2
    d = b_tgt - b_ctx
    C_d = d.T @ d / d.shape[0]
    I = torch.eye(K, device=C.device, dtype=C.dtype)
    # shrinkage = delta * min(mean eigenvalue, floor^2): scale-invariant while b_bar is below the floor (no reward for
    # shrinking it toward 0), fixed once it is at the floor (no reward for inflating one direction)
    C_reg = C + (delta * torch.clamp(torch.trace(C) / K, max=floor ** 2) + 1e-8) * I
    r_slow = torch.trace(torch.linalg.solve(C_reg, C_d)) / (2 * K)

    with torch.no_grad():                                         # per-direction ratios, for logging only
        L = torch.linalg.cholesky(C_reg)
        Linv = torch.linalg.solve_triangular(L, I, upper=False)
        dir_ratios = torch.linalg.eigvalsh(Linv @ C_d @ Linv.T) / 2
        diag_ratio = (torch.diagonal(C_d) / (2 * torch.diagonal(C) + 1e-8)).mean()
        eig_C = torch.linalg.eigvalsh(C)

    A_b = random_directions(K, slices_b, step, 2, ctx.device)
    tb = [sliced_floor(b, A_b, floor, eps) for b in (b_ctx, b_tgt)]
    r_b = (tb[0][0] + tb[1][0]) / 2

    vr = [vicreg_var_cov(to_Z(z[:, K:], "tokens"), std_coeff, cov_coeff, eps) for z in (ctx, tgt)]
    r_r = (vr[0][0] + vr[1][0]) / 2

    loss = lambda_s * r_slow + lambda_b * r_b + lambda_r * r_r
    avg = lambda v, i: (v[0][i] + v[1][i]) / 2
    return loss, {"slow_ratio": r_slow.detach(), "slow_ratio_max": dir_ratios.max(), "slow_ratio_diag": diag_ratio,
                  "slow_num": torch.trace(C_d).detach(), "slow_var": torch.trace(C).detach(),
                  "slow_cond": eig_C.max() / eig_C.min().clamp_min(1e-12),
                  "svreg_b_term": r_b.detach(), "b_min_std": torch.minimum(tb[0][1], tb[1][1]),
                  "r_std_loss": avg(vr, 1), "r_cov_loss": avg(vr, 2), "r_min_std": torch.minimum(vr[0][3], vr[1][3])}


def my_criterion(emb, step, K=4, lambda_s=1.0, lambda_b=10.0, lambda_r=10.0, slices_b=256, slices_r=1024,
                 floor=1.0, eps=1e-4, eps_slow=1e-8, seed=2):
    """Slow-channel SVReg (after the 'slow channels' of agenticlearning.ai/content-geometry-tradeoff).
    Channels [:K] are slow channels b, mean-pooled over space to b_bar (B, K) for each view; channels [K:] are the rest r.
      R_slow = E_w ||b_bar_tgt - b_bar_ctx||^2 / (2 tr Var_w(b_bar) + eps_slow)    Var_w over the B windows, averaged over views
      R_b    = SVReg on b_bar (rows = windows, random directions in R^K), per view    -> scale + rank floor on b_bar
      R_r    = SVReg on r tokens (rows = B*h*w locations), per view                   -> as the 'svreg' criterion
    loss = lambda_s R_slow + lambda_b R_b + lambda_r R_r   (the prediction MSE is added outside, as for all criteria).
    Var_w(b_bar) has rank <= B-1, so the floor on b_bar is only satisfiable for K <= micro_batch - 1.
    """
    ctx, tgt = emb["ctx"], emb["tgt"]
    D = ctx.shape[1]
    if not 1 <= K < D:
        raise ValueError(f"K must be in [1, {D - 1}], got {K}")
    if K > ctx.shape[0] - 1 and step == 0:
        print(f"[mine] warning: K={K} > micro_batch-1={ctx.shape[0] - 1}; the b_bar variance floor cannot be met", flush=True)

    b_ctx, b_tgt = to_Z(ctx[:, :K], "pooled"), to_Z(tgt[:, :K], "pooled")            # (B, K) each
    num = (b_tgt - b_ctx).pow(2).sum(1).mean()
    var = 0.5 * (b_ctx.var(0, unbiased=False).sum() + b_tgt.var(0, unbiased=False).sum())
    r_slow = num / (2 * var + eps_slow)    # tiny eps: a larger one would let a collapsed b_bar score a low ratio

    A_b = random_directions(K, slices_b, step, seed, ctx.device)
    tb = [sliced_floor(b, A_b, floor, eps) for b in (b_ctx, b_tgt)]
    r_b = (tb[0][0] + tb[1][0]) / 2

    A_r = random_directions(D - K, slices_r, step, seed + 1, ctx.device)
    tr = [sliced_floor(to_Z(z[:, K:], "tokens"), A_r, floor, eps) for z in (ctx, tgt)]
    r_r = (tr[0][0] + tr[1][0]) / 2

    loss = lambda_s * r_slow + lambda_b * r_b + lambda_r * r_r
    return loss, {"slow_ratio": r_slow.detach(), "slow_num": num.detach(), "slow_var": var.detach(),
                  "svreg_b_term": r_b.detach(), "svreg_b_min_std": torch.minimum(tb[0][1], tb[1][1]),
                  "svreg_r_term": r_r.detach(), "svreg_r_min_std": torch.minimum(tr[0][1], tr[1][1])}


def criteria(pm, a):
    return {
        "none": (no_reg, {}),
        "vicreg": (make_vicreg(pm), dict(std_coeff=a.std_coeff, cov_coeff=a.cov_coeff, n_chunks=5, min_rows_per_chunk=16)),
        "sigreg": (sigreg_reg, dict(coeff=a.bcs_coeff, num_slices=a.num_slices, z_mode="flat", resample=True)),
        "sigreg_repo_fixed": (sigreg_reg, dict(coeff=a.bcs_coeff, num_slices=a.num_slices, z_mode="flat", resample=False)),
        "svreg": (svreg_reg, dict(coeff=10.0, num_slices=a.num_slices, z_mode="tokens", views=("ctx", "tgt"))),
        "vicreg_slow_per_channel": (vicreg_slow_per_channel, dict(K=4, lambda_s=1.0, lambda_b=1.0, lambda_r=1.0,
                                                                 std_coeff=a.std_coeff, cov_coeff=a.cov_coeff)),
        "svreg_slow_whitened": (svreg_slow_whitened, dict(K=4, lambda_s=5.0, lambda_b=10.0, lambda_r=1.0,
                                                         std_coeff=a.std_coeff, cov_coeff=a.cov_coeff, slices_b=256,
                                                         delta=0.1)),
        "mine": (my_criterion, dict(K=4, lambda_s=1.0, lambda_b=10.0, lambda_r=10.0, slices_b=256,
                                    slices_r=a.num_slices)),
    }


# ============================================================ diagnostics & probes
def rankme(Z, eps=1e-7):
    s = torch.linalg.svdvals(Z.double() - Z.double().mean(0))
    p = s / s.sum() + eps
    return float(torch.exp(-(p * p.log()).sum()))


@torch.no_grad()
def embed(enc, pred, split, W, F_, device, amp_dtype, bs=64, with_pred=False, keep_flat=False, tok_per_win=4):
    enc.eval(); pred.eval()
    pooled, flat, tok, sse, n = [], [], [], 0.0, 0
    g = torch.Generator().manual_seed(0)
    for i in range(0, len(W), bs):
        ctx, tgt = split.batch(W[i:i + bs], F_, device)
        with torch.autocast(device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
            zc = enc(ctx)
            if with_pred:
                zt, zp = enc(tgt), pred(zc)
        zc = zc.float()
        pooled.append(zc.mean(dim=(2, 3)).cpu())
        if keep_flat:
            flat.append(to_Z(zc, "flat").cpu())
        t = to_Z(zc, "tokens").view(zc.shape[0], -1, zc.shape[1]).cpu()
        idx = torch.randint(t.shape[1], (t.shape[0], min(tok_per_win, t.shape[1])), generator=g)
        tok.append(torch.gather(t, 1, idx[..., None].expand(-1, -1, t.shape[2])).flatten(0, 1))
        if with_pred:
            sse += F.mse_loss(zp.float(), zt.float(), reduction="sum").item(); n += zp.numel()
    enc.train(); pred.train()
    return torch.cat(pooled), (torch.cat(flat) if keep_flat else None), torch.cat(tok), (sse / n if with_pred else None)


def diagnostics(enc, pred, S, a, device, amp_dtype):
    W = S["W_diag"]
    pooled, _, tok, mse = embed(enc, pred, S["valid"], W, a.num_frames, device, amp_dtype, with_pred=True)
    out = {"valid_pred_mse": mse, "rankme_pooled": rankme(pooled), "rankme_tokens": rankme(tok),
           "std_tokens": float(tok.std(0).mean()), "std_pooled": float(pooled.std(0).mean()),
           "norm_tokens": float(tok.norm(dim=1).mean()),
           # exact-form between-window share: tr Cov(window means) / tr Cov(tokens) (tokens: 4 sampled per window)
           "share_between_trace": float(pooled.var(0).sum() / tok.var(0).sum())}
    K = getattr(a, "slow_K", 0)
    if K:                                    # 'mine': slow channels [:K] vs the rest, reported separately
        out["share_between_slow"] = float(pooled[:, :K].var(0).sum() / tok[:, :K].var(0).sum())
        out["share_between_rest"] = float(pooled[:, K:].var(0).sum() / tok[:, K:].var(0).sum())
        out["std_pooled_slow"] = float(pooled[:, :K].std(0).mean())
        out["rankme_pooled_slow"] = rankme(pooled[:, :K])
    return out


def _mse(p, y):
    return ((p - y) ** 2).mean(0).tolist()


def fit_linear(X, y, evals, wd, device, epochs, lr=1e-3, bs=256, seed=0):
    torch.manual_seed(seed)
    head = nn.Linear(X.shape[1], 2).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    n = len(X)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * math.ceil(n / bs))
    X, y = X.to(device), y.to(device)
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            j = perm[i:i + bs]
            loss = F.mse_loss(head(X[j]), y[j])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        return [head(E.to(device)).cpu() for E in evals]


def ridge(X, y, evals, lam):
    A = torch.cat([X.double(), torch.ones(len(X), 1, dtype=torch.float64)], 1)
    R = lam * len(X) * torch.eye(A.shape[1], dtype=torch.float64); R[-1, -1] = 0
    Wt = torch.linalg.solve(A.T @ A + R, A.T @ y.double())
    return [(torch.cat([E.double(), torch.ones(len(E), 1, dtype=torch.float64)], 1) @ Wt).float() for E in evals]


def knn(Xf, yf, Xq, k, metric, device, chunk=1024):
    Xf, yf = Xf.to(device), yf.to(device)
    if metric == "cosine":
        Xf = F.normalize(Xf, dim=1)
    out = []
    for i in range(0, len(Xq), chunk):
        q = Xq[i:i + chunk].to(device)
        idx = (F.normalize(q, dim=1) @ Xf.T).topk(k, dim=1).indices if metric == "cosine" else \
            torch.cdist(q, Xf).topk(k, dim=1, largest=False).indices
        out.append(yf[idx].mean(1).cpu())
    return torch.cat(out)


def probe_features(Ffit, Fsel, Fval, yfit, ysel, yval, a, device, with_ridge):
    mu, sd = Ffit.mean(0), Ffit.std(0).clamp_min(1e-6)                  # standardize with fit-set statistics
    Ffit, Fsel, Fval = [(X - mu) / sd for X in (Ffit, Fsel, Fval)]
    res, best = {}, None
    for wd in a.wd_grid:
        ps, pv = fit_linear(Ffit, yfit, [Fsel, Fval], wd, device, a.linear_epochs)
        m = float(np.mean(_mse(ps, ysel)))
        if best is None or m < best[0]:
            best = (m, wd, _mse(pv, yval))
    res["linear"] = {"alpha": best[2][0], "zeta": best[2][1], "mean": float(np.mean(best[2])), "wd": best[1]}
    if with_ridge:
        lam = min((float(np.mean(_mse(ridge(Ffit, yfit, [Fsel], l)[0], ysel))), l) for l in [1e-6, 1e-4, 1e-2, 1e-1])[1]
        rv = _mse(ridge(Ffit, yfit, [Fval], lam)[0], yval)
        res["ridge"] = {"alpha": rv[0], "zeta": rv[1], "mean": float(np.mean(rv)), "lam": lam}
        res["ridge_check"] = res["ridge"]["mean"]                         # kept for older notebooks
        if res["linear"]["mean"] > 1.1 * res["ridge_check"] + 1e-3:
            log(f"  warning: SGD linear probe {res['linear']['mean']:.4f} > 1.1 x ridge {res['ridge_check']:.4f}; "
                f"raise --linear-epochs")
    best = None
    for metric in ["euclidean", "cosine"]:
        for k in [k for k in a.k_grid if k <= len(Ffit)]:
            m = float(np.mean(_mse(knn(Ffit, yfit, Fsel, k, metric, device), ysel)))
            if best is None or m < best[0]:
                best = (m, k, metric)
    mv = _mse(knn(Ffit, yfit, Fval, best[1], best[2], device), yval)
    res["knn"] = {"alpha": mv[0], "zeta": mv[1], "mean": float(np.mean(mv)), "k": best[1], "metric": best[2]}
    return res


def probe(enc, pred, S, a, device, amp_dtype):
    flat = "flat" in a.probe_features
    tr, va = S["train"], S["valid"]
    pf, ff, _, _ = embed(enc, pred, tr, S["W_fit"], a.num_frames, device, amp_dtype, keep_flat=flat)
    ps, fs, _, _ = embed(enc, pred, tr, S["W_sel"], a.num_frames, device, amp_dtype, keep_flat=flat)
    pv, fv, _, _ = embed(enc, pred, va, S["W_val"], a.num_frames, device, amp_dtype, keep_flat=flat)
    y = (tr.y[S["W_fit"][:, 0]], tr.y[S["W_sel"][:, 0]], va.y[S["W_val"][:, 0]])
    out = {"pooled": probe_features(pf, ps, pv, *y, a, device, with_ridge=True)}
    if flat:
        out["flat"] = probe_features(ff, fs, fv, *y, a, device, with_ridge=False)
    return out



def setup_device(a):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_allocated = os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1") or os.environ.get("SLURM_JOB_GPUS")
    if gpu_allocated and device.type != "cuda":
        raise SystemExit(f"a GPU is allocated but PyTorch {torch.__version__} (CUDA {torch.version.cuda}) cannot use it; "
                         f"the node's driver is probably too old for this build. Check `nvidia-smi`, then install a "
                         f"matching build, e.g. ./run.sh pip install --force-reinstall torch "
                         f"--index-url https://download.pytorch.org/whl/cu126")
    torch.set_num_threads(a.threads)
    torch.backends.cudnn.benchmark = a.cudnn_benchmark
    if a.precision == "auto":                       # bf16 on Ampere or newer (A100/L4/H100), fp16 on V100/T4, fp32 on CPU
        a.precision = "fp32" if device.type != "cuda" else ("bf16" if torch.cuda.get_device_capability()[0] >= 8 else "fp16")
    amp_dtype = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}[a.precision]
    if device.type == "cuda":
        log(f"GPU {torch.cuda.get_device_name()} ({torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GiB), "
            f"precision {a.precision}, torch {torch.__version__}")
        if a.precision == "bf16" and torch.cuda.get_device_capability()[0] < 8:
            log("warning: this GPU has no native bf16; use --precision fp16")
    else:
        log("warning: no GPU found; running on CPU")
    return device, amp_dtype


def setup_data(a, device):
    """Load the cached splits and build the window index sets (same seed -> same held-out probe trajectories)."""
    cache_dir = Path(a.cache) / f"res{a.res}"
    nbytes = sum(np.load(cache_dir / f"{s}.npy", mmap_mode="r").nbytes for s in ["train", "valid"])
    if a.data_device == "auto":
        on_gpu = device.type == "cuda" and nbytes < 0.6 * torch.cuda.get_device_properties(0).total_memory
        data_dev = device if on_gpu else torch.device("cpu")
    else:
        data_dev = torch.device(a.data_device)
    S = {"train": Split(cache_dir, "train", data_dev), "valid": Split(cache_dir, "valid", data_dev)}
    tr = S["train"]
    C_in = tr.X.shape[2]
    g = torch.Generator().manual_seed(a.seed)
    perm = torch.randperm(tr.X.shape[0], generator=g).tolist()
    n_hold = max(1, round(a.probe_holdout_frac * len(perm)))
    S["W_train"] = tr.windows(range(tr.X.shape[0]), a.window_stride, a.num_frames)
    S["W_fit"] = tr.windows(perm[n_hold:], a.probe_window_stride, a.num_frames)
    S["W_sel"] = tr.windows(perm[:n_hold], a.probe_window_stride, a.num_frames)
    S["W_val"] = S["valid"].windows(range(S["valid"].X.shape[0]), 1, a.num_frames)
    S["W_diag"] = S["W_val"][torch.randperm(len(S["W_val"]), generator=torch.Generator().manual_seed(0))[:a.diag_windows]]
    log(f"windows: SSL train {len(S['W_train'])} | probe fit {len(S['W_fit'])} / select {len(S['W_sel'])} "
        f"(held-out train trajectories) | valid {len(S['W_val'])}; data on {data_dev}")

    return S, data_dev, C_in


def model_builder(a, mu, C_in, device):
    """Encoder (repo ConvEncoder with configurable strides) + repo ConvPredictor; checks repo equivalence."""
    out_hw = a.out_hw or max(1, a.res // 16)
    n_down = int(round(math.log2(a.res / out_hw)))
    if not (2 ** n_down * out_hw == a.res and n_down <= len(a.dims) - 1):
        raise SystemExit(f"--res {a.res} is not supported with out_hw={out_hw}: use 224 (repo), 256, 128, 64, 32, 16 or 8")
    strides = [2] * n_down + [1] * (len(a.dims) - 1 - n_down)
    Enc = build_encoder_class(mu)

    def build(seed):
        torch.manual_seed(seed)
        return Enc(C_in, a.dims, a.num_res_blocks, strides).to(device), mu.ConvPredictor(dims=[a.dims[-1]] * 2).to(device)

    enc, pred = build(a.seed)
    if all(s == 2 for s in strides) and out_hw >= 2:                   # identical to the repo encoder?
        ref = mu.ConvEncoder(in_chans=C_in, num_res_blocks=a.num_res_blocks, dims=a.dims, num_frames=a.num_frames).to(device)
        enc.load_state_dict(ref.state_dict(), strict=True)
        with torch.no_grad():
            x = torch.randn(2, C_in, a.num_frames, a.res, a.res, device=device)
            diff = (enc(x) - ref(x)).abs().max().item()
        assert diff < 1e-4, diff
        log(f"encoder matches the repo ConvEncoder (max |diff| {diff:.1e}); embedding {a.dims[-1]}x{out_hw}x{out_hw}")
        del ref
    log(f"params: encoder {sum(p.numel() for p in enc.parameters()) / 1e6:.2f}M, "
        f"predictor {sum(p.numel() for p in pred.parameters()) / 1e6:.2f}M; strides {strides}")
    return build, strides, out_hw


# ============================================================ train
def cmd_train(a):
    mu, pm = import_repo(a.repo_dir)
    device, amp_dtype = setup_device(a)
    hp_override = json.loads(a.hp) if a.hp else {}
    reg_fn, hp = criteria(pm, a)[a.criterion]
    hp = {**hp, **hp_override}
    try:                                     # fail before loading data if --hp has a key the criterion doesn't take
        inspect.signature(reg_fn).bind(None, 0, **hp)
    except TypeError as e:
        raise SystemExit(f"--hp for criterion '{a.criterion}': {e}")

    S, data_dev, C_in = setup_data(a, device)
    build, strides, out_hw = model_builder(a, mu, C_in, device)
    enc, pred = build(a.seed)
    tr = S["train"]

    cfg = {k: v for k, v in vars(a).items() if k not in ("cmd", "func", "threads", "repo_dir", "cache", "runs",
                                                          "data_device", "diag_windows", "ckpt_every_min", "keep_every",
                                                          "test_eval", "test_window_stride", "test_also_valid", "test_flat")}
    cfg["criterion_hp"] = {k: list(v) if isinstance(v, tuple) else v for k, v in hp.items()}
    cfg = json.loads(json.dumps(cfg))
    a.slow_K = int(hp["K"]) if "K" in hp else 0                # slow-channel criteria; diagnostics only, not in cfg
    run_dir = Path(a.runs) / f"{a.criterion}{a.tag}_res{a.res}_s{a.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt = run_dir / "last.pt"

    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=a.lr, weight_decay=a.weight_decay,
                            betas=(0.9, a.adam_beta2))
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
    accum = max(1, a.global_batch // a.micro_batch)
    n_micro = len(S["W_train"]) // a.micro_batch                       # drop_last: constant batch for the statistics
    if a.max_steps_per_epoch:
        n_micro = min(n_micro, a.max_steps_per_epoch)
    opt_per_epoch = math.ceil(n_micro / accum)
    total_opt, warmup = a.epochs * opt_per_epoch, a.warmup_epochs * opt_per_epoch
    start, micro_step, opt_step, history, mid = 0, 0, 0, [], None
    gen = torch.Generator().manual_seed(a.seed)
    if ckpt.exists():
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        if ck["config"] != cfg:
            diff = {k: (ck["config"].get(k), cfg.get(k)) for k in set(ck["config"]) | set(cfg) if ck["config"].get(k) != cfg.get(k)}
            raise SystemExit(f"{ckpt} was trained with a different config {diff}; use --tag for a new run")
        enc.load_state_dict(ck["enc"]); pred.load_state_dict(ck["pred"]); opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start, micro_step, opt_step, history = ck["epoch"], ck["micro_step"], ck["opt_step"], ck["history"]
        mid = ck.get("mid")
        gen.set_state(ck["gen"]); torch.set_rng_state(ck["torch_rng"])
        if device.type == "cuda" and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"])
        log(f"resumed {run_dir.name} after epoch {start}" + (f", micro-step {mid['j']} of epoch {start + 1}" if mid else ""))
    if start >= a.epochs:
        log(f"{run_dir.name} already finished")
        maybe_test_eval(run_dir, enc, pred, build, S, a, cfg, start, data_dev, device, amp_dtype)
        return

    def save(epoch, mid=None, ms=None):
        # mid: state inside an unfinished epoch, saved at an optimizer-step boundary (W order, next micro-step, sums)
        obj = {"enc": enc.state_dict(), "pred": pred.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
               "epoch": epoch, "micro_step": micro_step if ms is None else ms, "opt_step": opt_step,
               "history": history, "config": cfg, "mid": mid,
               "gen": gen.get_state(), "torch_rng": torch.get_rng_state(),
               "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None}
        torch.save(obj, str(ckpt) + ".tmp"); os.replace(str(ckpt) + ".tmp", ckpt)
        if mid is None and a.keep_every and epoch % a.keep_every == 0:
            torch.save({"enc": obj["enc"], "pred": obj["pred"], "epoch": epoch, "config": cfg}, run_dir / f"weights_ep{epoch:03d}.pt")
        (run_dir / "history.json").write_text(json.dumps({"config": cfg, "history": history}, indent=1))

    def report(rec):
        s = (f"[{a.criterion}] epoch {rec['epoch']}/{a.epochs}"
             + (f" train sim {rec['train']['sim']:.4g} reg {rec['train']['reg']:.4g}" if "train" in rec else "")
             + f" | valid pred {rec['valid_pred_mse']:.3g} | std tok {rec['std_tokens']:.3g}"
             f" ({rec['std_tokens'] / history[0]['std_tokens']:.2g}x init) rankme tok {rec['rankme_tokens']:.1f}"
             f" pool {rec['rankme_pooled']:.1f}")
        for feat, p in rec.get("probe", {}).items():
            s += f" | {feat}: linear {p['linear']['mean']:.3f} kNN {p['knn']['mean']:.3f}"
        if "epoch_time_s" in rec:
            s += f" ({rec['epoch_time_s'] / 60:.1f} min)"
        log(s)

    if start == 0 and not history:
        history.append({"epoch": 0, **diagnostics(enc, pred, S, a, device, amp_dtype),
                        "probe": probe(enc, pred, S, a, device, amp_dtype)})
        report(history[-1]); save(0)
    log(f"[{a.criterion}] {n_micro} micro-steps x {a.micro_batch} per epoch, {opt_per_epoch} optimizer steps of "
        f"{accum * a.micro_batch}; {a.epochs} epochs; hp {hp}")

    stop = {"sig": None}
    def on_signal(signum, frame):                  # Slurm preemption / time limit: checkpoint and exit cleanly
        stop["sig"] = signum
    signal.signal(signal.SIGTERM, on_signal); signal.signal(signal.SIGUSR1, on_signal)
    mb = a.micro_batch

    for epoch in range(start, a.epochs):
        t0 = time.time()
        if mid is not None:                        # continue an interrupted epoch
            W, j0, sums = mid["W"], mid["j"], {k: torch.tensor(v, device=device) for k, v in mid["sums"].items()}
            mid = None
        else:
            W, j0, sums = S["W_train"][torch.randperm(len(S["W_train"]), generator=gen)], 0, {}
        Wt = W[j0 * mb:n_micro * mb]
        opt.zero_grad(set_to_none=True)
        batches = Prefetcher(tr, Wt, mb, a.num_frames, device) if data_dev.type == "cpu" else \
            (tr.batch(Wt[k * mb:(k + 1) * mb], a.num_frames, device) for k in range(n_micro - j0))
        last_save, boundary = time.time(), (j0, micro_step, dict(sums))
        for k, (ctx, tgt) in enumerate(batches):
            j = j0 + k
            if stop["sig"] is not None:            # drop the partial accumulation; resume from the last optimizer step
                bj, bms, bsums = boundary
                save(epoch, mid={"W": W, "j": bj, "sums": {kk: float(v) for kk, v in bsums.items()}}, ms=bms)
                log(f"signal {stop['sig']}: saved epoch {epoch + 1} at micro-step {bj}/{n_micro}; exiting for requeue")
                sys.exit(0)
            if a.noise_std > 0:
                ctx = ctx + a.noise_std * torch.randn_like(ctx); tgt = tgt + a.noise_std * torch.randn_like(tgt)
            with torch.autocast(device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
                zc, zt = enc(ctx), enc(tgt)
                zp = pred(zc)
            emb = {"ctx": zc.float(), "tgt": zt.float(), "pred": zp.float()}
            sim = F.mse_loss(emb["pred"], emb["tgt"])
            reg, logs = reg_fn(emb, micro_step, **hp)
            loss = a.sim_coeff * sim + reg
            scaler.scale(loss / accum).backward()
            micro_step += 1
            if (j + 1) % accum == 0 or j == n_micro - 1:
                lr = a.lr * (opt_step + 1) / warmup if opt_step < warmup else \
                    a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * min(1.0, (opt_step - warmup) / max(1, total_opt - warmup))))
                for pg in opt.param_groups:
                    pg["lr"] = lr
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); opt_step += 1
            for kk, v in {"loss": loss.detach(), "sim": sim.detach(), "reg": reg.detach(), **logs}.items():
                sums[kk] = sums.get(kk, 0.0) + v
            if (j + 1) % accum == 0 or j == n_micro - 1:
                boundary = (j + 1, micro_step, dict(sums))
                if a.ckpt_every_min and time.time() - last_save > 60 * a.ckpt_every_min and j < n_micro - 1:
                    save(epoch, mid={"W": W, "j": j + 1, "sums": {kk: float(v) for kk, v in sums.items()}})
                    last_save = time.time()
            if epoch == start and k == 49:
                if device.type == "cuda": torch.cuda.synchronize()
                dt = (time.time() - t0) / 50
                log(f"[{a.criterion}] {dt * 1e3:.0f} ms/micro-step -> ~{dt * n_micro / 60:.0f} min/epoch, "
                    f"~{dt * n_micro * (a.epochs - start) / 3600:.1f} h for the remaining {a.epochs - start} epochs "
                    f"(+ probes)")
        sums = {k: float(v) / n_micro for k, v in sums.items()}
        if not math.isfinite(sums["loss"]):
            raise FloatingPointError(f"non-finite loss in epoch {epoch + 1}; try --precision fp32")
        rec = {"epoch": epoch + 1, "train": sums, "lr": opt.param_groups[0]["lr"], "epoch_time_s": time.time() - t0,
               "loss_scale": scaler.get_scale() if scaler.is_enabled() else None,
               **diagnostics(enc, pred, S, a, device, amp_dtype)}
        if (epoch + 1) % a.probe_every == 0 or epoch + 1 == a.epochs:
            rec["probe"] = probe(enc, pred, S, a, device, amp_dtype)
        history.append(rec); report(rec); save(epoch + 1)
    log(f"[{a.criterion}] finished; results in {run_dir}")
    maybe_test_eval(run_dir, enc, pred, build, S, a, cfg, a.epochs, data_dev, device, amp_dtype)


# ============================================================ test-set evaluation (end of training)
TEST_ARCH_KEYS = ["seed", "dims", "num_res_blocks", "res", "out_hw", "num_frames"]
TEST_DATA_KEYS = ["res", "seed", "probe_holdout_frac", "probe_window_stride", "num_frames", "window_stride"]


def attach_test_split(S, a, data_dev, stride=1):
    """Load the cached test split next to train/valid. Returns False (and changes nothing) if it is not cached."""
    cache_dir = Path(a.cache) / f"res{a.res}"
    if not (cache_dir / "test.npy").exists():
        return False
    if "test" not in S:
        dev = data_dev
        if data_dev.type == "cuda":                                  # keep it off the GPU if it would not fit comfortably
            need = np.load(cache_dir / "test.npy", mmap_mode="r").nbytes
            if need > 0.5 * torch.cuda.mem_get_info()[0]:
                dev = torch.device("cpu")
        S["test"] = Split(cache_dir, "test", dev)
    S["W_test"] = S["test"].windows(range(S["test"].X.shape[0]), stride, a.num_frames)
    S["W_valid"] = S["W_val"]
    return True


def probe_splits(enc, pred, S, a, device, amp_dtype, splits, flat=False):
    """Course probes fit on train (W_fit), hyperparameters chosen on held-out train (W_sel), scored on each split."""
    emb = lambda split, W: embed(enc, pred, split, W, a.num_frames, device, amp_dtype, keep_flat=flat)[:2]
    pf, ff = emb(S["train"], S["W_fit"])
    ps, fs = emb(S["train"], S["W_sel"])
    yfit, ysel = S["train"].y[S["W_fit"][:, 0]], S["train"].y[S["W_sel"][:, 0]]
    out = {}
    for name in splits:
        pe, fe = emb(S[name], S[f"W_{name}"])
        ye = S[name].y[S[f"W_{name}"][:, 0]]
        out[name] = {"pooled": probe_features(pf, ps, pe, yfit, ysel, ye, a, device, with_ridge=True)}
        if flat:
            out[name]["flat"] = probe_features(ff, fs, fe, yfit, ysel, ye, a, device, with_ridge=False)
    return out


def test_settings(a):
    return {"linear_epochs": a.linear_epochs, "test_window_stride": a.test_window_stride,
            "also_valid": a.test_also_valid, "flat": a.test_flat}


def test_eval_done(run_dir, settings):
    f = Path(run_dir) / "test_eval.json"
    return f.exists() and json.loads(f.read_text()).get("settings") == settings


def test_eval(run_dir, enc, pred, build, S, a, cfg, final_epoch, finished, device, amp_dtype):
    """Probe the untrained encoder (rebuilt from the run's seed) and the given trained encoder on the test split.
    Writes <run_dir>/test_eval.json. The untrained result is shared through <runs>/_test_eval_init.json, since it is
    identical for runs with the same architecture, seed, data split and probe settings."""
    run_dir = Path(run_dir)
    settings = test_settings(a)
    splits = ["test"] + (["valid"] if a.test_also_valid else [])
    arch = json.dumps({k: cfg.get(k) for k in TEST_ARCH_KEYS}, sort_keys=True)
    data = json.dumps({k: cfg.get(k) for k in TEST_DATA_KEYS}, sort_keys=True)
    key = json.dumps({"arch": arch, "data": data, "settings": settings, "wd": cfg["wd_grid"], "k": cfg["k_grid"]},
                     sort_keys=True)
    cache_file = run_dir.parent / "_test_eval_init.json"
    read_cache = lambda: json.loads(cache_file.read_text()) if cache_file.exists() else {}
    cache = read_cache()
    if key in cache:
        log(f"{run_dir.name}: untrained-encoder test results reused from {cache_file.name}")
        init_res = cache[key]
    else:
        log(f"{run_dir.name}: probing the untrained encoder (seed {cfg['seed']}) on {', '.join(splits)}")
        e0, p0 = build(cfg["seed"])                                  # same seed as training -> same initial weights
        init_res = probe_splits(e0, p0, S, a, device, amp_dtype, splits, a.test_flat)
        del e0, p0
        cache = read_cache(); cache[key] = init_res                  # re-read: another run may have written meanwhile
        tmp = cache_file.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(cache, indent=1)); os.replace(tmp, cache_file)
    log(f"{run_dir.name}: probing the trained encoder (epoch {final_epoch}) on {', '.join(splits)}")
    final_res = probe_splits(enc, pred, S, a, device, amp_dtype, splits, a.test_flat)
    rec = {"run": run_dir.name, "criterion": cfg["criterion"], "criterion_hp": cfg.get("criterion_hp"),
           "final_epoch": final_epoch, "finished": finished, "settings": settings,
           "n_test_windows": len(S["W_test"]), "init": init_res, "final": final_res}
    (run_dir / "test_eval.json").write_text(json.dumps(rec, indent=1))
    for probe_name in ["ridge", "linear", "knn"]:
        i, f = init_res["test"]["pooled"][probe_name], final_res["test"]["pooled"][probe_name]
        log(f"{run_dir.name} TEST pooled {probe_name:6s} alpha {i['alpha']:.3f} -> {f['alpha']:.3f} | "
            f"zeta {i['zeta']:.3f} -> {f['zeta']:.3f} | mean {i['mean']:.3f} -> {f['mean']:.3f}  (untrained -> trained)")
    log(f"wrote {run_dir / 'test_eval.json'}")
    return rec


def maybe_test_eval(run_dir, enc, pred, build, S, a, cfg, final_epoch, data_dev, device, amp_dtype):
    """End-of-training hook: skip if disabled, already done with the same settings, or the test split is not cached."""
    if not a.test_eval:
        return
    if test_eval_done(run_dir, test_settings(a)):
        log(f"{Path(run_dir).name}: test_eval.json already exists with the same settings")
        return
    if not attach_test_split(S, a, data_dev, a.test_window_stride):
        log(f"warning: no test split in {Path(a.cache) / f'res{a.res}'}; skipping the test evaluation. Build it with "
            f"`SPLITS=test sbatch slurm/build_cache.sbatch`, then resubmit this run (it will only do the test evaluation)")
        return
    for sig in (signal.SIGTERM, signal.SIGUSR1):                    # nothing to checkpoint now: exit promptly if signalled
        signal.signal(sig, signal.SIG_DFL)
    test_eval(run_dir, enc, pred, build, S, a, cfg, final_epoch, True, device, amp_dtype)


# ============================================================ evaluate (any checkpoints, e.g. from the course repo)
def cmd_evaluate(a):
    mu, pm = import_repo(a.repo_dir)
    device, amp_dtype = setup_device(a)
    S, data_dev, C_in = setup_data(a, device)
    build, strides, out_hw = model_builder(a, mu, C_in, device)
    num = lambda p: int(re.findall(r"\d+", p.stem)[-1])
    ckpts = sorted(Path(a.ckpt_dir).glob(f"{a.encoder_prefix}*.pth"), key=num)
    if not ckpts:
        raise SystemExit(f"no {a.encoder_prefix}*.pth in {a.ckpt_dir}")
    strip = lambda sd: {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in sd.items()}
    out = Path(a.out)
    hist = []
    jobs = ([("init", None)] if a.include_init else []) + [(num(p) + a.epoch_offset, p) for p in ckpts]
    for epoch, path in jobs:
        enc, pred = build(a.seed)
        has_pred = True
        if path is not None:
            enc.load_state_dict(strip(torch.load(path, map_location="cpu")))
            ppath = path.with_name(path.name.replace(a.encoder_prefix, a.predictor_prefix))
            has_pred = ppath.exists()
            if has_pred:
                pred.load_state_dict(strip(torch.load(ppath, map_location="cpu")))
        rec = {"epoch": 0 if epoch == "init" else epoch, "checkpoint": str(path) if path else "random init (seed)",
               **diagnostics(enc, pred, S, a, device, amp_dtype),
               "probe": probe(enc, pred, S, a, device, amp_dtype)}
        if not has_pred:
            rec["valid_pred_mse"] = None
        hist.append(rec)
        p = rec["probe"]["pooled"]
        log(f"{a.label} epoch {rec['epoch']}: std tok {rec['std_tokens']:.3g} pooled {rec['std_pooled']:.3g} | "
            f"rankme tok {rec['rankme_tokens']:.1f} | valid pred {rec['valid_pred_mse']} | "
            f"pooled linear {p['linear']['mean']:.3f} kNN {p['knn']['mean']:.3f}")
        cfg = {k: v for k, v in vars(a).items() if k not in ("cmd", "func")}
        cfg.update(criterion=a.label, source=str(a.ckpt_dir))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"config": cfg, "history": hist}, indent=1))   # same format as history.json
    log(f"wrote {out}")


# ============================================================ summarize
def cmd_summarize(a):
    import pandas as pd
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    H = {}
    for p in sorted(Path(a.runs).glob(f"*_res{a.res}_s*/history.json")):
        H[p.parent.name] = json.loads(p.read_text())["history"]
    assert H, f"no runs at res {a.res} in {a.runs}"
    rows = []
    for name, hist in H.items():
        lp, init, last = [h for h in hist if "probe" in h][-1], hist[0], hist[-1]
        r = {"run": name, "epochs": last["epoch"], "std_tokens / init": last["std_tokens"] / init["std_tokens"],
             "rankme_tokens": last["rankme_tokens"], "valid_pred_mse": last["valid_pred_mse"]}
        for feat in lp["probe"]:
            for pr in ["linear", "knn"]:
                r[f"{feat} {pr} α"] = lp["probe"][feat][pr]["alpha"]
                r[f"{feat} {pr} ζ"] = lp["probe"][feat][pr]["zeta"]
                r[f"{feat} {pr} mean"] = lp["probe"][feat][pr]["mean"]
                r[f"init {feat} {pr}"] = init["probe"][feat][pr]["mean"]
        rows.append(r)
    df = pd.DataFrame(rows).set_index("run")
    out = Path(a.runs) / f"summary_res{a.res}.csv"
    df.to_csv(out)
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(df.round(4).T)
    fig, ax = plt.subplots(1, 5, figsize=(24, 4))
    for name, hist in H.items():
        ep, pe = [h["epoch"] for h in hist], [h for h in hist if "probe" in h]
        ax[0].plot([h["epoch"] for h in pe], [h["probe"]["pooled"]["linear"]["mean"] for h in pe], "o-", label=name)
        ax[1].plot([h["epoch"] for h in pe], [h["probe"]["pooled"]["knn"]["mean"] for h in pe], "o-", label=name)
        ax[2].plot(ep, [h["rankme_tokens"] for h in hist], label=name)
        ax[3].plot(ep, [h["std_tokens"] / hist[0]["std_tokens"] for h in hist], label=name)
        ax[4].plot(ep, [max(h["valid_pred_mse"], 1e-12) for h in hist], label=name)
    titles = ["linear probe, pooled (valid MSE)", "kNN, pooled (valid MSE)", "RankMe, per location",
              "embedding std / init (collapse if -> 0)", "valid prediction MSE (not comparable)"]
    for x, t in zip(ax, titles):
        x.set_title(t, fontsize=10); x.set_xlabel("epoch")
    ax[0].axhline(1, ls=":", c="gray"); ax[1].axhline(1, ls=":", c="gray")
    ax[3].set_yscale("log"); ax[4].set_yscale("log"); ax[0].legend(fontsize=8)
    plt.tight_layout(); png = Path(a.runs) / f"curves_res{a.res}.png"; plt.savefig(png, dpi=120)
    log(f"wrote {out} and {png}")


# ============================================================ CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download"); d.add_argument("--out", required=True)
    d.add_argument("--splits", nargs="+", default=["train", "valid"]); d.add_argument("--workers", type=int, default=8)
    d.set_defaults(func=cmd_download)

    b = sub.add_parser("build-cache")
    b.add_argument("--raw", required=True, help="folder containing data/train and data/valid HDF5 files")
    b.add_argument("--out", required=True, help="cache root; writes <out>/res<RES>/{train,valid}.npy + .json")
    b.add_argument("--res", type=int, default=FALL26["res"])
    b.add_argument("--resize", choices=["auto", "bilinear", "area"], default="auto",
                   help="auto: bilinear for 224 or non-integer factors (repo), area averaging otherwise")
    b.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    b.add_argument("--splits", nargs="+", default=["train", "valid"])
    b.add_argument("--repo-dir", default=None, help="if given, check the cache against the repo's own loader")
    b.add_argument("--num-frames", type=int, default=FALL26["num_frames"])
    b.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    b.add_argument("--max-files", type=int, default=0, help="only the first N files per split (smoke tests)")
    b.add_argument("--overwrite", action="store_true"); b.set_defaults(func=cmd_build_cache)

    t = sub.add_parser("train")
    t.add_argument("--criterion", required=True, choices=["none", "vicreg", "sigreg", "sigreg_repo_fixed", "svreg", "mine", "vicreg_slow_per_channel", "svreg_slow_whitened"])
    t.add_argument("--hp", default="", help="JSON overrides for the criterion's hyperparameters")
    t.add_argument("--cache", required=True); t.add_argument("--runs", required=True); t.add_argument("--repo-dir", required=True)
    t.add_argument("--tag", default="", help="suffix for the run folder (e.g. _coeff50)")
    t.add_argument("--res", type=int, default=FALL26["res"]); t.add_argument("--out-hw", type=int, default=None)
    t.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    t.add_argument("--data-device", default="auto", help="auto | cpu | cuda (where the cached arrays live)")
    t.add_argument("--seed", type=int, default=0)
    for k in ["num_frames", "window_stride", "epochs", "micro_batch", "global_batch"]:
        t.add_argument("--" + k.replace("_", "-"), type=int, default=FALL26[k])
    t.add_argument("--warmup-epochs", type=int, default=2,
                   help="course yaml lr_scheduler_warmup_epochs (the repo silently ignores it; 0 reproduces that)")
    t.add_argument("--adam-beta2", type=float, default=0.999, help="yaml is silent -> PyTorch default; repo hardcodes 0.95")
    for k in ["lr", "min_lr", "weight_decay", "sim_coeff", "std_coeff", "cov_coeff", "bcs_coeff", "noise_std"]:
        t.add_argument("--" + k.replace("_", "-"), type=float, default=FALL26[k])
    t.add_argument("--num-slices", type=int, default=FALL26["num_slices"])
    t.add_argument("--dims", type=int, nargs="+", default=FALL26["dims"])
    t.add_argument("--num-res-blocks", type=int, nargs="+", default=FALL26["num_res_blocks"])
    t.add_argument("--probe-every", type=int, default=5)
    t.add_argument("--probe-features", nargs="+", default=["pooled", "flat"], choices=["pooled", "flat"])
    t.add_argument("--probe-window-stride", type=int, default=4)
    t.add_argument("--probe-holdout-frac", type=float, default=0.1)
    t.add_argument("--linear-epochs", type=int, default=100)
    t.add_argument("--wd-grid", type=float, nargs="+", default=[0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    t.add_argument("--k-grid", type=int, nargs="+", default=[1, 3, 5, 10, 20, 50, 100])
    t.add_argument("--diag-windows", type=int, default=2048)
    t.add_argument("--max-steps-per-epoch", type=int, default=0, help="cap micro-steps per epoch (smoke tests; 0 = all)")
    t.add_argument("--ckpt-every-min", type=float, default=15, help="also checkpoint inside an epoch every N minutes")
    t.add_argument("--test-eval", action=argparse.BooleanOptionalAction, default=True,
                   help="after the last epoch, probe the untrained and trained encoder on the test split "
                        "(writes test_eval.json; skipped with a warning if the test split is not cached)")
    t.add_argument("--test-window-stride", type=int, default=1, help="1 = every test window (like valid)")
    t.add_argument("--test-also-valid", action=argparse.BooleanOptionalAction, default=False,
                   help="in the test evaluation, also score the same probes on valid")
    t.add_argument("--test-flat", action="store_true", help="in the test evaluation, also probe flattened features")
    t.add_argument("--keep-every", type=int, default=5, help="also keep encoder/predictor weights every N epochs (0 = off)")
    t.add_argument("--cudnn-benchmark", action=argparse.BooleanOptionalAction, default=True)
    t.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("evaluate", help="diagnostics + probes for every checkpoint in a folder (e.g. a repo run)")
    e.add_argument("--ckpt-dir", required=True, help="folder with ConvEncoder_<n>.pth (+ ConvPredictor_<n>.pth)")
    e.add_argument("--label", required=True); e.add_argument("--out", required=True, help="output JSON (history format)")
    e.add_argument("--cache", required=True); e.add_argument("--repo-dir", required=True)
    e.add_argument("--encoder-prefix", default="ConvEncoder_"); e.add_argument("--predictor-prefix", default="ConvPredictor_")
    e.add_argument("--epoch-offset", type=int, default=1, help="repo names checkpoints by 0-based epoch: _1 = after 2 epochs")
    e.add_argument("--include-init", action="store_true", help="also evaluate an untrained encoder (epoch 0)")
    e.add_argument("--slow-k", dest="slow_K", type=int, default=0, help="'mine' runs: report slow-channel diagnostics for channels [:K]")
    e.add_argument("--res", type=int, default=FALL26["res"]); e.add_argument("--out-hw", type=int, default=None)
    e.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    e.add_argument("--data-device", default="auto"); e.add_argument("--seed", type=int, default=0)
    e.add_argument("--num-frames", type=int, default=FALL26["num_frames"])
    e.add_argument("--window-stride", type=int, default=FALL26["window_stride"])
    e.add_argument("--dims", type=int, nargs="+", default=FALL26["dims"])
    e.add_argument("--num-res-blocks", type=int, nargs="+", default=FALL26["num_res_blocks"])
    e.add_argument("--probe-features", nargs="+", default=["pooled", "flat"], choices=["pooled", "flat"])
    e.add_argument("--probe-window-stride", type=int, default=4); e.add_argument("--probe-holdout-frac", type=float, default=0.1)
    e.add_argument("--linear-epochs", type=int, default=400)
    e.add_argument("--wd-grid", type=float, nargs="+", default=[0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    e.add_argument("--k-grid", type=int, nargs="+", default=[1, 3, 5, 10, 20, 50, 100])
    e.add_argument("--diag-windows", type=int, default=2048)
    e.add_argument("--cudnn-benchmark", action=argparse.BooleanOptionalAction, default=True)
    e.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    e.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("summarize"); s.add_argument("--runs", required=True)
    s.add_argument("--res", type=int, default=FALL26["res"]); s.set_defaults(func=cmd_summarize)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
