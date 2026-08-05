#!/usr/bin/env python3
"""
train_score_cifar10.py
=======================
Train a VP-SDE score network on CIFAR-10.

CIFAR ADAPTATION (vs. the two-moons version):
  - Data: CIFAR-10 (32x32x3 = 3072-D) via torchvision instead of sklearn's
    make_moons. Images are standardised (zero mean / unit std, computed
    per-pixel over the training split) and flattened to (N, 3072) so the
    on-disk format (data_samples.npz: x_train, x_test, mu, std) matches the
    two-moons script exactly.
  - Model: the two-moons ScoreNet was a plain MLP (fine for D=2). For
    D=3072 an MLP would need an enormous first layer and has no spatial
    inductive bias, so this version uses a small time-conditioned
    convolutional U-Net instead (see ScoreNet below). It still exposes the
    same forward(x, t) signature operating on FLAT (B, D) tensors — it just
    reshapes to (B, 3, 32, 32) internally — so `run_experiments_cifar10.py`
    (which does autograd.functional.jvp/jacobian on flattened vectors) does
    not need to know the input is image-shaped.
  - Everything else (VP-SDE schedule, DSM loss + its FIX 1-4 comments,
    OneCycleLR, training loop) is unchanged from the two-moons script.

Outputs (saved to --outdir):
  score_net.pt          — trained ScoreNet state dict
  training_history.npz  — loss per epoch
  data_samples.npz      — (x_train, x_test) used for training / benchmarking

Usage
-----
  python train_score_cifar10.py
  python train_score_cifar10.py --outdir results_cifar10 --epochs 200 --n_samples 45000

SLURM note: unlike two-moons (CPU, <5 min), this needs a GPU. On a single
modern GPU, ~200 epochs over CIFAR-10 with base_ch=64 takes on the order of
a few hours; scale --epochs / --base_ch down for a quick smoke test.
"""

import argparse, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torchvision import datasets, transforms


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--outdir",      type=str,   default="results_cifar10")
    p.add_argument("--data_root",   type=str,
                   default="/home/hpc/dsnf/dsnf124h/inverse-stochastic-resonance_MT/___hiwi/integral_compu/data_cifar",
                   help="Where CIFAR-10 is already extracted (downloaded "
                        "separately on the login node; this script never "
                        "attempts to download).")
    p.add_argument("--n_samples",   type=int,   default=45000,
                   help="Training set size (max 50000; rest is spare)")
    p.add_argument("--n_test",      type=int,   default=1000,
                   help="Hold-out set size for benchmarking (drawn from the "
                        "official CIFAR-10 test split)")
    p.add_argument("--epochs",      type=int,   default=200)
    p.add_argument("--batch_size",  type=int,   default=128)
    p.add_argument("--lr",          type=float, default=2e-4)
    p.add_argument("--base_ch",     type=int,   default=64,
                   help="Base channel width of the U-Net ScoreNet")
    p.add_argument("--t_emb_dim",   type=int,   default=128)
    p.add_argument("--grayscale",   action="store_true",
                   help="Convert to 1-channel (D=1024) instead of RGB "
                        "(D=3072). Much cheaper for the Jacobian/exact-trace "
                        "experiments in run_experiments_cifar10.py.")
    p.add_argument("--seed",        type=int,   default=42)
    return p.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
#  VP-SDE schedule  (identical to two-moons version; shared with experiment script)
# ══════════════════════════════════════════════════════════════════════════════

BETA_MIN = 0.1
BETA_MAX = 20.0
T0       = 1e-3
T1       = 1.0


def log_alpha(t: torch.Tensor) -> torch.Tensor:
    return -0.25 * t**2 * (BETA_MAX - BETA_MIN) - 0.5 * t * BETA_MIN

def alpha(t: torch.Tensor) -> torch.Tensor:
    return torch.exp(log_alpha(t))

def sigma(t: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.clamp(1.0 - alpha(t)**2, min=1e-10))


# ══════════════════════════════════════════════════════════════════════════════
#  Score network  (CIFAR ADAPTATION: small time-conditioned conv U-Net,
#  shared with experiment script — the two files must define identical
#  classes so state_dict() loads back correctly)
# ══════════════════════════════════════════════════════════════════════════════

class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int, max_freq: float = 100.0):
        super().__init__()
        half  = dim // 2
        freqs = torch.exp(-np.log(max_freq) * torch.arange(half) / max(half - 1, 1))
        self.register_buffer("freqs", freqs)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t    = t.float()
        args = t[:, None] * self.freqs[None, :]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class ResBlock(nn.Module):
    """Time-conditioned residual conv block (FiLM-style additive bias)."""
    def __init__(self, in_ch: int, out_ch: int, t_emb_dim: int):
        super().__init__()
        self.norm1     = nn.GroupNorm(min(8, in_ch), in_ch)
        self.conv1     = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.temb_proj = nn.Linear(t_emb_dim, out_ch)
        self.norm2     = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2     = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip      = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb_proj(temb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class ScoreNet(nn.Module):
    """
    Time-conditioned small U-Net: s_θ(x, t) ≈ ∇_x log p_t(x).

    Accepts and returns FLAT (B, D) tensors (D = C*H*W) so it is a drop-in
    replacement for the two-moons MLP ScoreNet from the point of view of
    the rest of the codebase (DSM loss, jvp_col_batch, exact_trace_batch
    all operate on flat vectors and never need to know about the (C,H,W)
    structure).
    """
    def __init__(self, data_dim: int = 3 * 32 * 32, img_channels: int = 3,
                 img_size: int = 32, base_ch: int = 64, t_emb_dim: int = 128):
        super().__init__()
        assert data_dim == img_channels * img_size * img_size, (
            f"data_dim={data_dim} does not match img_channels*img_size^2="
            f"{img_channels * img_size * img_size}")
        self.C, self.H, self.W = img_channels, img_size, img_size

        self.t_emb = SinusoidalEmbedding(t_emb_dim)
        te = t_emb_dim * 4
        self.t_mlp = nn.Sequential(
            nn.Linear(t_emb_dim, te), nn.SiLU(), nn.Linear(te, te))

        c = base_ch
        self.in_conv = nn.Conv2d(self.C, c, 3, padding=1)          # 32x32, c
        self.down1   = ResBlock(c,       c,     te)                # 32x32, c
        self.down2   = ResBlock(c,       c * 2, te)                # 32x32, 2c
        self.pool    = nn.AvgPool2d(2)                             # -> 16x16
        self.down3   = ResBlock(c * 2,   c * 2, te)                # 16x16, 2c
        self.mid     = ResBlock(c * 2,   c * 2, te)                # 16x16, 2c
        self.up1     = ResBlock(c * 2 + c * 2, c * 2, te)          # concat(mid, down3)
        self.upsamp  = nn.Upsample(scale_factor=2, mode="nearest") # -> 32x32
        self.up2     = ResBlock(c * 2 + c, c, te)                  # concat(up1, down1)
        self.out_norm = nn.GroupNorm(min(8, c), c)
        self.out_conv = nn.Conv2d(c, self.C, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        scalar = (x.dim() == 1)
        if scalar:
            x = x.unsqueeze(0)
        if t.dim() == 0:
            t = t.unsqueeze(0).expand(x.shape[0])

        B   = x.shape[0]
        img = x.view(B, self.C, self.H, self.W)
        temb = self.t_mlp(self.t_emb(t.to(x.device)))

        h0  = self.in_conv(img)
        h1  = self.down1(h0, temb)
        h2  = self.down2(h1, temb)
        h2p = self.pool(h2)
        h3  = self.down3(h2p, temb)
        m   = self.mid(h3, temb)

        u1 = self.up1(torch.cat([m, h3], dim=1), temb)
        u1_up = self.upsamp(u1)
        u2 = self.up2(torch.cat([u1_up, h1], dim=1), temb)

        out = self.out_conv(F.silu(self.out_norm(u2)))
        out_flat = out.reshape(B, -1)
        return out_flat.squeeze(0) if scalar else out_flat


# ══════════════════════════════════════════════════════════════════════════════
#  Denoising Score Matching loss  (unchanged from two-moons script)
# ══════════════════════════════════════════════════════════════════════════════

def dsm_loss(model: ScoreNet, x0: torch.Tensor) -> torch.Tensor:
    B   = x0.shape[0]
    dev = x0.device

    # FIX 2 (carried over): log-uniform sampling instead of uniform.
    log_t = torch.rand(B, device=dev) * (np.log(T1) - np.log(T0)) + np.log(T0)
    t     = torch.exp(log_t)

    at  = alpha(t.float())
    st  = sigma(t.float())
    eps = torch.randn_like(x0)
    xt  = at[:, None] * x0 + st[:, None] * eps

    target = -eps / st[:, None]
    pred   = model(xt, t)
    raw    = ((pred - target) ** 2).mean(dim=-1)   # (B,)

    # FIX 3 (carried over): weight each sample by sigma(t)^2.
    weights = st**2
    return (weights * raw).mean()


# ══════════════════════════════════════════════════════════════════════════════
#  Data
# ══════════════════════════════════════════════════════════════════════════════

def _load_split_via_dataloader(root: str, train: bool, tfm, batch_size: int = 1024):
    """
    Load an entire CIFAR-10 split (train or test) into one big (N, C, H, W)
    numpy array via a DataLoader, instead of indexing ds[i] one at a time —
    noticeably faster for the full 50k/10k split.

    download=False always: this script assumes CIFAR-10 was already
    downloaded separately (e.g. on the login node, which has internet
    access) into `root`; compute nodes on the cluster typically do not,
    so attempting download=True there will time out (see the earlier
    urllib.error.URLError).
    """
    ds = torchvision.datasets.CIFAR10(
        root=root, train=train, download=False, transform=tfm)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=2)

    imgs = []
    for x, _ in loader:
        imgs.append(x.numpy())
    return np.concatenate(imgs, axis=0)  # (N, C, H, W)


def load_cifar10(args):
    """
    Returns (x_train, x_test, mu, std) as flattened float32 numpy arrays of
    shape (N, D), where D = 3072 (RGB) or 1024 (--grayscale).

    Standardisation matches the two-moons script: zero mean / unit std
    computed per-pixel-per-channel over the training split, then applied
    to both splits. mu/std are saved alongside the data so downstream
    scripts can invert the normalisation if they need pixel-space samples.
    """
    tfm_list = [T.ToTensor()]  # -> [0,1], shape (C,H,W)
    if args.grayscale:
        tfm_list.insert(0, T.Grayscale(num_output_channels=1))
    tfm = T.Compose(tfm_list)

    print("\n[data]  loading CIFAR-10 (already downloaded, download=False) ...")
    train_imgs = _load_split_via_dataloader(args.data_root, train=True,  tfm=tfm)  # (50000, C, H, W)
    test_imgs  = _load_split_via_dataloader(args.data_root, train=False, tfm=tfm)  # (10000, C, H, W)

    rng = np.random.default_rng(args.seed)

    def subsample_flat(imgs: np.ndarray, n: int) -> np.ndarray:
        n = min(n, len(imgs))
        idx = rng.choice(len(imgs), size=n, replace=False)
        return imgs[idx].reshape(n, -1).astype(np.float32)

    x_train_raw = subsample_flat(train_imgs, args.n_samples)
    x_test_raw  = subsample_flat(test_imgs,  args.n_test)

    mu  = x_train_raw.mean(axis=0)
    std = x_train_raw.std(axis=0) + 1e-8

    x_train = (x_train_raw - mu) / std
    x_test  = (x_test_raw  - mu) / std
    return x_train, x_test, mu, std


# ══════════════════════════════════════════════════════════════════════════════
#  Training
# ══════════════════════════════════════════════════════════════════════════════

def train(args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    script_dir  = os.path.dirname(os.path.abspath(__file__))
    args.outdir = os.path.join(script_dir, args.outdir)
    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[setup]  device={device}  outdir={args.outdir}")

    # ── Data ─────────────────────────────────────────────────────────────
    img_channels = 1 if args.grayscale else 3
    img_size     = 32
    data_dim     = img_channels * img_size * img_size

    x_train, x_test, mu, std = load_cifar10(args)

    np.savez(os.path.join(args.outdir, "data_samples.npz"),
             x_train=x_train, x_test=x_test, mu=mu, std=std,
             img_channels=img_channels, img_size=img_size)
    print(f"[data]   train={len(x_train)}  test={len(x_test)}  "
          f"shape={x_train.shape}  (C={img_channels}, H=W={img_size})")

    # ── Model ─────────────────────────────────────────────────────────────
    model = ScoreNet(data_dim=data_dim, img_channels=img_channels,
                      img_size=img_size, base_ch=args.base_ch,
                      t_emb_dim=args.t_emb_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model]  ScoreNet (U-Net)  params={n_params:,}  base_ch={args.base_ch}")

    opt   = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    steps_per_epoch = max(1, (len(x_train) + args.batch_size - 1) // args.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr,
        epochs=args.epochs, steps_per_epoch=steps_per_epoch,
        pct_start=0.1, anneal_strategy="cos"
    )

    X_t = torch.tensor(x_train, dtype=torch.float32)
    ds  = torch.utils.data.TensorDataset(X_t)
    dl  = torch.utils.data.DataLoader(
              ds, batch_size=args.batch_size, shuffle=True,
              num_workers=2, pin_memory=(device.type == "cuda"))

    # ── Training loop ─────────────────────────────────────────────────────
    print(f"\n[train]  {args.epochs} epochs · batch={args.batch_size} · lr={args.lr}")
    history = []
    log_every = max(1, args.epochs // 20)

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        for (batch,) in dl:
            batch = batch.to(device, non_blocking=True)
            loss  = dsm_loss(model, batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            epoch_loss += loss.item() * len(batch)
        epoch_loss /= len(x_train)
        history.append(epoch_loss)

        if epoch % log_every == 0 or epoch == 1:
            print(f"  epoch {epoch:5d}/{args.epochs}  loss={epoch_loss:.6f}  "
                  f"lr={sched.get_last_lr()[0]:.2e}")

    # ── Save ──────────────────────────────────────────────────────────────
    ckpt = os.path.join(args.outdir, "score_net.pt")
    torch.save(model.cpu().state_dict(), ckpt)
    np.savez(os.path.join(args.outdir, "training_history.npz"),
             loss=np.array(history))
    print(f"\n[done]  checkpoint → {ckpt}")
    print(f"        final loss  = {history[-1]:.6f}")


if __name__ == "__main__":
    args = parse_args()
    train(args)