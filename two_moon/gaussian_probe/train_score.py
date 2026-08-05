#!/usr/bin/env python3
"""
train_score_twomoons.py
=======================
Train a VP-SDE score network on the two-moons dataset.

By training on real data (two moons), the Jacobians that appear in the
trace estimation and ODE integration experiments come from the actual
target distribution of score-network Jacobians — not from an arbitrary
synthetic matrix ensemble.

Outputs (saved to --outdir):
  score_net.pt          — trained ScoreNet state dict
  training_history.npz  — loss per epoch
  data_samples.npz      — (x_train, x_test) used for training / benchmarking

Usage
-----
  python train_score_twomoons.py
  python train_score_twomoons.py --outdir results_twomoons --epochs 2000 --n_samples 8000

SLURM note: two-moons is tiny (D=2), so this runs comfortably on CPU in < 5 min.
"""

import argparse, os
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import make_moons


# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--outdir",      type=str,   default="results_twomoons")
    p.add_argument("--n_samples",   type=int,   default=8000,
                   help="Training set size")
    p.add_argument("--n_test",      type=int,   default=500,
                   help="Hold-out set size for benchmarking")
    p.add_argument("--epochs",      type=int,   default=2000)
    p.add_argument("--batch_size",  type=int,   default=512)
    p.add_argument("--lr",          type=float, default=3e-4)
    p.add_argument("--hidden",      type=int,   default=256,
                   help="Hidden width of ScoreNet MLP")
    p.add_argument("--noise",       type=float, default=0.05,
                   help="sklearn make_moons noise std")
    p.add_argument("--seed",        type=int,   default=42)
    return p.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
#  VP-SDE schedule  (shared with experiment script)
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
#  Score network  (shared with experiment script)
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


class ScoreNet(nn.Module):
    """
    Time-conditioned MLP: s_θ(x, t) ≈ ∇_x log p_t(x).
    data_dim=2 for two-moons.
    """
    def __init__(self, data_dim: int = 2, hidden: int = 256, t_emb_dim: int = 32):
        super().__init__()
        self.t_emb = SinusoidalEmbedding(t_emb_dim)
        self.net   = nn.Sequential(
            nn.Linear(data_dim + t_emb_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden),               nn.SiLU(),
            nn.Linear(hidden, hidden),               nn.SiLU(),
            nn.Linear(hidden, hidden),               nn.SiLU(),
            nn.Linear(hidden, data_dim),
        )
        # FIX 1: removed self.out_scale + sigmoid gate.
        # sigmoid(linear(emb)) saturates to ~0 at init, zeroing gradients
        # throughout the entire network for the first many iterations.
        # Standard score MLPs use a plain linear output.

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        scalar = (x.dim() == 1)
        if scalar:
            x = x.unsqueeze(0)
        if t.dim() == 0:
            t = t.unsqueeze(0).expand(x.shape[0])
        emb = self.t_emb(t.to(x.device))
        h   = torch.cat([x, emb], dim=-1)
        out = self.net(h)                  # FIX 1: no sigmoid gate
        return out.squeeze(0) if scalar else out


# ══════════════════════════════════════════════════════════════════════════════
#  Denoising Score Matching loss
# ══════════════════════════════════════════════════════════════════════════════

def dsm_loss(model: ScoreNet, x0: torch.Tensor) -> torch.Tensor:
    B   = x0.shape[0]
    dev = x0.device

    # FIX 2: log-uniform sampling instead of uniform.
    # Uniform t in [T0, T1] catastrophically over-samples small t, where
    # sigma(t) is tiny and the score target magnitude 1/sigma(t) is huge
    # (up to ~9000x at t=T0). This floods gradients with noisy signal
    # from near-zero t while starving the network of useful large-t signal.
    log_t = torch.rand(B, device=dev) * (np.log(T1) - np.log(T0)) + np.log(T0)
    t     = torch.exp(log_t)

    at  = alpha(t.float())
    st  = sigma(t.float())
    eps = torch.randn_like(x0)
    xt  = at[:, None] * x0 + st[:, None] * eps

    # Score target: ∇ log p_t(xt | x0) = -eps / sigma_t
    target = -eps / st[:, None]
    pred   = model(xt, t)
    raw    = ((pred - target) ** 2).mean(dim=-1)   # (B,)

    # FIX 3: weight each sample by sigma(t)^2 to normalize the loss.
    # Without this, terms at small t contribute loss ~1/sigma^2 times
    # more than large-t terms, making the gradient variance enormous
    # (CV ~ 10x) so the optimizer oscillates rather than descends.
    # Multiplying by sigma^2 recovers the epsilon-prediction loss, which
    # has O(1) magnitude uniformly across t.
    weights = t*st**2
    return (weights * raw).mean()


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
    total   = args.n_samples + args.n_test
    X_raw, _ = make_moons(n_samples=total, noise=args.noise,
                          random_state=args.seed)
    X_raw    = X_raw.astype(np.float32)

    # Standardise to zero mean / unit std
    mu  = X_raw.mean(axis=0)
    std = X_raw.std(axis=0) + 1e-8
    X   = (X_raw - mu) / std

    x_train = X[:args.n_samples]
    x_test  = X[args.n_samples:]

    np.savez(os.path.join(args.outdir, "data_samples.npz"),
             x_train=x_train, x_test=x_test, mu=mu, std=std)
    print(f"[data]   train={len(x_train)}  test={len(x_test)}  "
          f"shape={x_train.shape}")

    # ── Model ─────────────────────────────────────────────────────────────
    model = ScoreNet(data_dim=2, hidden=args.hidden).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model]  ScoreNet  params={n_params:,}  hidden={args.hidden}")

    opt   = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    # FIX 4: OneCycleLR with warmup instead of CosineAnnealingLR.
    # CosineAnnealingLR starts at peak LR immediately (no warmup), which
    # causes large noisy updates early when the loss landscape is steep.
    # OneCycleLR warms up over ~10% of training then anneals smoothly.
    steps_per_epoch = max(1, (len(x_train) + args.batch_size - 1) // args.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr,
        epochs=args.epochs, steps_per_epoch=steps_per_epoch,
        pct_start=0.1, anneal_strategy="cos"
    )

    X_t  = torch.tensor(x_train, dtype=torch.float32)
    ds   = torch.utils.data.TensorDataset(X_t)
    dl   = torch.utils.data.DataLoader(
               ds, batch_size=args.batch_size, shuffle=True,
               num_workers=0, pin_memory=(device.type == "cuda"))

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
            sched.step()          # FIX 4: OneCycleLR must step per batch
            epoch_loss += loss.item() * len(batch)
        epoch_loss /= len(x_train)
        # (no sched.step() here — moved inside the batch loop above)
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