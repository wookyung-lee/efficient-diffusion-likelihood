#!/usr/bin/env python3
"""
Same two experiments as the two-moons script, run on a CNN score network
trained on CIFAR-10 (see train_score.py).

CIFAR ADAPTATION (vs. the two-moons version) — the important changes:

  1. ScoreNet / ResBlock now match the conv U-Net defined in
     train_score_cifar10.py (same classes, so the checkpoint loads).

  2. exact_trace_batch now loops per-sample instead of forming one big
     (B*D, B*D) combined Jacobian. At D=2 the combined approach was cheap;
     at CIFAR-10 resolution (D=3072, or 1024 with --grayscale) a combined
     Jacobian across a batch would need (B*D)^2 entries and is simply not
     representable in memory. Looping keeps each call to a (D, D) Jacobian,
     which is still O(D) forward/backward passes (exact Jacobians of a
     conv net are not free) but is at least tractable, and it prints a
     one-time warning when D is large so cost is visible up front.

  3. Experiment 1 (trace-estimator scaling) still uses the existing
     "project to a tractable embedding dimension, train a quick side
     ScoreNet there, sweep K" trick — it's exactly the right tool here.
     The two-moons script projected UP (2 -> D_emb) because two-moons data
     is only 2-D; here we project DOWN (D_full=3072 or 1024 -> D_emb,
     default 32) via a random orthonormal projection of the flattened
     CIFAR-10 test images, because exact ground-truth Jacobians are only
     tractable at modest D. Experiment 2, by contrast, benchmarks
     Hutchinson/Hutch++/JVP-based integrators on the REAL full-resolution
     model — those only need JVPs (single forward+backward passes), which
     are cheap at any D.

  4. Because of (2)+(3), the "ref" (exact-Jacobian) method is EXCLUDED
     from Experiment 2's default --methods list at full CIFAR resolution
     — it would require looping a (3072, 3072) Jacobian through
     solve_ivp's adaptive stepper, which is impractically slow. You can
     still pass --methods ref euler ... explicitly; a warning is printed
     when you do.

  5. plot_data now shows an actual grid of CIFAR-10 images (denormalised
     via the saved mu/std) instead of the two-moons 2-D scatter plot.

  6. TRACE-ESTIMATOR ADAPTATION: the Hutchinson / Hutch++ probe vectors
     are now drawn Rademacher (±1 per entry) instead of standard Gaussian.
     Both distributions are valid Hutchinson probes (E[vv^T] = I), but
     Rademacher vectors have strictly lower variance for the same K, so
     this is a drop-in improvement that keeps every downstream API
     (jvp_col_batch, hutchinson_trace_batch, hutchpp_trace_batch, and the
     Exp-2 integrators that call them) unchanged in shape/signature.

Everything else — the VP-SDE schedule, Hutchinson/Hutch++ estimators,
DPM-Solver++ 2/3 steps, Euler/RK4/DOPRI5 integrators, and CSV/plot
plumbing — is unchanged from the two-moons script.
"""

import argparse, os, time, warnings
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model_dir",     type=str,   default="results_cifar10")
    p.add_argument("--outdir",        type=str,   default=None)
    p.add_argument("--n_bench",       type=int,   default=50)
    p.add_argument("--n_traj_pts",    type=int,   default=20)
    p.add_argument("--k_values",      type=int,   nargs="+",
                   default=[1, 2, 4, 8, 16, 32, 64, 128, 256])
    p.add_argument("--n_repeats",     type=int,   default=200)
    p.add_argument("--n_steps",       type=int,   default=100)
    p.add_argument("--hutch_k",       type=int,   default=16)
    p.add_argument("--dopri_rtol",    type=float, default=1e-5)
    p.add_argument("--dopri_atol",    type=float, default=1e-7)
    p.add_argument("--jvp_chunk",     type=int,   default=32,
                   help="Max number of rows fed through the score network "
                        "in a single torch.autograd.functional.jvp call. "
                        "Hutch++ expands the batch to B*K (or B*K2) rows "
                        "before computing JVPs; at CIFAR-10 resolution that "
                        "easily exceeds GPU memory in one shot. Lower this "
                        "if you still hit CUDA OOM, raise it if you have "
                        "headroom and want more throughput.")
    # CIFAR ADAPTATION: "ref" (exact Jacobian) removed from the default list
    # — see module docstring point 4. Still selectable via --methods.
    p.add_argument("--methods",       nargs="+",
                   choices=["ref", "euler", "rk4", "dpm2", "dpm3", "dopri5"],
                   default=["euler", "rk4", "dpm2", "dpm3", "dopri5"])
    p.add_argument("--seed",          type=int,   default=0)
    # ── Exp-1 tractable-embedding options ─────────────────────────────────
    p.add_argument("--exp1_data_dim", type=int,   default=128, # increases d_emb from 32 to 128
                   help="Project flattened CIFAR-10 images DOWN to this "
                        "dimension for Exp-1 (needed so the exact-Jacobian "
                        "ground truth stays tractable).")
    p.add_argument("--exp1_hidden",   type=int,   default=256,
                   help="Hidden size for the Exp-1 side ScoreNet (a plain "
                        "MLP is fine at this low dimension).")
    p.add_argument("--exp1_n_train",  type=int,   default=20000,
                   help="Quick fine-tune steps for the low-D Exp-1 ScoreNet.")
    # ─────────────────────────────────────────────────────────────────────
    p.add_argument("--verbose",     action="store_true")
    p.add_argument("--smoke_test",  action="store_true")
    p.add_argument("--skip_exp1",   action="store_true")
    p.add_argument("--skip_exp2",   action="store_true")
    p.add_argument("--no_figures",  action="store_true")
    return p.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
#  VP-SDE schedule  
# ══════════════════════════════════════════════════════════════════════════════

BETA_MIN = 0.1
BETA_MAX = 20.0
T0       = 1e-3
T1       = 1.0


def _t(v, device="cpu"):
    if isinstance(v, torch.Tensor):
        return v.float()
    return torch.tensor(float(v), dtype=torch.float32, device=device)

def log_alpha(t):  t = _t(t); return -0.25*t**2*(BETA_MAX-BETA_MIN) - 0.5*t*BETA_MIN
def alpha(t):      return torch.exp(log_alpha(t))
def sigma(t):      return torch.sqrt(torch.clamp(1.0 - alpha(t)**2, min=1e-10))
def beta_t(t):     return BETA_MIN + (BETA_MAX - BETA_MIN) * float(t)
def log_snr(t):    return log_alpha(_t(t)) - torch.log(sigma(_t(t)))

def alpha_f(t):    return float(alpha(_t(t)).item())
def sigma_f(t):    return float(sigma(_t(t)).item())
def log_snr_f(t):  return float(log_snr(_t(t)).item())


# ══════════════════════════════════════════════════════════════════════════════
#  Rademacher probe sampler
# ══════════════════════════════════════════════════════════════════════════════

def sample_rademacher(*shape, device=None, dtype=torch.float32) -> torch.Tensor:
    """
    Draw a tensor of the given shape with i.i.d. entries in {-1, +1}
    (each with probability 1/2), i.e. Rademacher random variables.

    Used in place of torch.randn(...) for Hutchinson-style trace probes:
    both distributions satisfy E[v v^T] = I (so the trace estimator stays
    unbiased), but Rademacher vectors minimise the estimator's variance
    for a fixed number of probes K, since v_i^2 = 1 exactly instead of
    being itself a random variable as it is under a Gaussian.
    """
    return (torch.randint(0, 2, shape, device=device, dtype=torch.long)
            .mul_(2).sub_(1).to(dtype))


# ══════════════════════════════════════════════════════════════════════════════
#  ScoreNet  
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
    """Full-resolution CIFAR-10 ScoreNet (conv U-Net). See train script."""
    def __init__(self, data_dim: int = 3 * 32 * 32, img_channels: int = 3,
                 img_size: int = 32, base_ch: int = 64, t_emb_dim: int = 128):
        super().__init__()
        assert data_dim == img_channels * img_size * img_size
        self.C, self.H, self.W = img_channels, img_size, img_size

        self.t_emb = SinusoidalEmbedding(t_emb_dim)
        te = t_emb_dim * 4
        self.t_mlp = nn.Sequential(
            nn.Linear(t_emb_dim, te), nn.SiLU(), nn.Linear(te, te))

        c = base_ch
        self.in_conv = nn.Conv2d(self.C, c, 3, padding=1)
        self.down1   = ResBlock(c,       c,     te)
        self.down2   = ResBlock(c,       c * 2, te)
        self.pool    = nn.AvgPool2d(2)
        self.down3   = ResBlock(c * 2,   c * 2, te)
        self.mid     = ResBlock(c * 2,   c * 2, te)
        self.up1     = ResBlock(c * 2 + c * 2, c * 2, te)
        self.upsamp  = nn.Upsample(scale_factor=2, mode="nearest")
        self.up2     = ResBlock(c * 2 + c, c, te)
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


class MLPScoreNet(nn.Module):
    """
    Plain MLP ScoreNet, used ONLY for the low-D Exp-1 embedding (see
    _train_scorenet_quick). At D_emb ~ 32 a conv U-Net has no meaningful
    spatial structure to exploit anyway, so a small MLP (identical in
    spirit to the two-moons ScoreNet) is simpler and just as good here.
    """
    def __init__(self, data_dim: int, hidden: int = 256, t_emb_dim: int = 32):
        super().__init__()
        self.t_emb = SinusoidalEmbedding(t_emb_dim)
        self.net   = nn.Sequential(
            nn.Linear(data_dim + t_emb_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden),               nn.SiLU(),
            nn.Linear(hidden, hidden),               nn.SiLU(),
            nn.Linear(hidden, hidden),               nn.SiLU(),
            nn.Linear(hidden, data_dim),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        scalar = (x.dim() == 1)
        if scalar:
            x = x.unsqueeze(0)
        if t.dim() == 0:
            t = t.unsqueeze(0).expand(x.shape[0])
        emb = self.t_emb(t.to(x.device))
        h   = torch.cat([x, emb], dim=-1)
        out = self.net(h)
        return out.squeeze(0) if scalar else out


# ══════════════════════════════════════════════════════════════════════════════
#  Shared globals  (used by drift / trace functions)
# ══════════════════════════════════════════════════════════════════════════════

NET: nn.Module    = None
DEV: torch.device = torch.device("cpu")


def set_globals(model, device):
    global NET, DEV
    NET = model.to(device)
    DEV = device


# ══════════════════════════════════════════════════════════════════════════════
#  Drift  f(x, t) = -β(t)/2 · s_θ(x, t)
# ══════════════════════════════════════════════════════════════════════════════

def drift(x: torch.Tensor, t: float) -> torch.Tensor:
    tv = torch.full((x.shape[0],) if x.dim() == 2 else (1,),
                    t, dtype=torch.float32, device=DEV)
    if x.dim() == 1:
        tv = tv.squeeze(0)
    return -0.5 * beta_t(t) * NET(x, tv)


# ══════════════════════════════════════════════════════════════════════════════
#  Batched JVP primitive
#
#  CIFAR ADAPTATION: Hutch++ expands the incoming batch to B*K1/B*r/B*K2
#  rows before calling this. torch.autograd.functional.jvp computes a JVP
#  via a double-backward trick, which keeps a second graph alive on top of
#  the score network's forward activations. At CIFAR-10 resolution
#  (D=3072, conv score net) that is *not* cheap the way it was for the
#  two-moons MLP — pushing a few hundred rows through in one call can
#  exceed GPU memory even though each individual row is small. We chunk
#  the row dimension so at most JVP_CHUNK rows are ever live on the GPU
#  for a single jvp() call; results are concatenated afterwards. This
#  trades a bit of extra Python-loop overhead for bounded peak memory.
# ══════════════════════════════════════════════════════════════════════════════

JVP_CHUNK = 32  # overwritten from args.jvp_chunk in main()


def _jvp_col_batch_unchunked(x: torch.Tensor, t: float, v: torch.Tensor) -> torch.Tensor:
    B, D = x.shape
    x_flat = x.reshape(-1)
    v_flat = v.reshape(-1)

    def f_flat(xf):
        return drift(xf.reshape(B, D), t).reshape(-1)

    _, jv_flat = torch.autograd.functional.jvp(
        f_flat, x_flat, v_flat, create_graph=False)
    return jv_flat.reshape(B, D)


def jvp_col_batch(x: torch.Tensor, t: float, v: torch.Tensor) -> torch.Tensor:
    B, D = x.shape
    chunk = JVP_CHUNK if JVP_CHUNK and JVP_CHUNK > 0 else B
    if chunk >= B:
        return _jvp_col_batch_unchunked(x, t, v)

    out_chunks = []
    for s in range(0, B, chunk):
        e = min(s + chunk, B)
        out_chunks.append(_jvp_col_batch_unchunked(x[s:e], t, v[s:e]))
    result = torch.cat(out_chunks, dim=0)
    # Drop the per-chunk activation graphs promptly instead of waiting for
    # the allocator to reclaim them lazily; this matters a lot when this
    # function is called dozens of times per integrator step.
    del out_chunks
    return result


# ══════════════════════════════════════════════════════════════════════════════
#  Exact trace  (CIFAR ADAPTATION: loop per-sample, warn at high D)
# ══════════════════════════════════════════════════════════════════════════════

EXACT_TRACE_WARN_DIM = 512
_exact_trace_warned  = False

def exact_trace_batch(x: torch.Tensor, t: float) -> torch.Tensor:
    """
    Exact trace of the Jacobian of drift(., t), one sample at a time.

    The two-moons version formed a single combined (B*D, B*D) Jacobian
    across the whole batch — fine at D=2, but a combined Jacobian at
    CIFAR-10 resolution (D=3072) would need (B*3072)^2 entries and cannot
    be materialised. Looping keeps memory to O(D^2) per sample; it is
    still only really practical for the low-D Exp-1 embedding (D_emb
    ~ tens), which is exactly where this function is used by default.
    """
    global _exact_trace_warned
    B, D = x.shape
    if D > EXACT_TRACE_WARN_DIM and not _exact_trace_warned:
        print(f"[warn] exact_trace_batch called with D={D}: an exact "
              f"Jacobian trace costs O(D) forward/backward passes PER "
              f"SAMPLE, per call. This is fine for the Exp-1 embedding "
              f"(small D_emb) but will be very slow as an ODE reference "
              f"at full CIFAR-10 resolution.")
        _exact_trace_warned = True

    traces = torch.empty(B, device=x.device)
    for i in range(B):
        xi = x[i]

        def f_i(xf):
            return drift(xf.unsqueeze(0), t).squeeze(0)

        Ji = torch.autograd.functional.jacobian(f_i, xi, vectorize=True)  # (D, D)
        traces[i] = torch.diagonal(Ji).sum()
    return traces


# ══════════════════════════════════════════════════════════════════════════════
#  Batched Hutchinson estimator  (Rademacher probes)
# ══════════════════════════════════════════════════════════════════════════════

def hutchinson_trace_batch(x: torch.Tensor, t: float, K: int) -> torch.Tensor:
    B, D   = x.shape
    V      = sample_rademacher(B * K, D, device=DEV)
    X_rep  = x.repeat_interleave(K, dim=0)
    AV     = jvp_col_batch(X_rep, t, V)
    quad   = (V * AV).sum(dim=-1)
    return quad.reshape(B, K).mean(dim=1)


# ══════════════════════════════════════════════════════════════════════════════
#  Batched Hutch++ estimator   (Rademacher probes)
# ══════════════════════════════════════════════════════════════════════════════

def hutchpp_trace_batch(x: torch.Tensor, t: float, K: int) -> torch.Tensor:
    B, D = x.shape
    K1   = max(1, min(K // 2, D))
    K2   = max(1, K - K1)

    G        = sample_rademacher(B, D, K1, device=DEV)
    AG_cols  = [jvp_col_batch(x, t, G[:, :, i]) for i in range(K1)]
    AG       = torch.stack(AG_cols, dim=2)
    Q, _     = torch.linalg.qr(AG)
    r        = Q.shape[2]
    AQ_cols  = [jvp_col_batch(x, t, Q[:, :, i]) for i in range(r)]
    AQ       = torch.stack(AQ_cols, dim=2)
    QtAQ     = torch.bmm(Q.permute(0, 2, 1), AQ)
    tr_det   = torch.diagonal(QtAQ, dim1=1, dim2=2).sum(dim=1)

    G2       = sample_rademacher(B * K2, D, device=DEV)
    X_rep    = x.repeat_interleave(K2, dim=0)
    Q_rep    = Q.repeat_interleave(K2, dim=0)
    QtG2     = torch.bmm(Q_rep.permute(0, 2, 1), G2.unsqueeze(-1))
    G2_perp  = G2 - torch.bmm(Q_rep, QtG2).squeeze(-1)
    AG2_perp = jvp_col_batch(X_rep, t, G2_perp)
    QtAG2    = torch.bmm(Q_rep.permute(0, 2, 1), AG2_perp.unsqueeze(-1))
    AG2_pp   = AG2_perp - torch.bmm(Q_rep, QtAG2).squeeze(-1)
    quad2    = (G2_perp * AG2_pp).sum(dim=-1)
    tr_stoch = quad2.reshape(B, K2).mean(dim=1)

    return tr_det + tr_stoch


def hutchpp_trace_t_batch(x: torch.Tensor, t: float, K: int) -> torch.Tensor:
    """Alias used by Exp-2 integrators."""
    return hutchpp_trace_batch(x, t, K)


# ══════════════════════════════════════════════════════════════════════════════
#  Scalar wrappers (for ODE callbacks)  
# ══════════════════════════════════════════════════════════════════════════════

def exact_trace_scalar(x: torch.Tensor, t: float) -> float:
    return float(exact_trace_batch(x.unsqueeze(0), t)[0].item())

def hutchpp_trace_scalar(x: torch.Tensor, t: float, K: int) -> torch.Tensor:
    return hutchpp_trace_t_batch(x.unsqueeze(0), t, K)[0]


# ══════════════════════════════════════════════════════════════════════════════
#  Quick score-matching train loop (for the low-D Exp-1 ScoreNet)
# ══════════════════════════════════════════════════════════════════════════════

def _train_scorenet_quick(model: "MLPScoreNet", x_data: np.ndarray,
                          n_steps: int, device, seed: int = 1) -> "MLPScoreNet":
    """
    Minimal denoising score-matching loop so the Exp-1 ScoreNet is not
    completely random. x_data: (N, D_emb) float32 — the CIFAR-10 test set
    randomly projected down to D_emb dimensions (see experiment1_trace).
    """
    torch.manual_seed(seed)
    model = model.to(device).train()
    opt   = torch.optim.Adam(model.parameters(), lr=3e-4)
    X     = torch.tensor(x_data, dtype=torch.float32, device=device)
    N     = X.shape[0]
    bs    = min(256, N)
    rng   = torch.Generator(device=device)
    rng.manual_seed(seed)

    for step in range(n_steps):
        idx    = torch.randint(0, N, (bs,), generator=rng, device=device)
        x0     = X[idx]
        t_s    = torch.rand(bs, device=device, generator=rng) * (T1 - T0) + T0
        a      = alpha(t_s).unsqueeze(1)
        s      = sigma(t_s).unsqueeze(1)
        eps    = torch.randn_like(x0)
        x_t    = a * x0 + s * eps
        score  = model(x_t, t_s)
        target = -eps / s
        loss   = (score - target).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) % max(1, n_steps // 5) == 0:
            print(f"    [Exp-1 ScoreNet train] step {step+1}/{n_steps}  loss={loss.item():.4f}")

    model.eval()
    return model


# ══════════════════════════════════════════════════════════════════════════════
#  Experiment 1 — Trace Estimation on a tractable embedding of CIFAR-10
# ══════════════════════════════════════════════════════════════════════════════

def experiment1_trace(args, x_test: np.ndarray, out_dir: str):
    """
    CIFAR ADAPTATION: the two-moons script projected 2-D points UP to a
    higher dimension. Here we project the (already high-D) flattened
    CIFAR-10 test images DOWN to a tractable dimension D_emb, via a random
    orthonormal projection, then train a fresh small MLP ScoreNet at that
    dimension. This keeps the exact-Jacobian ground truth tractable while
    still sweeping K over the extended --k_values range to see the
    expected O(1/K) (Hutchinson) vs O(1/K^2) (Hutch++) scaling.

    x_test here is the FULL-resolution (D=3072 or 1024) standardised
    CIFAR-10 test set loaded from data_samples.npz.
    """
    D_emb  = args.exp1_data_dim
    D_full = x_test.shape[1]

    print("\n" + "="*70)
    print("EXPERIMENT 1: Trace Estimation (tractable CIFAR-10 embedding)")
    print("="*70)
    print(f"  Full (flattened) data dim : {D_full}")
    print(f"  Embedded data dim         : {D_emb}  (--exp1_data_dim)")
    print(f"  Test points               : {args.n_bench}")
    print(f"  Traj points/pt            : {args.n_traj_pts}")
    print(f"  K values                  : {args.k_values}")
    print(f"  Repeats/K                 : {args.n_repeats}")
    print(f"  Ground truth              : Exact {D_emb}×{D_emb} Jacobian diagonal\n")

    # ── 1. Fixed random orthonormal projection D_full → D_emb ────────────
    rng_proj = np.random.default_rng(42)
    G = rng_proj.standard_normal((D_full, D_emb)).astype(np.float32)
    P, _ = np.linalg.qr(G)                       # (D_full, D_emb), orthonormal cols
    x_test_emb = x_test[:args.n_bench] @ P       # (n_bench, D_emb)
    print(f"  Projected x_test  : {x_test_emb.shape}")

    # ── 2. Train a fresh MLP ScoreNet for D_emb ──────────────────────────
    print(f"  Training Exp-1 ScoreNet(data_dim={D_emb}) "
          f"for {args.exp1_n_train} steps…")
    model_emb = MLPScoreNet(data_dim=D_emb, hidden=args.exp1_hidden, t_emb_dim=32)
    model_emb = _train_scorenet_quick(
        model_emb, x_test_emb, args.exp1_n_train, DEV, seed=args.seed + 1)

    # ── 3. Swap global NET (save original for Exp-2 restore) ─────────────
    original_net = NET
    set_globals(model_emb, DEV)

    # ── 4. Build (x_noisy, t) pairs from embedded data ───────────────────
    rng = np.random.default_rng(args.seed)
    xs_np, ts_list = [], []
    for x0 in x_test_emb:
        t_vals = rng.uniform(T0, T1, size=args.n_traj_pts)
        for t in t_vals:
            a = alpha_f(t); s = sigma_f(t)
            noise = rng.standard_normal(x0.shape).astype(np.float32)
            xs_np.append(a * x0 + s * noise)
            ts_list.append(float(t))

    N_pts = len(xs_np)
    xs_np = np.stack(xs_np, axis=0)
    print(f"  Total (x,t) pairs : {N_pts}")

    # ── 5. Exact traces (grouped by t) ───────────────────────────────────
    print("  Computing exact traces…")
    xs_all = torch.tensor(xs_np, dtype=torch.float32, device=DEV)
    t_to_idx: dict = {}
    for i, t in enumerate(ts_list):
        t_to_idx.setdefault(t, []).append(i)

    exact_traces_all = torch.zeros(N_pts, device=DEV)
    for t_val, idxs in t_to_idx.items():
        x_grp = xs_all[idxs]
        exact_traces_all[idxs] = exact_trace_batch(x_grp, t_val)
    exact_np = exact_traces_all.cpu().numpy()

    # ── 6. Per-K sweep ────────────────────────────────────────────────────
    results = {}
    for K in args.k_values:
        R = args.n_repeats
        h_all   = np.zeros((N_pts, R))
        hpp_all = np.zeros((N_pts, R))

        for t_val, idxs in t_to_idx.items():
            x_grp = xs_all[idxs]
            G_sz  = len(idxs)
            x_rep = x_grp.repeat_interleave(R, dim=0)

            h_est   = hutchinson_trace_batch(x_rep, t_val, K)
            hpp_est = hutchpp_trace_batch(x_rep, t_val, K)

            h_all[idxs, :]   = h_est.detach().cpu().numpy().reshape(G_sz, R)
            hpp_all[idxs, :] = hpp_est.detach().cpu().numpy().reshape(G_sz, R)

        h_means   = h_all.mean(axis=1)
        hpp_means = hpp_all.mean(axis=1)
        h_errs    = (h_means   - exact_np) ** 2
        hpp_errs  = (hpp_means - exact_np) ** 2

        results[K] = {
            "hutch_mse":  float(h_errs.mean()),
            "hutch_var":  float(h_all.var()),
            "hpp_mse":    float(hpp_errs.mean()),
            "hpp_var":    float(hpp_all.var()),
        }
        results[K]["ratio_mse"] = (
            results[K]["hutch_mse"] / (results[K]["hpp_mse"] + 1e-12))

        print(f"  K={K:4d}  |  "
              f"Hutch  MSE={results[K]['hutch_mse']:.4e}  "
              f"Var={results[K]['hutch_var']:.4e}  |  "
              f"Hutch++ MSE={results[K]['hpp_mse']:.4e}  "
              f"Var={results[K]['hpp_var']:.4e}  |  "
              f"ratio={results[K]['ratio_mse']:.2f}×")

    # ── 7. Restore original model so Exp-2 uses the full-res ScoreNet ────
    set_globals(original_net, DEV)
    print("  [Exp-1 done — original full-resolution model restored for Exp-2]")

    # ── Save ──────────────────────────────────────────────────────────────
    os.makedirs(out_dir, exist_ok=True)
    save_dict = {"k_values": np.array(args.k_values), "data_dim": D_emb}
    for key in ("hutch_mse", "hutch_var", "hpp_mse", "hpp_var", "ratio_mse"):
        save_dict[key] = np.array([results[K][key] for K in args.k_values])
    np.savez(os.path.join(out_dir, "exp1_results.npz"), **save_dict)

    csv_path = os.path.join(out_dir, "exp1_summary.csv")
    with open(csv_path, "w") as f:
        f.write("K,hutchinson_mse,hutchinson_var,hutchpp_mse,hutchpp_var,mse_ratio\n")
        for K in args.k_values:
            r = results[K]
            f.write(f"{K},{r['hutch_mse']:.6e},{r['hutch_var']:.6e},"
                    f"{r['hpp_mse']:.6e},{r['hpp_var']:.6e},{r['ratio_mse']:.4f}\n")
    print(f"\n  Saved: {out_dir}/exp1_results.npz")
    print(f"  Saved: {csv_path}")
    return results


# ══════════════════════════════════════════════════════════════════════════════
#  φ functions for DPM-Solver++  
# ══════════════════════════════════════════════════════════════════════════════

def phi1(h: float) -> float:
    return (np.exp(h) - 1.0) / h if abs(h) > 1e-6 \
           else 1.0 + h/2 + h**2/6 + h**3/24

def phi2(h: float) -> float:
    if abs(h) > 1e-4:
        return (np.exp(h) - 1.0 - h) / (h * h)
    return 0.5 + h/6 + h**2/24 + h**3/120


# ══════════════════════════════════════════════════════════════════════════════
#  Scaled score for DPM-Solver++  
# ══════════════════════════════════════════════════════════════════════════════

def _scaled_score(x: torch.Tensor, t: float) -> torch.Tensor:
    B  = x.shape[0] if x.dim() == 2 else 1
    tv = torch.full((B,), t, dtype=torch.float32, device=DEV)
    if x.dim() == 1: tv = tv.squeeze(0)
    return (sigma_f(t) ** 2) * NET(x, tv)


# ══════════════════════════════════════════════════════════════════════════════
#  DPM-Solver++ steps  
# ══════════════════════════════════════════════════════════════════════════════

def _dpm2_step(x_s, t_s, t_t):
    as_, ss = alpha_f(t_s), sigma_f(t_s)
    at, st  = alpha_f(t_t), sigma_f(t_t)
    h       = log_snr_f(t_t) - log_snr_f(t_s)
    hs_s    = _scaled_score(x_s, t_s)
    x_pred  = (st/ss) * x_s - at * phi1(h) * hs_s
    hs_t    = _scaled_score(x_pred, t_t)
    x_t     = x_pred - at * phi1(h) * 0.5 * (hs_t - hs_s)
    return x_t, 2


def _dpm3_step(x_s, t_s, t_m, t_t, x_m_prev=None):
    if x_m_prev is None:
        x_m, nfe1 = _dpm2_step(x_s, t_s, t_m)
        x_t, nfe2 = _dpm2_step(x_m, t_m, t_t)
        return x_t, x_m, nfe1 + nfe2
    as_, ss = alpha_f(t_s), sigma_f(t_s)
    am, sm  = alpha_f(t_m), sigma_f(t_m)
    at, st  = alpha_f(t_t), sigma_f(t_t)
    h_m = log_snr_f(t_m) - log_snr_f(t_s)
    h_t = log_snr_f(t_t) - log_snr_f(t_s)
    r   = h_m / h_t
    hs_s = _scaled_score(x_s, t_s)
    hs_m = _scaled_score(x_m_prev, t_m)
    x_pred = (st/ss)*x_s - at*phi1(h_t)*hs_s - at*phi2(h_t)/(2*r)*(hs_m - hs_s)
    hs_t   = _scaled_score(x_pred, t_t)
    x_t    = x_pred - at*phi1(h_t)*0.5*(hs_t-hs_s) - at*phi2(h_t)/(2*r)*(hs_t-hs_m)
    return x_t, x_m_prev, 3


# ══════════════════════════════════════════════════════════════════════════════
#  Experiment 2 integrators  (unchanged — JVP-based, work fine at full D)
# ══════════════════════════════════════════════════════════════════════════════

def run_ref_batch(x0_batch: np.ndarray, K, rtol=1e-7, atol=1e-9, **kw):
    B, D = x0_batch.shape

    def rhs(t, s):
        s_t = s.reshape(B, D + 1)
        x   = torch.tensor(s_t[:, :D].astype(np.float32), device=DEV)
        f   = drift(x, t)
        tr  = exact_trace_batch(x, t)
        ds  = np.empty((B, D + 1))
        ds[:, :D] = f.detach().cpu().numpy()
        ds[:, D]  = -tr.detach().cpu().numpy()
        return ds.reshape(-1)

    s0  = np.concatenate([np.append(x0, 0.0) for x0 in x0_batch])
    t0_ = time.perf_counter()
    sol = solve_ivp(rhs, [T0, T1], s0, method="DOP853", rtol=rtol, atol=atol)
    elapsed = time.perf_counter() - t0_
    s_final = sol.y[:, -1].reshape(B, D + 1)
    return {"xT": s_final[:, :D], "dlogp": s_final[:, D],
            "time": np.full(B, elapsed / B), "nfe": np.full(B, sol.nfev),
            "steps": np.full(B, sol.t.shape[0])}


def run_euler_batch(x0_batch: np.ndarray, n_steps, K, **kw):
    B, D  = x0_batch.shape
    ts    = np.linspace(T0, T1, n_steps + 1)
    h     = float(ts[1] - ts[0])
    x     = torch.tensor(x0_batch.astype(np.float32), device=DEV)
    dlogp = torch.zeros(B, device=DEV)
    nfe   = 0
    t0_   = time.perf_counter()
    for i in range(n_steps):
        t  = float(ts[i])
        f  = drift(x, t)
        tr = hutchpp_trace_t_batch(x, t, K)
        x  = (x + h * f).detach()
        dlogp -= h * tr.detach()
        nfe   += 1 + K
    elapsed = time.perf_counter() - t0_
    return {"xT": x.cpu().numpy(), "dlogp": dlogp.cpu().numpy(),
            "time": np.full(B, elapsed / B), "nfe": np.full(B, nfe),
            "steps": np.full(B, n_steps)}


def run_rk4_batch(x0_batch: np.ndarray, n_steps, K, **kw):
    B, D  = x0_batch.shape
    ts    = np.linspace(T0, T1, n_steps + 1)
    h     = float(ts[1] - ts[0])
    x     = torch.tensor(x0_batch.astype(np.float32), device=DEV)
    dlogp = torch.zeros(B, device=DEV)
    nfe   = 0
    t0_   = time.perf_counter()
    for i in range(n_steps):
        t = float(ts[i]); th = t + 0.5*h; t1 = t + h
        with torch.no_grad():
            k1 = drift(x,             t )
            k2 = drift(x + (h/2)*k1, th)
            k3 = drift(x + (h/2)*k2, th)
            k4 = drift(x + h*k3,      t1)
        tr = hutchpp_trace_t_batch(x, t, K)
        x  = (x + (h/6)*(k1 + 2*k2 + 2*k3 + k4)).detach()
        dlogp -= h * tr.detach()
        nfe   += 4 + K
    elapsed = time.perf_counter() - t0_
    return {"xT": x.cpu().numpy(), "dlogp": dlogp.cpu().numpy(),
            "time": np.full(B, elapsed / B), "nfe": np.full(B, nfe),
            "steps": np.full(B, n_steps)}


def run_dpm2_batch(x0_batch: np.ndarray, n_steps, K, **kw):
    B, D      = x0_batch.shape
    ts        = np.linspace(T0, T1, n_steps + 1)
    x         = torch.tensor(x0_batch.astype(np.float32), device=DEV)
    dlogp     = torch.zeros(B, device=DEV)
    total_nfe = 0
    t0_       = time.perf_counter()
    for i in range(n_steps):
        t_s, t_t = float(ts[i]), float(ts[i+1])
        h_t      = t_t - t_s
        tr_s     = hutchpp_trace_t_batch(x, t_s, K)
        x, nfe_s = _dpm2_step(x, t_s, t_t)
        x        = x.detach()
        tr_t     = hutchpp_trace_t_batch(x, t_t, K)
        dlogp   -= h_t * 0.5 * (tr_s.detach() + tr_t.detach())
        total_nfe += nfe_s + 2 * K
    elapsed = time.perf_counter() - t0_
    return {"xT": x.cpu().numpy(), "dlogp": dlogp.cpu().numpy(),
            "time": np.full(B, elapsed / B), "nfe": np.full(B, total_nfe),
            "steps": np.full(B, n_steps)}


def run_dpm3_batch(x0_batch: np.ndarray, n_steps, K, **kw):
    B, D  = x0_batch.shape
    if n_steps % 2 != 0:
        n_steps -= 1
    ts        = np.linspace(T0, T1, n_steps + 1)
    x         = torch.tensor(x0_batch.astype(np.float32), device=DEV)
    dlogp     = torch.zeros(B, device=DEV)
    total_nfe = 0
    x_m_prev  = None
    t0_       = time.perf_counter()
    i = 0
    while i < n_steps:
        t_s = float(ts[i])
        t_m = float(ts[i+1])
        t_t = float(ts[min(i+2, n_steps)])
        h_t = t_t - t_s
        tr_s   = hutchpp_trace_t_batch(x, t_s, K)
        result = _dpm3_step(x, t_s, t_m, t_t, x_m_prev)
        if len(result) == 3:
            x_t, x_m_prev, nfe_s = result
        else:
            x_t, nfe_s = result; x_m_prev = None
        x    = x_t.detach()
        tr_t = hutchpp_trace_t_batch(x, t_t, K)
        dlogp    -= h_t * 0.5 * (tr_s.detach() + tr_t.detach())
        total_nfe += nfe_s + 2 * K
        i += 2
    elapsed = time.perf_counter() - t0_
    return {"xT": x.cpu().numpy(), "dlogp": dlogp.cpu().numpy(),
            "time": np.full(B, elapsed / B), "nfe": np.full(B, total_nfe),
            "steps": np.full(B, n_steps // 2)}


def run_dopri5_batch(x0_batch: np.ndarray, n_steps, K, rtol=1e-5, atol=1e-7, **kw):
    B, D = x0_batch.shape
    S    = D + 1

    def rhs(t, s):
        s_t = s.reshape(B, S)
        x   = torch.tensor(s_t[:, :D].astype(np.float32), device=DEV)
        f   = drift(x, t)
        tr  = hutchpp_trace_t_batch(x, t, K)
        ds  = np.empty((B, S))
        ds[:, :D] = f.detach().cpu().numpy()
        ds[:, D]  = -tr.detach().cpu().numpy()
        return ds.reshape(-1)

    s0  = np.concatenate([np.append(x0, 0.0) for x0 in x0_batch])
    t0_ = time.perf_counter()
    sol = solve_ivp(rhs, [T0, T1], s0, method="RK45", rtol=rtol, atol=atol)
    elapsed = time.perf_counter() - t0_
    s_final = sol.y[:, -1].reshape(B, S)
    return {"xT": s_final[:, :D], "dlogp": s_final[:, D],
            "time": np.full(B, elapsed / B), "nfe": np.full(B, sol.nfev),
            "steps": np.full(B, sol.t.shape[0])}


METHOD_BATCH_FNS = {
    "ref":    run_ref_batch,
    "euler":  run_euler_batch,
    "rk4":    run_rk4_batch,
    "dpm2":   run_dpm2_batch,
    "dpm3":   run_dpm3_batch,
    "dopri5": run_dopri5_batch,
}

METHOD_LABELS = {
    "ref":    "Exact Jacobian (ref)",
    "euler":  "Euler",
    "rk4":    "RK4",
    "dpm2":   "DPM-Solver++ 2nd order",
    "dpm3":   "DPM-Solver++ 3rd order",
    "dopri5": "DOPRI5 adaptive",
}

# Fixed method -> color mapping, shared across Exp-1 and Exp-2 figures.
# Exp-1 plots Hutchinson in tab:blue / Hutch++ in tab:orange; "ref" is kept
# on tab:blue here too since it plays the same "ground truth" role. Every
# other method gets its own fixed color so the mapping never depends on
# position in --methods (dropping a method from the CLI no longer reshuffles
# everyone else's color).
METHOD_COLORS = {
    "ref":    "tab:blue",
    "euler":  "tab:orange",
    "rk4":    "tab:green",
    "dpm2":   "tab:red",
    "dpm3":   "tab:purple",
    "dopri5": "tab:brown",
}


def experiment2_integrators(args, x_test: np.ndarray, out_dir: str):
    print("\n" + "="*70)
    print("EXPERIMENT 2: Integrator Comparison on CIFAR-10 Score Network")
    print("="*70)
    methods = args.methods
    K       = args.hutch_k
    N       = args.n_steps
    n       = min(args.n_bench, len(x_test))
    x0_b    = x_test[:n].astype(np.float32)

    if "ref" in methods:
        D_full = x0_b.shape[1]
        print(f"  [warn] 'ref' requested at D={D_full}: exact-Jacobian "
              f"reference will loop a ({D_full}x{D_full}) Jacobian through "
              f"solve_ivp's adaptive stepper — this can be extremely slow. "
              f"Consider dropping --methods ref, or reducing --n_bench.")

    print(f"  Test points : {n}")
    print(f"  Methods     : {methods}")
    print(f"  K (Hutch++) : {K}")
    print(f"  N (steps)   : {N}\n")

    results = {m: {"dlogp":[], "time":[], "nfe":[], "steps":[]} for m in methods}
    for m in methods:
        if args.verbose:
            print(f"  Running {m}…")
        out = METHOD_BATCH_FNS[m](
            x0_b, n_steps=N, K=K,
            rtol=args.dopri_rtol, atol=args.dopri_atol)
        for key in ("dlogp", "time", "nfe", "steps"):
            results[m][key] = list(out[key])
        if args.verbose:
            dl = np.array(results[m]["dlogp"])
            t  = np.array(results[m]["time"])
            print(f"    {m:10s}  Δlogp={dl.mean():+.4f}±{dl.std():.4f}  "
                  f"t/pt={t.mean():.3f}s")

    os.makedirs(out_dir, exist_ok=True)
    flat = {}
    for m in methods:
        for key in ("dlogp", "time", "nfe", "steps"):
            flat[f"{m}_{key}"] = np.array(results[m][key])
    np.savez(os.path.join(out_dir, "exp2_results.npz"),
             methods=np.array(methods), x0_bench=x0_b,
             hutch_k=K, n_steps=N, **flat)

    ref_vals = np.array(results["ref"]["dlogp"]) if "ref" in results else None
    print("\n" + "-"*72)
    print(f"  {'Method':<26} {'Δlogp mean':>12} {'Δlogp std':>10} "
          f"{'Time(s)':>9} {'NFE':>7}")
    print("-"*72)
    for m in methods:
        dl = np.array(results[m]["dlogp"])
        t  = np.array(results[m]["time"])
        nf = np.array(results[m]["nfe"])
        print(f"  {METHOD_LABELS[m]:<26} {dl.mean():+12.4f} {dl.std():10.4f} "
              f"{t.mean():9.3f} {int(nf.mean()):7d}")
    if ref_vals is not None:
        print("\n  -- |error| vs Exact Jacobian reference --")
        for m in methods:
            if m == "ref": continue
            err = np.abs(np.array(results[m]["dlogp"]) - ref_vals)
            print(f"  {METHOD_LABELS[m]:<26}  mean={err.mean():.4e}  std={err.std():.4e}")
    print("-"*72)

    csv_path = os.path.join(out_dir, "exp2_summary.csv")
    with open(csv_path, "w") as f:
        header = "method,dlogp_mean,dlogp_std,time_mean,nfe_mean"
        if ref_vals is not None:
            header += ",abs_error_mean,abs_error_std"
        f.write(header + "\n")
        for m in methods:
            dl = np.array(results[m]["dlogp"])
            t  = np.array(results[m]["time"])
            nf = np.array(results[m]["nfe"])
            row = f"{m},{dl.mean():.6f},{dl.std():.6f},{t.mean():.4f},{int(nf.mean())}"
            if ref_vals is not None and m != "ref":
                err = np.abs(dl - ref_vals)
                row += f",{err.mean():.6e},{err.std():.6e}"
            elif m == "ref":
                row += ",0,0"
            f.write(row + "\n")
    print(f"\n  Saved: {out_dir}/exp2_results.npz")
    print(f"  Saved: {csv_path}")
    return results


# ══════════════════════════════════════════════════════════════════════════════
#  Plotting
# ══════════════════════════════════════════════════════════════════════════════

def plot_exp1(results_e1, k_values, data_dim, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)
    Ks        = np.array(k_values)
    hutch_mse = np.array([results_e1[K]["hutch_mse"] for K in k_values])
    hpp_mse   = np.array([results_e1[K]["hpp_mse"]   for K in k_values])
    hutch_var = np.array([results_e1[K]["hutch_var"] for K in k_values])
    hpp_var   = np.array([results_e1[K]["hpp_var"]   for K in k_values])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(
        f"Exp 1: Trace Estimation  (D={data_dim}, CIFAR-10 Score Network Embedding)",
        fontsize=12, fontweight="bold")

    ax = axes[0]
    ax.loglog(Ks, hutch_mse, "o-",  color="tab:blue",   label="Hutchinson")
    ax.loglog(Ks, hpp_mse,   "s-",  color="tab:orange", label="Hutch++")
    ax.loglog(Ks, hutch_mse[0]*(Ks[0]/Ks),    "--", color="tab:blue",
              alpha=0.45, label="O(1/K)")
    ax.loglog(Ks, hutch_mse[0]*(Ks[0]/Ks)**2, ":",  color="tab:orange",
              alpha=0.45, label="O(1/K²)")
    ax.set_xlabel("K (number of probes)")
    ax.set_ylabel("MSE")
    ax.set_title("MSE vs K")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.loglog(Ks, hutch_var, "o-", color="tab:blue",   label="Hutchinson")
    ax.loglog(Ks, hpp_var,   "s-", color="tab:orange", label="Hutch++")
    ax.set_xlabel("K (number of probes)")
    ax.set_ylabel("Variance")
    ax.set_title("Variance vs K")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(fig_dir, "exp1_trace_estimation.pdf")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Figure: {path}")


def plot_exp2(results_e2, methods, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)
    ref_vals = np.array(results_e2["ref"]["dlogp"]) if "ref" in results_e2 else None
    non_ref  = [m for m in methods if m != "ref"]
    labels   = [METHOD_LABELS[m] for m in non_ref]
    # Fixed per-method colors (see METHOD_COLORS) instead of the positional
    # rcParams color cycle, so e.g. Euler is always tab:orange and never
    # collides with the tab:blue used for the reference/Hutchinson curve
    # in Exp 1's figure.
    colors        = [METHOD_COLORS[m] for m in methods]
    non_ref_colors = [METHOD_COLORS[m] for m in non_ref]

    # Only allocate the panels that will actually be drawn: the error-vs-ref
    # panel only exists when a "ref" run is present, so a run without it gets
    # a 2-panel figure instead of a 3-panel figure with a hidden/blank axis
    # (which previously left a large empty gap between the two real panels).
    n_panels = 3 if ref_vals is not None else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 4))
    axes = np.atleast_1d(axes)
    fig.suptitle("Exp 2: Integrator Comparison on CIFAR-10 Score Network",
                 fontsize=12, fontweight="bold")

    ax = axes[0]
    means = [np.mean(results_e2[m]["dlogp"]) for m in methods]
    stds  = [np.std( results_e2[m]["dlogp"]) for m in methods]
    x_pos = np.arange(len(methods))
    ax.bar(x_pos, means, yerr=stds, capsize=4, color=colors, alpha=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([METHOD_LABELS[m] for m in methods],
                       rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Δlog p")
    ax.set_title("Δlog p (mean ± std)")
    ax.grid(True, alpha=0.3, axis="y")

    next_idx = 1
    if ref_vals is not None:
        ax = axes[next_idx]
        errs  = [np.abs(np.array(results_e2[m]["dlogp"]) - ref_vals).mean()
                 for m in non_ref]
        x_pos2 = np.arange(len(non_ref))
        ax.bar(x_pos2, errs, color=non_ref_colors, alpha=0.8)
        ax.set_xticks(x_pos2)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
        ax.set_yscale("log")
        ax.set_ylabel("|Δlog p error|")
        ax.set_title("|Error| vs Exact Jacobian Ref")
        ax.grid(True, alpha=0.3, axis="y")
        next_idx += 1

    ax = axes[next_idx]
    times = [np.mean(results_e2[m]["time"]) for m in methods]
    ax.bar(x_pos, times, color=colors, alpha=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([METHOD_LABELS[m] for m in methods],
                       rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Wall time (s / sample)")
    ax.set_title("Wall Time per Sample")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    path = os.path.join(fig_dir, "exp2_integrator_comparison.pdf")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Figure: {path}")


def plot_data(x_test, mu, std, img_channels, img_size, fig_dir, n_show=16):
    """
    CIFAR ADAPTATION: shows an actual grid of denormalised CIFAR-10 test
    images instead of the two-moons 2-D scatter plot.
    """
    os.makedirs(fig_dir, exist_ok=True)
    n_show = min(n_show, len(x_test))
    imgs = (x_test[:n_show] * std[None, :] + mu[None, :])
    imgs = np.clip(imgs, 0.0, 1.0)
    imgs = imgs.reshape(n_show, img_channels, img_size, img_size)

    ncols = 4
    nrows = int(np.ceil(n_show / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2, nrows * 2))
    axes = np.atleast_1d(axes).reshape(-1)
    for i, ax in enumerate(axes):
        if i < n_show:
            im = imgs[i]
            if img_channels == 1:
                ax.imshow(im[0], cmap="gray", vmin=0, vmax=1)
            else:
                ax.imshow(np.transpose(im, (1, 2, 0)))
        ax.axis("off")
    fig.suptitle("CIFAR-10 Test Set Samples (denormalised)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(fig_dir, "cifar10_data.pdf")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Figure: {path}")


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()

    global JVP_CHUNK
    JVP_CHUNK = args.jvp_chunk

    if args.smoke_test:
        args.n_bench        = 4
        args.n_traj_pts     = 3
        args.k_values       = [1, 2, 4, 8]
        args.n_repeats      = 5
        args.n_steps        = 10
        args.hutch_k        = 2
        args.methods        = ["euler", "dpm2"]
        args.exp1_data_dim  = 8
        args.exp1_n_train   = 200
        args.no_figures     = False
        args.verbose        = True
        print("[smoke_test]  n_bench=4 | K=[1,2,4,8] | D_emb=8 | train=200")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir  = os.path.join(script_dir, args.model_dir)
    out_dir    = os.path.join(script_dir, args.outdir) if args.outdir else model_dir
    fig_dir    = os.path.join(out_dir, "figures")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[setup]  device={device}  model_dir={model_dir}")
    print(f"[setup]  Exp-1 embedding data_dim={args.exp1_data_dim}  "
          f"k_values={args.k_values}")

    data_path = os.path.join(model_dir, "data_samples.npz")
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Data file not found: {data_path}\n"
            f"Run: python train_score_cifar10.py --outdir {model_dir}")
    data         = np.load(data_path)
    x_test       = data["x_test"].astype(np.float32)
    mu           = data["mu"].astype(np.float32)
    std          = data["std"].astype(np.float32)
    img_channels = int(data["img_channels"])
    img_size     = int(data["img_size"])
    data_dim     = x_test.shape[1]
    print(f"[data]   test set: {x_test.shape}  (C={img_channels}, H=W={img_size})")

    ckpt = os.path.join(model_dir, "score_net.pt")
    if not os.path.exists(ckpt):
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt}\n"
            f"Run: python train_score_cifar10.py --outdir {model_dir}")
    model = ScoreNet(data_dim=data_dim, img_channels=img_channels, img_size=img_size)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()
    set_globals(model, device)
    print(f"[model]  loaded {ckpt}")

    if not args.no_figures:
        plot_data(x_test, mu, std, img_channels, img_size, fig_dir)

    results_e1 = None
    if not args.skip_exp1:
        e1_dir     = os.path.join(out_dir, "experiment1_trace")
        results_e1 = experiment1_trace(args, x_test, e1_dir)
        if not args.no_figures:
            plot_exp1(results_e1, args.k_values, args.exp1_data_dim, fig_dir)

    results_e2 = None
    if not args.skip_exp2:
        e2_dir     = os.path.join(out_dir, "experiment2_integrators")
        results_e2 = experiment2_integrators(args, x_test, e2_dir)
        if not args.no_figures:
            plot_exp2(results_e2, args.methods, fig_dir)

    print(f"\n[done]  all results in {out_dir}")


if __name__ == "__main__":
    main()