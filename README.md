# Efficient Diffusion Likelihood Estimation

Benchmarking stochastic trace estimators (Hutchinson, Hutch++) and ODE
integrators (Euler, RK4, DPM-Solver++ 2/3, DOPRI5) for computing
log-likelihoods under a VP-SDE diffusion score model, on two datasets:

- **`two_moon/`** — a toy 2-D `make_moons` dataset, MLP score network. Fast,
  runs on CPU, useful for sanity-checking estimator behavior.
- **`cifar10/`** — CIFAR-10 (32×32×3), convolutional U-Net score network.
  Needs a GPU for training.

Each dataset is further split by the **probe vector distribution** used in
the trace estimators:

- **`gaussian_probe/`** — Hutchinson/Hutch++ probes drawn from `N(0, I)`
- **`rademacher_probe/`** — probes drawn from `{-1, +1}` (Rademacher)

Both probe variants share the same code structure and CLI; only the probe
sampling distribution differs.

## Repository structure

```
efficient-diffusion-likelihood/
├── cifar10/
│   ├── gaussian_probe/
│   │   ├── cifar-download.py       # one-off script to fetch/extract CIFAR-10
│   │   ├── train_score.py          # trains the U-Net score network
│   │   ├── experiment.py           # runs Experiment 1 + Experiment 2
│   │   └── results_cifar10/        # created by the scripts (see below)
│   └── rademacher_probe/           # same layout as gaussian_probe/
├── two_moon/
│   ├── gaussian_probe/
│   │   ├── train_score.py          # trains the MLP score network
│   │   ├── experiment.py           # runs Experiment 1 + Experiment 2
│   │   └── results_twomoons/       # created by the scripts (see below)
│   └── rademacher_probe/           # same layout as gaussian_probe/
└── README.md
```

`cifar10/` and `two_moon/` differ only in the score network architecture
(conv U-Net vs. MLP) and the input dimensionality; the estimator and
integrator code (VP-SDE schedule, Hutchinson/Hutch++, Euler/RK4/DPM-Solver++
2-3/DOPRI5, and the two experiments below) is otherwise the same.

## Setup

```bash
pip install torch torchvision numpy scipy matplotlib
```

CIFAR-10 needs a GPU for a full training run (~a few hours for 200 epochs
at `base_ch=64`); two-moons trains on CPU in under 5 minutes.

## Usage

Each `<dataset>/<probe>/` directory is self-contained: run `train_score.py`
first, then `experiment.py` from inside that directory.

### 1. Train the score network

**CIFAR-10:**
```bash
cd cifar10/gaussian_probe   # or rademacher_probe
python cifar-download.py    # downloads/extracts CIFAR-10 once, if not already present
python train_score.py --outdir results_cifar10 --epochs 200 --n_samples 45000
```
Use `--grayscale` to train on 1-channel images (D=1024) instead of RGB
(D=3072) — much cheaper for the exact-Jacobian parts of Experiment 1.

**Two-moons:**
```bash
cd two_moon/gaussian_probe   # or rademacher_probe
python train_score.py --outdir results_twomoons
```

Both scripts save to `--outdir`:
- `score_net.pt` — trained model weights
- `training_history.npz` — training loss per epoch
- `data_samples.npz` — the train/test data used, plus normalization stats
  (`mu`, `std`) so downstream scripts can invert it back to data space

### 2. Run the experiments

```bash
python experiment.py --model_dir results_cifar10      # or results_twomoons
```

This runs two experiments and (unless `--no_figures`) saves plots to
`<model_dir>/figures/`:

- **Experiment 1 — trace-estimator scaling** (`experiment1_trace/`): sweeps
  the number of probe vectors `K` and compares Hutchinson vs. Hutch++
  MSE/variance against an exact-Jacobian reference trace, on a small
  side model trained at a tractable embedding dimension (`--exp1_data_dim`,
  default 128 for CIFAR-10). For CIFAR-10 this is a *random projection down*
  from the full 3072/1024-D image space; for two-moons it's a projection
  *up* from the native 2-D space, since the raw data is too low-dimensional
  on its own.
- **Experiment 2 — integrator comparison** (`experiment2_integrators/`):
  benchmarks Euler / RK4 / DPM-Solver++ (2nd & 3rd order) / DOPRI5 for
  integrating the instantaneous change-of-variables (log-density) term
  along the probability-flow ODE, using a fixed Hutch++ trace estimator
  (`--hutch_k`, default 16) at the *actual* full-resolution model. The
  exact-Jacobian reference (`ref`) is excluded by default at full CIFAR-10
  resolution (too slow to loop through `solve_ivp`'s adaptive stepper) but
  can be requested explicitly via `--methods ref ...`.

Useful flags: `--k_values` (K sweep for Exp 1), `--methods` (integrators for
Exp 2), `--n_repeats` / `--n_bench` (sample counts), `--jvp_chunk` (lower if
you hit CUDA OOM on CIFAR-10), `--skip_exp1` / `--skip_exp2`, `--smoke_test`
(tiny config to sanity-check the pipeline runs end to end).

## Outputs

For a given `results_*/` directory:

```
results_*/
├── data_samples.npz
├── score_net.pt
├── training_history.npz
├── experiment1_trace/       # raw CSV/results from the K-sweep
├── experiment2_integrators/ # raw CSV/results from the integrator comparison
└── figures/                 # plots generated from both experiments
```
