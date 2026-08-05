#!/usr/bin/env python3
"""  
Reads exp2_summary.csv (produced by run_experiments_twomoons.py,
experiment2_integrators) and plots ONLY:
  - Subplot 1: Delta log p (mean +/- std) per method
  - Subplot 3: Wall time per sample per method
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHOD_LABELS = {
    "ref":    "Exact Jacobian (ref)",
    "euler":  "Euler",
    "rk4":    "RK4",
    "dpm2":   "DPM-Solver++ 2nd order",
    "dpm3":   "DPM-Solver++ 3rd order",
    "dopri5": "DOPRI5 adaptive",
}


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(SCRIPT_DIR, "exp2_summary.csv")
DEFAULT_OUT = os.path.join(SCRIPT_DIR, "exp2_integrator_comparison.pdf")

def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--csv", type=str, default=DEFAULT_CSV,
                   help="Path to exp2_summary.csv (defaults to a file of that name "
                        "next to this script)")
    p.add_argument("--out", type=str, default=DEFAULT_OUT,
                   help="Output figure path (defaults to exp2_integrator_comparison.pdf next to this script)")
    return p.parse_args()


def load_summary(path):
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows


def main():
    args = parse_args()
    rows = load_summary(args.csv)

    methods   = [r["method"] for r in rows]
    labels    = [METHOD_LABELS.get(m, m) for m in methods]
    dl_mean   = np.array([float(r["dlogp_mean"]) for r in rows])
    dl_std    = np.array([float(r["dlogp_std"])  for r in rows])
    time_mean = np.array([float(r["time_mean"])  for r in rows])

    x_pos  = np.arange(len(methods))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle("Exp 2: Integrator Comparison on Two-Moons Score Network",
                 fontsize=12, fontweight="bold")

    # Subplot 1 (original position 0): Delta log p mean +/- std
    ax = axes[0]
    ax.bar(x_pos, dl_mean, yerr=dl_std, capsize=4,
           color=colors[:len(methods)], alpha=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Delta log p")
    ax.set_title("Delta log p (mean +/- std)")
    ax.grid(True, alpha=0.3, axis="y")

    # Subplot 3 (original position 2): Wall time per sample
    ax = axes[1]
    ax.bar(x_pos, time_mean, color=colors[:len(methods)], alpha=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Wall time (s / sample)")
    ax.set_title("Wall Time per Sample")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    plt.savefig(args.out, bbox_inches="tight", format="pdf")
    plt.close()
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()