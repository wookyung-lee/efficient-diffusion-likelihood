#!/usr/bin/env python3
""" 
Reads exp1_summary.csv and plots:
  - MSE vs K
  - Variance vs K
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(SCRIPT_DIR, "exp1_summary.csv")
DEFAULT_OUT = os.path.join(SCRIPT_DIR, "exp1_trace_estimation.pdf")


def parse_args():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument(
        "--csv",
        type=str,
        default=DEFAULT_CSV,
        help="Path to exp1_summary.csv",
    )
    p.add_argument(
        "--out",
        type=str,
        default=DEFAULT_OUT,
        help="Output PDF file",
    )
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

    K = np.array([int(r["K"]) for r in rows])

    hutch_mse = np.array([float(r["hutchinson_mse"]) for r in rows])
    hpp_mse   = np.array([float(r["hutchpp_mse"]) for r in rows])

    hutch_var = np.array([float(r["hutchinson_var"]) for r in rows])
    hpp_var   = np.array([float(r["hutchpp_var"]) for r in rows])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle(
        "Exp 1: Trace Estimation",
        fontsize=12,
        fontweight="bold",
    )

    # MSE
    ax = axes[0]
    ax.loglog(K, hutch_mse, "o-", color="tab:blue", label="Hutchinson")
    ax.loglog(K, hpp_mse, "s-", color="tab:orange", label="Hutch++")

    ax.loglog(
        K,
        hutch_mse[0] * (K[0] / K),
        "--",
        color="tab:blue",
        alpha=0.4,
        label=r"$O(1/K)$",
    )

    ax.loglog(
        K,
        hutch_mse[0] * (K[0] / K) ** 2,
        ":",
        color="tab:orange",
        alpha=0.4,
        label=r"$O(1/K^2)$",
    )

    ax.set_xlabel("K (number of probes)")
    ax.set_ylabel("MSE")
    ax.set_title("MSE vs K")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Variance
    ax = axes[1]
    ax.loglog(K, hutch_var, "o-", color="tab:blue", label="Hutchinson")
    ax.loglog(K, hpp_var, "s-", color="tab:orange", label="Hutch++")

    ax.set_xlabel("K (number of probes)")
    ax.set_ylabel("Variance")
    ax.set_title("Variance vs K")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    plt.savefig(args.out, bbox_inches="tight", format="pdf")
    plt.close()

    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()