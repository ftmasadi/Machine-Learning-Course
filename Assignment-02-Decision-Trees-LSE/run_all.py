"""Reproduces every number and figure of Part B4 (house prices, three ways).

Usage (from anywhere):  python run_all.py
Outputs go to ./results/ next to this script.
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.regression import (  # noqa: E402
    STOP_DIVERGED, STOP_EPS, STOP_NMAX, batch_gd, cost, design_matrix,
    incremental_gd, normal_equation, standardize, unscale_theta,
)

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

EPS = 0.01
N_MAX = 10_000
SEEDS = list(range(20))      # recorded seeds 0..19

# House-price table from the lecture
AREA = np.array([2104, 1600, 2400, 1416, 3000], dtype=float)
BEDS = np.array([3, 3, 3, 2, 4], dtype=float)
PRICE = np.array([400, 330, 369, 232, 540], dtype=float)   # $1000s
FEAT = np.column_stack([AREA, BEDS])
y = PRICE

np.seterr(over="ignore", invalid="ignore")   # divergence is detected by condition (iii)


def summarize(values):
    """Mean, sample std (ddof=1), min, max, median, IQR (NumPy linear percentiles)."""
    a = np.array(values, dtype=float)
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    return dict(mean=a.mean(), std=a.std(ddof=1) if len(a) > 1 else 0.0,
                min=a.min(), max=a.max(), median=med, iqr=q3 - q1)


# ------------------------------------------------------------------ 1. normal equation
X_raw = design_matrix(FEAT)
theta_ne = normal_equation(X_raw, y)
J_star = cost(X_raw, y, theta_ne)
print("=== 1. Normal equation (raw features) ===")
print("theta* =", np.round(theta_ne, 4), "  J* =", round(J_star, 4))
# cross-check only (not used for reported results)
assert np.allclose(theta_ne, np.linalg.lstsq(X_raw, y, rcond=None)[0])

# ------------------------------------------------------------------ 3. raw features
print("\n=== 3. Batch GD on RAW features, alpha = 1e-6 ===")
r = batch_gd(X_raw, y, 1e-6, J_star, EPS, N_MAX)
print(f"stopped by {r.reason} after {r.n_steps} iterations; "
      f"J start = {r.history[0]:.4g}, J last = {r.history[-1]:.4g}")
raw_result = r

# ------------------------------------------------------------------ 4. scaled features
Z, mu, sigma = standardize(FEAT)
X_s = design_matrix(Z)                       # column of ones is not scaled
theta_ne_s = normal_equation(X_s, y)
assert abs(cost(X_s, y, theta_ne_s) - J_star) < 1e-6        # same optimum J*
print("\n=== 4. Batch GD on SCALED features ===")
batch = {}
for a in (0.01, 0.05, 0.1):
    r = batch_gd(X_s, y, a, J_star, EPS, N_MAX)
    batch[a] = r
    print(f"alpha = {a:<5}: {r.n_steps:4d} iterations, stopped by {r.reason}, J last = {r.history[-1]:.4f}")

# ------------------------------------------------------------------ 5. incremental experiment
print(f"\n=== 5. Incremental GD on scaled features, {len(SEEDS)} seeds, Nmax = {N_MAX} epochs ===")
inc_rows, inc_results = [], {}
table_rows = []
for a in (0.01, 0.05):
    results = [incremental_gd(X_s, y, a, J_star, s, EPS, N_MAX) for s in SEEDS]
    inc_results[a] = results
    for s, r in zip(SEEDS, results):
        inc_rows.append((a, s, r.n_steps, r.reason, f"{r.history[-1]:.6f}"))
    ok = [r.n_steps for r in results if r.reason == STOP_EPS]
    n2 = sum(r.reason == STOP_NMAX for r in results)
    n3 = sum(r.reason == STOP_DIVERGED for r in results)
    S = summarize(ok) if ok else None
    table_rows.append((a, len(ok), n2, n3, S))
    msg = f"alpha = {a:<5}: (i) {len(ok)} runs, (ii) {n2} runs, (iii) {n3} runs"
    if S:
        msg += ("  | epochs: mean ± std = {mean:.1f} ± {std:.1f}, median = {median:.1f}, "
                "IQR = {iqr:.1f}, min = {min:.0f}, max = {max:.0f}").format(**S)
    print(msg)

with open(OUT / "b4_incremental_runs.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["alpha", "seed", "epochs", "stop_reason", "final_J"])
    w.writerows(inc_rows)
with open(OUT / "b4_incremental_summary.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["alpha", "runs_i", "runs_ii", "runs_iii", "mean", "std", "median", "iqr", "min", "max"])
    for a, n1, n2, n3, S in table_rows:
        vals = [f"{S[k]:.2f}" for k in ("mean", "std", "median", "iqr", "min", "max")] if S else [""] * 6
        w.writerow([a, n1, n2, n3] + vals)

# ------------------------------------------------------------------ 5b. diagnostic: noise floor of incremental GD
# Run a FIXED number of epochs (eps < 0 can never be met) and look at the gap J - J* during the
# last 1000 of 3000 epochs. With a fixed alpha, incremental GD keeps fluctuating around the optimum.
print("\n=== 5b. Noise floor of incremental GD (epochs 2001-3000, 20 seeds) ===")
floor_rows = []
for a in (0.01, 0.05):
    med_gap, frac_below = [], []
    for s in SEEDS:
        r = incremental_gd(X_s, y, a, J_star, s, eps=-1.0, n_max=3000)
        gap = r.history[-1000:] - J_star
        med_gap.append(np.median(gap))
        frac_below.append(np.mean(gap < EPS))
    floor_rows.append((a, np.mean(med_gap), np.mean(frac_below)))
    print(f"alpha = {a:<5}: mean over seeds of median (J - J*) = {np.mean(med_gap):.4f}, "
          f"fraction of epochs with J - J* < eps = {np.mean(frac_below):.4f}")
with open(OUT / "b4_noise_floor.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["alpha", "mean_of_median_gap", "fraction_epochs_below_eps"])
    for a, g, fr in floor_rows:
        w.writerow([a, f"{g:.6f}", f"{fr:.6f}"])

# ------------------------------------------------------------------ 6. compare theta (original units)
BATCH_ALPHA, INC_ALPHA, INC_SEED = 0.1, 0.05, 0
theta_batch = unscale_theta(batch[BATCH_ALPHA].theta, mu, sigma)
theta_inc = unscale_theta(inc_results[INC_ALPHA][INC_SEED].theta, mu, sigma)
print("\n=== 6. theta in ORIGINAL units ===")
print(f"{'method':<34}{'theta0':>10}{'theta1 (area)':>16}{'theta2 (beds)':>16}{'J':>10}")
for name, th in [("normal equation (raw)", theta_ne),
                 (f"batch GD, scaled, alpha={BATCH_ALPHA}", theta_batch),
                 (f"incremental GD, alpha={INC_ALPHA}, seed {INC_SEED}", theta_inc)]:
    print(f"{name:<34}{th[0]:>10.4f}{th[1]:>16.6f}{th[2]:>16.4f}{cost(X_raw, y, th):>10.4f}")
with open(OUT / "b4_theta_comparison.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["method", "theta0", "theta_area", "theta_bedrooms", "J"])
    for name, th in [("normal_equation", theta_ne), ("batch_gd", theta_batch), ("incremental_gd", theta_inc)]:
        w.writerow([name] + [f"{v:.6f}" for v in th] + [f"{cost(X_raw, y, th):.6f}"])

# ------------------------------------------------------------------ 7. prediction
x_new = np.array([1.0, 2000.0, 3.0])
print("\n=== 7. Predicted price for 2000 ft2, 3 bedrooms ($1000s) ===")
for name, th in [("normal equation", theta_ne), ("batch GD", theta_batch), ("incremental GD", theta_inc)]:
    print(f"{name:<18}{x_new @ th:.3f}")

# ------------------------------------------------------------------ figures
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Figure 1: batch GD, scaled features, J vs iteration (log axis). Deterministic: 1 run per alpha.
    plt.figure(figsize=(6, 4))
    for a, r in batch.items():
        plt.semilogy(range(len(r.history)), r.history, label=f"alpha = {a}")
    plt.axhline(J_star + EPS, color="gray", ls="--", lw=0.8, label="J* + eps")
    plt.xlabel("Iteration")
    plt.ylabel("J(theta)  (log scale)")
    plt.title("Batch GD, scaled features (1 deterministic run per alpha)")
    plt.legend()
    plt.grid(alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig(OUT / "fig_batch_scaled.png", dpi=150)
    plt.close()

    # Figure 2: incremental GD, J vs epoch for all seeds (log axis)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, a in zip(axes, (0.01, 0.05)):
        for r in inc_results[a]:
            ax.semilogy(range(len(r.history)), r.history, lw=0.7, alpha=0.7)
        ax.axhline(J_star + EPS, color="k", ls="--", lw=0.8)
        ax.set_title(f"alpha = {a} ({len(SEEDS)} runs, seeds 0-{SEEDS[-1]})")
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("J(theta)  (log scale)")
    plt.tight_layout()
    plt.savefig(OUT / "fig_incremental_scaled.png", dpi=150)
    plt.close()
    print(f"\nFigures saved in {OUT}")
except ImportError:
    print("\nmatplotlib not installed: figures skipped (pip install matplotlib)")
