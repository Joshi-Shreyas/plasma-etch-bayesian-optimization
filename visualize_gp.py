"""
visualize_gp.py - Plot GP mean and uncertainty after BO completes.

Loads bo_results.pt, refits the GP on all observations, and generates
a side-by-side heatmap of predicted deviation from target and model
uncertainty across the (pressure, power) parameter space.

Run after bo_optimize.py:
    python visualize_gp.py
"""

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood

from oracle import PRESSURE_MIN, PRESSURE_MAX, POWER_MIN, POWER_MAX

RESULTS_PATH = "bo_results.pt"
PLOT_PATH    = "gp_belief_map.png"
GRID_SIZE    = 60


def fit_gp(X, Y):
    X = X.double()
    Y = Y.double()
    Y_mean = Y.mean()
    Y_std  = Y.std().clamp(min=1e-6)
    Y_norm = (Y - Y_mean) / Y_std
    gp  = SingleTaskGP(X, Y_norm)
    mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
    fit_gpytorch_mll(mll)
    gp._Y_mean = Y_mean
    gp._Y_std  = Y_std
    return gp


def denorm_axis(vals, lo, hi):
    return vals * (hi - lo) + lo


if __name__ == "__main__":
    data   = torch.load(RESULTS_PATH, weights_only=False)
    X_all  = data["X_all"]
    Y_all  = data["Y_all"]
    n_init = data["n_init"]
    target = data["target_etch_rate"]
    print(f"loaded {len(X_all)} observations, target={target:.0f} A/min")

    gp = fit_gp(X_all, Y_all)
    gp.eval()

    p_lin = torch.linspace(0, 1, GRID_SIZE)
    w_lin = torch.linspace(0, 1, GRID_SIZE)
    PP, WW = torch.meshgrid(p_lin, w_lin, indexing="ij")
    grid   = torch.stack([PP.flatten(), WW.flatten()], dim=1).double()

    with torch.no_grad():
        post       = gp.posterior(grid)
        score_mean = (post.mean.squeeze() * gp._Y_std + gp._Y_mean)
        score_std  = post.variance.sqrt().squeeze() * gp._Y_std

    # score = -abs(rate - target), so deviation = -score
    dev_mean = (-score_mean).reshape(GRID_SIZE, GRID_SIZE).numpy()
    dev_std  = score_std.reshape(GRID_SIZE, GRID_SIZE).numpy()

    p_axis = denorm_axis(torch.linspace(0, 1, GRID_SIZE), PRESSURE_MIN, PRESSURE_MAX).numpy()
    w_axis = denorm_axis(torch.linspace(0, 1, GRID_SIZE), POWER_MIN, POWER_MAX).numpy()

    X_p = denorm_axis(X_all[:, 0], PRESSURE_MIN, PRESSURE_MAX).numpy()
    X_w = denorm_axis(X_all[:, 1], POWER_MIN,    POWER_MAX).numpy()
    best_idx = Y_all.argmax().item()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    im = ax.contourf(p_axis, w_axis, dev_mean.T, levels=30, cmap="RdYlGn_r")
    plt.colorbar(im, ax=ax, label=f"Predicted deviation from {target:.0f} A/min (A/min)")
    ax.scatter(X_p[:n_init], X_w[:n_init], c="white", edgecolors="gray",
               s=55, zorder=4, label="init")
    colors = plt.cm.cool(np.linspace(0.2, 1.0, max(len(X_p) - n_init, 1)))
    ax.scatter(X_p[n_init:], X_w[n_init:], c=colors, edgecolors="white",
               s=70, zorder=4, label="BO queries")
    ax.scatter(X_p[best_idx], X_w[best_idx], c="red", marker="*",
               s=280, zorder=5, label="best")
    ax.set_xlabel("Pressure (mTorr)")
    ax.set_ylabel("RF Power (W)")
    ax.set_title(f"GP mean — deviation from {target:.0f} A/min target\n(green = on target)")
    ax.legend(fontsize=8)

    ax = axes[1]
    im2 = ax.contourf(p_axis, w_axis, dev_std.T, levels=30, cmap="YlOrRd")
    plt.colorbar(im2, ax=ax, label="GP uncertainty — std (A/min)")
    ax.scatter(X_p, X_w, c="white", edgecolors="gray", s=55, zorder=4)
    ax.scatter(X_p[best_idx], X_w[best_idx], c="red", marker="*", s=280, zorder=5)
    ax.set_xlabel("Pressure (mTorr)")
    ax.set_ylabel("RF Power (W)")
    ax.set_title("GP uncertainty\n(low = well explored)")

    fig.suptitle("GP beliefs after Bayesian optimization", fontsize=13)
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved to {PLOT_PATH}")
