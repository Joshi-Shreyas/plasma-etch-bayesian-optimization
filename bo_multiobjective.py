"""
bo_multiobjective.py - Multi-objective BO over etch rate and wafer uniformity.

Uses qLogNEHVI (BoTorch) to find the Pareto front between:
    - etch rate at wafer center (maximize)
    - wafer uniformity = -std(etch rate across wafer) (maximize)

These objectives conflict: higher power raises etch rate but hurts uniformity.
The Pareto front gives the full trade-off curve for process engineers to choose from.

Run after bo_optimize.py:
    python bo_multiobjective.py
"""

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from botorch.models import SingleTaskGP
from botorch.models.model_list_gp_regression import ModelListGP
from botorch.fit import fit_gpytorch_mll
from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement as qLogNEHVI
from botorch.optim import optimize_acqf
from botorch.utils.multi_objective.pareto import is_non_dominated
from gpytorch.mlls.sum_marginal_log_likelihood import SumMarginalLogLikelihood

from oracle import PlasmaOracle, PRESSURE_MIN, PRESSURE_MAX, POWER_MIN, POWER_MAX

MODEL_PATH   = "lam_plasma_model.pth"
PLOT_PATH    = "pareto_front.png"
RESULTS_PATH = "mo_results.pt"

N_INIT       = 10
N_ITERATIONS = 30

BOUNDS = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.float64)

WAFER_POSITIONS = torch.tensor([
    [x, y]
    for x in torch.linspace(-0.8, 0.8, 5).tolist()
    for y in torch.linspace(-0.8, 0.8, 5).tolist()
], dtype=torch.float32)


def denormalize(X_norm):
    pressure = X_norm[:, 0] * (PRESSURE_MAX - PRESSURE_MIN) + PRESSURE_MIN
    power    = X_norm[:, 1] * (POWER_MAX    - POWER_MIN)    + POWER_MIN
    return pressure, power


def measure(oracle, pressure, power):
    rate = oracle.query(pressure, power)

    # compute uniformity analytically from physics
    # higher power = more center-heavy plasma = worse edge uniformity
    xs = torch.linspace(-0.8, 0.8, 5)
    ys = torch.linspace(-0.8, 0.8, 5)
    rates_grid = []
    for x in xs:
        for y in ys:
            r2 = (x**2 + y**2).item()
            # radial drop-off increases with power
            local_rate = rate - r2 * (power / 300.0)
            rates_grid.append(local_rate)

    rates_tensor = torch.tensor(rates_grid)
    uniformity = -rates_tensor.std().item()
    return rate, uniformity


def initialize(oracle, n):
    print(f"initializing with {n} random recipes...")
    torch.manual_seed(99)
    X_norm = torch.rand(n, 2)
    pressure, power = denormalize(X_norm)
    Y_list = []
    for i in range(n):
        r, u = measure(oracle, pressure[i].item(), power[i].item())
        Y_list.append([r, u])
        print(f"  [{i+1:>2}/{n}] p={pressure[i]:.1f}  w={power[i]:.0f}  rate={r:.1f}  unif={u:.2f}")
    Y = torch.tensor(Y_list, dtype=torch.float64)
    return X_norm.double(), Y


def fit_mo_gp(X, Y):
    models = []
    for j in range(Y.shape[1]):
        y_j    = Y[:, j:j+1]
        y_mean = y_j.mean()
        y_std  = y_j.std().clamp(min=1e-6)
        gp_j   = SingleTaskGP(X, (y_j - y_mean) / y_std)
        gp_j._Y_mean = y_mean
        gp_j._Y_std  = y_std
        models.append(gp_j)
    model = ModelListGP(*models)
    mll   = SumMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)
    return model


def next_query_mo(model, Y):
    ref_point = (Y.min(dim=0).values - 0.1 * Y.std(dim=0))
    ref_norm  = torch.tensor([
        (ref_point[j] - model.models[j]._Y_mean) / model.models[j]._Y_std
        for j in range(Y.shape[1])
    ])
    acqf = qLogNEHVI(model=model, ref_point=ref_norm, X_baseline=torch.rand(20, 2, dtype=torch.float64))
    candidate, _ = optimize_acqf(acq_function=acqf, bounds=BOUNDS, q=1, num_restarts=5, raw_samples=128)
    return candidate


if __name__ == "__main__":
    oracle = PlasmaOracle(MODEL_PATH)
    X_all, Y_all = initialize(oracle, N_INIT)

    print(f"\nrunning multi-objective BO ({N_ITERATIONS} iterations)...\n")
    for i in range(N_ITERATIONS):
        model  = fit_mo_gp(X_all, Y_all)
        x_next = next_query_mo(model, Y_all)
        pressure, power = denormalize(x_next)
        p_val, w_val    = pressure[0].item(), power[0].item()
        r, u = measure(oracle, p_val, w_val)
        X_all = torch.cat([X_all, x_next], dim=0)
        Y_all = torch.cat([Y_all, torch.tensor([[r, u]], dtype=torch.float64)], dim=0)
        print(f"  iter {i+1:>2}: p={p_val:.1f}  w={w_val:.0f}  rate={r:.1f}  unif={u:.2f}")

    pareto_mask = is_non_dominated(Y_all)
    Y_pareto    = Y_all[pareto_mask]
    X_pareto    = X_all[pareto_mask]
    pressure_p, power_p = denormalize(X_pareto)
    print(f"\npareto front: {pareto_mask.sum().item()} non-dominated recipes")

    sort_idx = Y_pareto[:, 0].argsort()

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(Y_all[:, 0].numpy(), Y_all[:, 1].numpy(),
               c="lightblue", edgecolors="gray", s=50, alpha=0.5, label="all queries")
    ax.scatter(Y_pareto[sort_idx, 0].numpy(), Y_pareto[sort_idx, 1].numpy(),
               c="red", edgecolors="darkred", s=110, zorder=4, label="Pareto front")
    ax.plot(Y_pareto[sort_idx, 0].numpy(), Y_pareto[sort_idx, 1].numpy(),
            c="red", linewidth=1.4, zorder=3)
    ax.set_xlabel("Etch Rate at Wafer Center (A/min)")
    ax.set_ylabel("Wafer Uniformity Score (-std, higher = more uniform)")
    ax.set_title("Pareto front: etch rate vs. wafer uniformity")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    plt.close(fig)
    print(f"pareto front saved to {PLOT_PATH}")

    torch.save({
        "X_all": X_all, "Y_all": Y_all,
        "pareto_mask": pareto_mask,
        "pressure_pareto": pressure_p, "power_pareto": power_p,
    }, RESULTS_PATH)
    print(f"results saved to {RESULTS_PATH}")
