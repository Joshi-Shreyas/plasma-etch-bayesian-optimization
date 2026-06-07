"""
bo_optimize.py - Bayesian optimization for plasma etch recipe search.

Searches over 4D process parameter space: pressure, RF power, gas flow,
and temperature. Fits a Gaussian Process to observed etch rates and uses
Log Expected Improvement to decide where to sample next. Compares
convergence against random search and DOE baselines.

Usage: python bo_optimize.py
"""

import torch
import numpy as np
import itertools
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_mll
from botorch.acquisition import LogExpectedImprovement
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood

from oracle import (PlasmaOracle,
                    PRESSURE_MIN, PRESSURE_MAX,
                    POWER_MIN,    POWER_MAX,
                    FLOW_MIN,     FLOW_MAX,
                    TEMP_MIN,     TEMP_MAX)


N_INIT           = 15
N_ITERATIONS     = 50
TARGET_ETCH_RATE = 900.0
MODEL_PATH       = "lam_plasma_model.pth"
RESULTS_PATH     = "bo_results.pt"
PLOT_PATH        = "convergence_plot.png"

BOUNDS = torch.tensor([[0.0, 0.0, 0.0, 0.0],
                       [1.0, 1.0, 1.0, 1.0]])


def denormalize(X_norm):
    pressure = X_norm[:, 0] * (PRESSURE_MAX - PRESSURE_MIN) + PRESSURE_MIN
    power    = X_norm[:, 1] * (POWER_MAX    - POWER_MIN)    + POWER_MIN
    flow     = X_norm[:, 2] * (FLOW_MAX     - FLOW_MIN)     + FLOW_MIN
    temp     = X_norm[:, 3] * (TEMP_MAX     - TEMP_MIN)     + TEMP_MIN
    return pressure, power, flow, temp


def score(rate):
    return -abs(rate - TARGET_ETCH_RATE)


def initialize(oracle, n, seed=42):
    print(f"initializing with {n} random recipes...")
    torch.manual_seed(seed)
    X_norm = torch.rand(n, 4)
    pressure, power, flow, temp = denormalize(X_norm)

    scores_list = []
    rates_list  = []
    for i in range(n):
        rate = oracle.query(pressure[i].item(), power[i].item(),
                            flow[i].item(), temp[i].item())
        rates_list.append(rate)
        scores_list.append(score(rate))
        print(f"  [{i+1:>2}/{n}] p={pressure[i]:.1f}  w={power[i]:.0f}  "
              f"f={flow[i]:.1f}  t={temp[i]:.1f}  -> {rate:.1f} A/min")

    Y = torch.tensor(scores_list, dtype=torch.float64).unsqueeze(-1)
    return X_norm.double(), Y, rates_list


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


def next_query(gp, best_score):
    best_norm = (best_score - gp._Y_mean) / gp._Y_std
    acqf = LogExpectedImprovement(model=gp, best_f=best_norm)
    candidate, _ = optimize_acqf(
        acq_function=acqf,
        bounds=BOUNDS,
        q=1,
        num_restarts=10,
        raw_samples=256,
    )
    return candidate


def run_bo(oracle, seed=42):
    X_all, Y_all, rates_list = initialize(oracle, N_INIT, seed=seed)

    best_score_history = [Y_all.max().item()]
    best_rate_history  = [min(rates_list, key=lambda r: abs(r - TARGET_ETCH_RATE))]

    print(f"\nbest after init: {best_rate_history[-1]:.1f} A/min  "
          f"({abs(best_rate_history[-1] - TARGET_ETCH_RATE):.2f} from target)")
    print(f"starting BO ({N_ITERATIONS} iterations)...\n")

    for i in range(N_ITERATIONS):
        gp = fit_gp(X_all, Y_all)

        best_so_far = Y_all.max().item()
        x_next = next_query(gp, best_so_far)

        pressure, power, flow, temp = denormalize(x_next)
        p_val = pressure[0].item()
        w_val = power[0].item()
        f_val = flow[0].item()
        t_val = temp[0].item()

        rate = oracle.query(p_val, w_val, f_val, t_val)
        s    = score(rate)
        dev  = abs(rate - TARGET_ETCH_RATE)

        X_all = torch.cat([X_all, x_next.double()], dim=0)
        Y_all = torch.cat([Y_all, torch.tensor([[s]], dtype=torch.float64)], dim=0)

        new_best_score = Y_all.max().item()
        best_score_history.append(new_best_score)

        prev_best_rate = best_rate_history[-1]
        if dev < abs(prev_best_rate - TARGET_ETCH_RATE):
            best_rate_history.append(rate)
            tag = "  *"
        else:
            best_rate_history.append(prev_best_rate)
            tag = ""

        print(f"  iter {i+1:>2}: p={p_val:.1f}  w={w_val:.0f}  "
              f"f={f_val:.1f}  t={t_val:.1f}  "
              f"-> {rate:.1f} A/min  ({dev:.2f} from target){tag}")

    best_idx = Y_all.argmax().item()
    best_p, best_w, best_f, best_t = denormalize(X_all[best_idx].unsqueeze(0))
    best_rate = best_rate_history[-1]
    print(f"\nbest recipe found:")
    print(f"  pressure : {best_p[0].item():.1f} mTorr")
    print(f"  power    : {best_w[0].item():.0f} W")
    print(f"  gas flow : {best_f[0].item():.1f} sccm")
    print(f"  temp     : {best_t[0].item():.1f} C")
    print(f"  etch rate: {best_rate:.1f} A/min  ({abs(best_rate - TARGET_ETCH_RATE):.2f} from target)")
    print(f"  queries  : {oracle.query_count}")

    return X_all, Y_all, best_rate_history


def run_random_baseline(oracle, n_queries, seed=0):
    torch.manual_seed(seed)
    X_rand = torch.rand(n_queries, 4)
    pressure, power, flow, temp = denormalize(X_rand)

    best_rate_history = []
    best_dev  = float("inf")
    best_rate = None

    for i in range(n_queries):
        rate = oracle.query(pressure[i].item(), power[i].item(),
                            flow[i].item(), temp[i].item())
        dev  = abs(rate - TARGET_ETCH_RATE)
        if dev < best_dev:
            best_dev  = dev
            best_rate = rate
        best_rate_history.append(best_rate)

    return best_rate_history


def run_doe_baseline(oracle, levels=3):
    """
    3-level full factorial DOE: low/mid/high for each of 4 parameters.
    3^4 = 81 total experiments — what process engineers actually use.
    """
    level_vals = torch.linspace(0, 1, levels).tolist()
    grid = list(itertools.product(level_vals, level_vals,
                                  level_vals, level_vals))

    X_doe = torch.tensor(grid)
    pressure, power, flow, temp = denormalize(X_doe)

    best_rate_history = []
    best_dev  = float("inf")
    best_rate = None

    print(f"running DOE baseline ({len(grid)} experiments)...")
    for i in range(len(grid)):
        rate = oracle.query(pressure[i].item(), power[i].item(),
                            flow[i].item(), temp[i].item())
        dev  = abs(rate - TARGET_ETCH_RATE)
        if dev < best_dev:
            best_dev  = dev
            best_rate = rate
        best_rate_history.append(best_rate)

    print(f"DOE best: {best_rate:.1f} A/min  ({best_dev:.2f} from target)")
    return best_rate_history


def run_multi_seed(n_seeds=10):
    print(f"\nrunning {n_seeds}-seed evaluation...\n")

    bo_deviations     = []
    random_deviations = []

    for seed in range(n_seeds):
        print(f"seed {seed+1}/{n_seeds}")
        oracle        = PlasmaOracle(MODEL_PATH)
        _, _, bo_hist = run_bo(oracle, seed=seed)
        bo_dev        = [abs(r - TARGET_ETCH_RATE) for r in bo_hist]
        bo_deviations.append(bo_dev)

        rand_oracle  = PlasmaOracle(MODEL_PATH)
        rand_hist    = run_random_baseline(rand_oracle, N_INIT + N_ITERATIONS, seed=seed)
        rand_dev     = [abs(r - TARGET_ETCH_RATE) for r in rand_hist]
        random_deviations.append(rand_dev)

    bo_arr    = np.array(bo_deviations)
    rand_arr  = np.array(random_deviations)

    bo_mean   = bo_arr.mean(axis=0)
    bo_std    = bo_arr.std(axis=0)
    rand_mean = rand_arr.mean(axis=0)
    rand_std  = rand_arr.std(axis=0)

    return bo_mean, bo_std, rand_mean, rand_std


def plot_convergence(bo_rate_history, random_rate_history,
                     bo_mean=None, bo_std=None,
                     rand_mean=None, rand_std=None,
                     doe_rate_history=None):

    bo_dev     = [abs(r - TARGET_ETCH_RATE) for r in bo_rate_history]
    random_dev = [abs(r - TARGET_ETCH_RATE) for r in random_rate_history]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # left: single run
    ax = axes[0]
    ax.plot(range(1, len(bo_dev) + 1), bo_dev,
            color="#0ea5e9", linewidth=2.0, marker="o", markersize=4,
            label="Bayesian Optimization (GP + LogEI)")
    ax.plot(range(1, len(random_dev) + 1), random_dev,
            color="#f97316", linewidth=2.0, linestyle="--", marker="s", markersize=4,
            label="Random Search")


    ax.axvline(x=N_INIT, color="gray", linestyle=":", linewidth=1.0, alpha=0.6)
    ax.axhline(y=0, color="green", linestyle="-", linewidth=1.0, alpha=0.4,
               label=f"Target ({TARGET_ETCH_RATE:.0f} A/min)")
    ax.set_xlabel("Oracle Queries")
    ax.set_ylabel(f"Deviation from Target ({TARGET_ETCH_RATE:.0f} A/min)")
    ax.set_title("Single run convergence")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # right: multi-seed mean +/- std
    if bo_mean is not None:
        ax = axes[1]
        min_len   = min(len(bo_mean), len(rand_mean))
        x         = range(1, min_len + 1)
        bo_mean   = bo_mean[:min_len]
        bo_std    = bo_std[:min_len]
        rand_mean = rand_mean[:min_len]
        rand_std  = rand_std[:min_len]

        ax.plot(x, bo_mean, color="#0ea5e9", linewidth=2.0, label="BO mean")
        ax.fill_between(x, bo_mean - bo_std, bo_mean + bo_std,
                        alpha=0.2, color="#0ea5e9")
        ax.plot(x, rand_mean, color="#f97316", linewidth=2.0,
                linestyle="--", label="Random mean")
        ax.fill_between(x, rand_mean - rand_std, rand_mean + rand_std,
                        alpha=0.2, color="#f97316")
        ax.axhline(y=0, color="green", linestyle="-", linewidth=1.0, alpha=0.4)
        ax.axvline(x=N_INIT, color="gray", linestyle=":", linewidth=1.0, alpha=0.6)
        ax.set_xlabel("Oracle Queries")
        ax.set_ylabel(f"Deviation from Target ({TARGET_ETCH_RATE:.0f} A/min)")
        ax.set_title(f"Mean ± std over 10 random seeds")
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    fig.suptitle("BO vs Random Search — 4D Plasma Etch Recipe Optimization",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    plt.close(fig)
    print(f"convergence plot saved to {PLOT_PATH}")


def save_results(X_all, Y_all, bo_rate_history, random_rate_history,
                 bo_mean=None, bo_std=None, rand_mean=None, rand_std=None,
                 doe_rate_history=None):
    torch.save({
        "X_all"              : X_all,
        "Y_all"              : Y_all,
        "bo_rate_history"    : bo_rate_history,
        "random_rate_history": random_rate_history,
        "doe_rate_history"   : doe_rate_history,
        "target_etch_rate"   : TARGET_ETCH_RATE,
        "n_init"             : N_INIT,
        "n_iterations"       : N_ITERATIONS,
        "bo_mean"            : bo_mean,
        "bo_std"             : bo_std,
        "rand_mean"          : rand_mean,
        "rand_std"           : rand_std,
    }, RESULTS_PATH)
    print(f"results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    oracle = PlasmaOracle(MODEL_PATH)

    X_all, Y_all, bo_rate_history = run_bo(oracle, seed=42)

    print("\nrunning random search baseline...")
    random_oracle       = PlasmaOracle(MODEL_PATH)
    random_rate_history = run_random_baseline(random_oracle,
                                              N_INIT + N_ITERATIONS, seed=0)

    print("\nrunning DOE baseline...")
    doe_oracle       = PlasmaOracle(MODEL_PATH)
    doe_rate_history = run_doe_baseline(doe_oracle, levels=3)

    bo_mean, bo_std, rand_mean, rand_std = run_multi_seed(n_seeds=10)

    plot_convergence(bo_rate_history, random_rate_history,
                     bo_mean, bo_std, rand_mean, rand_std,
                     doe_rate_history)
    save_results(X_all, Y_all, bo_rate_history, random_rate_history,
                 bo_mean, bo_std, rand_mean, rand_std,
                 doe_rate_history)

    bo_dev     = abs(bo_rate_history[-1] - TARGET_ETCH_RATE)
    random_dev = abs(random_rate_history[-1] - TARGET_ETCH_RATE)
    doe_dev    = abs(doe_rate_history[-1] - TARGET_ETCH_RATE)

    print(f"\nsingle run:")
    print(f"  BO closest    : {bo_rate_history[-1]:.1f} A/min  ({bo_dev:.2f} from target)")
    print(f"  random closest: {random_rate_history[-1]:.1f} A/min  ({random_dev:.2f} from target)")
    print(f"  DOE closest   : {doe_rate_history[-1]:.1f} A/min  ({doe_dev:.2f} from target)")
    print(f"\nmulti-seed (10 runs):")
    print(f"  BO final mean deviation    : {bo_mean[-1]:.2f} +/- {bo_std[-1]:.2f} A/min")
    print(f"  random final mean deviation: {rand_mean[-1]:.2f} +/- {rand_std[-1]:.2f} A/min")
