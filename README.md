# Plasma Etch Bayesian Optimization

Bayesian Optimization for semiconductor plasma etch recipe design in a **4-dimensional process parameter space** (pressure, RF power, gas flow, temperature), built on top of the [plasma-surrogate](https://github.com/Joshi-Shreyas/plasma-surrogate) Digital Twin.

BO achieves **0.81 +/- 0.55 A/min mean deviation** from a 900 A/min target across 10 random seeds using 65 oracle queries vs. 1.41 A/min for 3-level full factorial DOE (81 experiments) and 7.19 +/- 4.13 A/min for random search.

---

## Key Results

| Method | Queries | Mean Deviation from Target |
|---|---|---|
| Bayesian Optimization (GP + LogEI) | 65 | 0.81 +/- 0.55 A/min |
| 3-Level Full Factorial DOE | 81 | 1.41 A/min |
| Random Search | 65 | 7.19 +/- 4.13 A/min |

---

## What This Does

Traditional recipe optimization in semiconductor manufacturing requires hundreds of physical wafer runs. This project applies Bayesian Optimization to find the optimal etch recipe in a 4D process parameter space using a physics-informed Digital Twin as the oracle.

```
Inputs:  pressure (mTorr), RF power (W), gas flow (sccm), temperature (C)
Output:  etch rate (A/min) + wafer uniformity
Goal:    hit 900 A/min target with minimal oracle queries
```

---

## Project Structure

```
plasma-etch-bayesian-optimization/
├── oracle.py               # Wraps plasma-surrogate as a black-box oracle
├── bo_optimize.py          # Main BO loop: GP + LogEI + multi-seed convergence
├── visualize_gp.py         # GP belief map: mean + uncertainty heatmaps
├── bo_multiobjective.py    # Multi-objective BO: etch rate + uniformity Pareto
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run single-objective BO (target tracking + DOE comparison + 10-seed validation)
python bo_optimize.py

# 3. Visualize GP beliefs
python visualize_gp.py

# 4. Run multi-objective BO (etch rate + uniformity Pareto front)
python bo_multiobjective.py
```

---

## Method

### Oracle
The PlasmaOracle wraps the trained 6-input MLP surrogate from [plasma-surrogate](https://github.com/Joshi-Shreyas/plasma-surrogate). Wafer position is fixed at center (x=0, y=0) and BO searches over the 4D process parameter space. The surrogate is trained on 5000 synthetically generated process conditions with a fixed seed for reproducibility.

### Gaussian Process Surrogate
A SingleTaskGP (BoTorch) with RBF kernel and automatic relevance determination is fit to all observations. Outputs are standardized to zero mean unit variance. All computations use float64 for numerical stability.

### Log Expected Improvement (LogEI)
LogEI is the numerically stable reformulation of Expected Improvement (Ament et al., NeurIPS 2023). It balances exploitation (go where mean is high) and exploration (go where uncertainty is high) automatically.

### Multi-Objective: qLogNEHVI
For joint optimization of etch rate and wafer uniformity, qLogNoisyExpectedHypervolumeImprovement (BoTorch) maximizes the hypervolume dominated by the Pareto front. The result is 23 non-dominated recipes representing the full rate-uniformity trade-off curve.

### Baselines
- **Random Search**: 65 uniform random queries
- **3-Level Full Factorial DOE**: all 3^4 = 81 combinations of low/mid/high values for each parameter

---

## Recipe Flexibility Finding

A key result: BO identifies multiple distinct optimal recipes across independent runs. For example:
- Seed 1 converges to: p=88.4 mTorr, w=1269 W, f=142.1 sccm, t=58.1 C -> 899.9 A/min
- Seed 8 converges to: p=10.0 mTorr, w=2000 W, f=129.2 sccm, t=20.0 C -> 900.0 A/min

Both hit the 900 A/min target via completely different process conditions. This recipe flexibility is inaccessible to fixed-grid DOE within the same experimental budget.

---

## Dependency on plasma-surrogate

This repo builds on [plasma-surrogate](https://github.com/Joshi-Shreyas/plasma-surrogate) (MIT license). The oracle.py module includes a fallback that retrains the surrogate from scratch if lam_plasma_model.pth is not present.

---

## Stack

- [BoTorch](https://botorch.org/) - Bayesian optimization framework
- [GPyTorch](https://gpytorch.ai/) - Gaussian process library
- [PyTorch](https://pytorch.org/) - underlying tensor library

---

## Citation

If you use this work, please cite:

```
Joshi, S. (2026). Sample-Efficient Plasma Etch Recipe Optimization via Bayesian
Optimization with Gaussian Process Surrogates. Submitted to IEEE Transactions
on Semiconductor Manufacturing.

Joshi, S. (2025). Plasma Etch Surrogate Model.
GitHub: https://github.com/Joshi-Shreyas/plasma-surrogate
```
