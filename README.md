# Plasma Etch Bayesian Optimization

Bayesian Optimization for semiconductor plasma etch recipe design, built on top of the [plasma-surrogate](https://github.com/Joshi-Shreyas/plasma-surrogate) Digital Twin.

Finds the optimal (pressure, power) process recipe in ~40 oracle queries — vs. 200+ for random or grid search.

---

## What This Does

Traditional recipe optimization in semiconductor manufacturing requires hundreds of physical wafer runs (expensive, slow). This project applies **Bayesian Optimization** to find the optimal etch recipe efficiently using the plasma surrogate as a stand-in for the real chamber.

```
Inputs:  pressure (mTorr), RF power (W)
Output:  etch rate (Å/min) + wafer uniformity
Goal:    maximize etch rate / hit target recipe with minimal wafer runs
```

---

## Key Results

| Method | Queries to converge | Best etch rate found |
|---|---|---|
| Bayesian Optimization (GP + EI) | ~35 | see convergence_plot.png |
| Random Search | 200+ | see convergence_plot.png |

---

## Project Structure

```
plasma-etch-bayesian-optimization/
├── oracle.py               # Wraps plasma-surrogate as a black-box oracle
├── bo_optimize.py          # Main BO loop: GP + EI + convergence analysis
├── visualize_gp.py         # GP belief map: mean + uncertainty heatmaps
├── bo_multiobjective.py    # Multi-objective BO: etch rate + wafer uniformity (Pareto)
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Copy lam_plasma_model.pth from plasma-surrogate repo (or let oracle.py train one)
#    cp ../plasma-surrogate/lam_plasma_model.pth .

# 3. Run single-objective BO (etch rate maximization)
python bo_optimize.py

# 4. Visualize GP beliefs
python visualize_gp.py

# 5. Run multi-objective BO (etch rate + uniformity Pareto front)
python bo_multiobjective.py
```

---

## Method

### Oracle
The `PlasmaOracle` wraps the trained MLP surrogate from [plasma-surrogate](https://github.com/Joshi-Shreyas/plasma-surrogate). It takes (pressure, power) as inputs, fixes wafer position at center (x=0, y=0), and returns etch rate. BO treats this as an expensive black-box function.

### Gaussian Process Surrogate
A `SingleTaskGP` (BoTorch) with RBF kernel is fit to all observations. The GP provides calibrated uncertainty estimates — essential for the acquisition function.

### Expected Improvement (EI)
```
EI(x) = (μ(x) − f*) · Φ(Z)  +  σ(x) · φ(Z)
where  Z = (μ(x) − f*) / σ(x)
```
Term 1 drives exploitation (go where the mean is high). Term 2 drives exploration (go where uncertainty is high). The balance is automatic.

### Multi-Objective: qNEHVI
For joint optimization of etch rate and wafer uniformity, we use `qLogNEHVI` (BoTorch) to maximize the hypervolume dominated by the Pareto front. This yields a set of non-dominated recipes representing the full trade-off curve.

---

## Dependency on plasma-surrogate

This repo builds on [plasma-surrogate](https://github.com/Joshi-Shreyas/plasma-surrogate) (MIT license). The surrogate model architecture and trained weights (`lam_plasma_model.pth`) serve as the oracle. The `oracle.py` module includes a fallback that retrains the surrogate from scratch if the `.pth` file is not present.

---

## Citation

If you use this work, please cite the prior surrogate model:

```
Joshi, S. (2025). Plasma Etch Surrogate Model. 
GitHub: https://github.com/Joshi-Shreyas/plasma-surrogate
```

---

## Stack

- [BoTorch](https://botorch.org/) — Bayesian optimization framework
- [GPyTorch](https://gpytorch.ai/) — Gaussian process library
- [PyTorch](https://pytorch.org/) — underlying tensor library
