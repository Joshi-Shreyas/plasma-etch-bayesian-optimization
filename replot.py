import torch
import numpy as np
from bo_optimize import plot_convergence

data = torch.load("bo_results.pt", weights_only=False)

bo_rate_history     = data["bo_rate_history"]
random_rate_history = data["random_rate_history"]
bo_mean   = data["bo_mean"]   if data["bo_mean"]   is not None else None
bo_std    = data["bo_std"]    if data["bo_std"]    is not None else None
rand_mean = data["rand_mean"] if data["rand_mean"] is not None else None
rand_std  = data["rand_std"]  if data["rand_std"]  is not None else None

plot_convergence(bo_rate_history, random_rate_history,
                 bo_mean, bo_std, rand_mean, rand_std,
                 doe_rate_history=None)
