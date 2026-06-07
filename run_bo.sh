#!/bin/bash
#SBATCH --job-name=bo_plasma
#SBATCH --output=bo_output.log
#SBATCH --error=bo_error.log
#SBATCH --time=02:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --partition=short

source ~/.bashrc
conda activate bo_plasma
cd ~/plasma-etch-bayesian-optimization
python bo_optimize.py
python visualize_gp.py
python bo_multiobjective.py
