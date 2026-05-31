#!/usr/bin/bash
#SBATCH -J qiml_cudaq
#SBATCH -p wolpy
#SBATCH -A di49mer
#SBATCH -o ./%x_%j.out
#SBATCH -e ./%x_%j.err
#SBATCH --ntasks=1
#SBATCH --time=12:00:00

# Load conda env (same line as the example)
source ~/export_conda_env.sh

# Matplotlib headless backend so plt.show() works under nbconvert
export MPLBACKEND=Agg

# Run the notebook in place: executes every cell, saves outputs (text + figures)
# back into the .ipynb. Download the file after the job finishes to view results.
~/conda/x86_64/envs/cudaq-gpu-env/bin/jupyter nbconvert \
    --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=43200 \
    QIML_TCF_QPU_GPU_cudaq.ipynb

echo "Done. Notebook updated in place with outputs."
