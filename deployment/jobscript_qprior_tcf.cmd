#!/usr/bin/bash
#SBATCH -J qiml_qprior_tcf
#SBATCH -p gh
#SBATCH -o ./%x_%j.out
#SBATCH -e ./%x_%j.err
#SBATCH --ntasks=1
#SBATCH --time=12:00:00

# Load conda env
source ~/export_conda_env.sh
conda activate qiml

python /home/<username>/HPCQC/QIML-NVDIA/script/Q-prior_tcf.py