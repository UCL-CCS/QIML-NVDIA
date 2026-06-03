# Deployment on Grace Hopper (aarch64)

This guide covers setting up Miniconda and the `qiml` conda environment on NVIDIA Grace Hopper machines (ARM64 / aarch64 architecture).

## 1. Install Miniconda (aarch64)

Download the aarch64 Miniconda installer and install it to a dedicated path to keep architectures organized:

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-aarch64.sh -O miniconda-aarch64.sh
bash miniconda-aarch64.sh -b -p /home/<account>/conda/aarch64
rm miniconda-aarch64.sh
```

Initialize conda for your shell:

```bash
/home/<account>/conda/aarch64/bin/conda init bash
source ~/.bashrc
```

> **Note:** If you use a different shell (e.g., `zsh`), replace `bash` with `zsh` above.

## 2. Verify the Installation

```bash
conda --version
python --version
```

Confirm the architecture is `aarch64`:

```bash
python -c "import platform; print(platform.machine())"
# Expected output: aarch64
```

## 3. Create the `qiml` Environment

From this directory, create the environment using the provided YAML file:

```bash
conda env create -f beast-gh-environment.yml
```

Activate it:

```bash
conda activate qiml
```

## 4. Submit job with SLURM

To indicate job submission to a specific compute node with GPU, we can use `--nodelise=<comp-node>`
```
sbatch jobscript_qprior_tcf.cmd --nodelist=<comp-node>
```