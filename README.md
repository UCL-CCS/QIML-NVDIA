# Quantum-Informed Machine Learning (QIML) — NVIDIA Collaboration Edition

This repository hosts a streamlined version of the **Quantum-Informed Machine Learning (QIML)** framework, developed at **University College London (UCL) – Centre for Computational Science (CCS)**, for collaborative work with **NVIDIA**.  
QIML represents a hybrid quantum–classical paradigm designed to model complex, chaotic dynamical systems with long-term stability beyond the reach of classical AI/ML approaches.

---

## 1. Project Vision and Next Steps

The immediate and most critical extension of this work is to scale up the validated **QIML framework** from the current academic test cases to large-scale, real-world problems.  
The next logical target domain is **weather and climate prediction**, where long-horizon stability and physical consistency remain open challenges.

This direction is significant because it allows us to demonstrate the **practical value** of hybrid quantum–classical models on problems of immense scientific and economic importance.

### Planned Next Steps
- **Data Integration and Scaling:**  
  Adapt existing pipelines to handle large-scale meteorological and turbulence datasets.  
  Classical components (Koopman models and training routines) will be scaled up for multi-GPU systems using PyTorch’s distributed acceleration tools.

- **Quantum Prior Scaling:**  
  Extend quantum generators to next-generation processors (>50 qubits) to learn and compress higher-order invariants of complex dynamical systems.

- **Theoretical Development:**  
  Formalise the scientific foundations explaining why the quantum-informed approach achieves superior long-term stability, particularly by linking quantum-like phenomena in chaotic dynamics to the effectiveness of QIML priors.

---

## 2. State of the Art and Our Advantage

The current state-of-the-art for learning partial differential equation (PDE) dynamics relies on classical operator-learning models such as **Fourier Neural Operators (FNOs)** and **Markov Neural Operators (MNOs)**.  
While highly effective for short-term prediction, these models typically diverge into non-physical states in long-horizon rollouts of chaotic systems.

Our QIML framework has already **surpassed these methods in long-term stability**, maintaining physically consistent predictions over extended time windows.  
The next objective is to apply this stable hybrid paradigm to **three-dimensional turbulence and other industrially relevant systems**, establishing clear practical quantum advantage in scientific simulation.

---

## 3. Technical Overview

- **Language:** Python  
- **Core Libraries:**  
  - Classical components: PyTorch (Koopman model, data handling, training loops)  
  - Quantum components: Qiskit (quantum circuit design, simulation, and execution)  
- **GPU Acceleration:**  
  Fully integrated through PyTorch’s CUDA back-end.  
  Classical–quantum coupling is achieved via a hybrid training loop where the GPU-based classical optimiser interacts directly with QPU-generated priors.

---

## 4. Computational Resources

The resource requirements are designed to remain practical for near-term implementation.

| Resource Type | Current Scale | Next Target |
|----------------|----------------|----------------|
| **GPU** | Single NVIDIA A100 | Multi-GPU node for large-scale 3D systems |
| **Qubit Count** | 10–15 qubits | >50 qubits, with emphasis on improved connectivity and gate fidelity |

The primary scaling objective is not raw qubit count but **enhanced noise resilience and inter-qubit connectivity**, both critical for accurate learning of quantum priors.

---

## 5. Deliverables and Dissemination

- **Primary Deliverable (Completed):**  
  A comprehensive scientific paper, publicly available as a preprint:  
  [arXiv:2507.19861](https://arxiv.org/abs/2507.19861)


---

## 6. Setup and Run

Follow the steps below to reproduce and extend the QIML workflow.

### 1. Set up the environment
```bash
conda env create -f environment.yml
conda activate qiml
```

### 2. Prepare the data
Download the required **TCF dataset** (Turbulent Chaotic Flow).  
Refer to internal documentation or data-sharing instructions for the appropriate download link and directory structure.  
Ensure the dataset is placed in the expected path before training.

### 3. Train the Quantum Prior
Run the quantum prior training script:
```bash
python script/Q-prior_tcf.py
```
This step trains the quantum generator to learn the invariant statistical structure of the system.  
Upon completion, the trained quantum prior will be stored automatically under the configured output directory.

### 4. Train the QIML Model
After obtaining the quantum prior, launch the main QIML training routine:
```bash
python script/train_QIML_TCF.py
```
This stage integrates the learned quantum prior with the classical Koopman-based model to produce a stable hybrid predictor.

### 5. Visualise the Results
Use the visualisation tools to test, inspect and analyse the outcomes:
```bash
python visualise/visualization_TCF.ipynb
```

---

## 7. Citation

If you use or build upon this work, please cite the QIML paper:

> Wang, M., Xue, X., Coveney, P., et al.  
> *Quantum-Informed Machine Learning for Predicting Spatiotemporal Chaos with Practical Quantum Advantage* (2025).  
> arXiv:2507.19861.

---

© 2025 UCL Centre for Computational Science (CCS).  
Developed in collaboration with NVIDIA.


