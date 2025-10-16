#  Physics-Informed Quantum Kernel Method for Linear Differential Equations: Theory and Application

This repository contains the official implementation of the **Physics-Informed Quantum Kernel Method (PIQKM)** for solving *linear differential equations*, including applications to flight control systems.
All numerical results and visualizations correspond to the figures reported in the accompanying paper:

> **Physics-Informed Quantum Kernel Method for Linear Differential Equations: Theory and Application**
> *(2025, under review)*

The code demonstrates how **quantum kernel methods**, built from parameterized quantum circuits (PQCs), can approximate the solutions of **linear ODE systems** and be compared with classical solvers such as **Runge–Kutta 45 (RK45)**.

---

## 📁 Repository Structure

```
.
├── computeODE.v3.py        # Core PIQKM solver and error visualization
├── plot_flight.v3.py       # 3D aircraft-style visualization (RK45 vs PQC)
├── 3D_Trajectory.v5.py     # Animated and static 3D trajectory generation
├── README.md               # Documentation (this file)
└── LICENSE                 # Open-source license (MIT recommended)
```

---

##  Overview

###  Method Summary

The **PIQKM** framework integrates:

* A **hardware-efficient ansatz (HEA)** implemented via the PennyLane quantum simulator;
* A **quantum kernel function** based on the overlap of PQC states;
* A **regularized least-squares optimization** enforcing the physical ODE constraints.

The optimization problem is formulated as:
[
\min_{\boldsymbol{\alpha}} ;
\boldsymbol{\alpha}^\top (\mathbf{D} + \lambda \mathbf{K}) \boldsymbol{\alpha}

* 2 \mathbf{R}^\top \boldsymbol{\alpha} + \mathbf{F},
  ]
  where matrices ( \mathbf{D}, \mathbf{K}, \mathbf{R}, \mathbf{F} ) are computed from system dynamics and kernel evaluations.

---

###  Application: Flight Control System

The method is validated on a **6-dimensional aircraft attitude model**,
which includes roll, pitch, and yaw angles and their angular rates:

[
\dot{x}(t) = A x(t) + f(t),
\quad x(t) \in \mathbb{R}^6.
]

The system matrix (A) is designed with stable diagonal elements and off-diagonal coupling.
The excitation term (f(t)) is sinusoidal, representing harmonic aerodynamic inputs.
Baseline solutions are obtained using **RK45**, and the quantum kernel–based approximations are compared across multiple metrics.

---

##  Requirements

| Package      | Version | Description                                  |
| ------------ | ------- | -------------------------------------------- |
| `python`     | ≥ 3.9   | Base language                                |
| `pennylane`  | ≥ 0.35  | Quantum simulation and PQC kernel evaluation |
| `numpy`      | ≥ 1.24  | Matrix computations                          |
| `matplotlib` | ≥ 3.8   | 2D/3D visualization                          |
| `scipy`      | ≥ 1.11  | Classical ODE integration (RK45)             |

Install dependencies:

```bash
pip install pennylane numpy matplotlib scipy
```

---

##  Scripts Overview

### 1️ `computeODE.py`

* Implements the **core PIQKM solver**.
* Computes the matrices (D, R, K, F) and solves for (\boldsymbol{\alpha}).
* Generates visualizations:

  * Absolute error maps
  * State-wise comparison plots
  * Phase portraits
  * 3D trajectories (RK45 vs PQC)

Run:

```bash
python computeODE.py
```

---

### 2️ `plot_flight.py`

* Produces **aesthetic 3D comparison figures**:

  * Five time-frame snapshots
  * Top row: RK45 (blue-cool palette)
  * Bottom row: PIQKM (red-plasma palette)
* Includes stylized aircraft markers and lighting for publication graphics.

Run:

```bash
python plot_flight.py
```

---

### 3️ `3D_Trajectory.py`

* Generates **continuous 3D trajectories** with time-coded color gradients.
* Supports multiple visualization styles:

  * Gradient scatter plots
  * Transparent point clouds
  * Gradient line collections

Run:

```bash
python 3D_Trajectory.py
```

---

##  Output Figures

| Figure       | Description                                                          |
| ------------ | -------------------------------------------------------------------- |
| **Figure 5** | State-wise comparison ((x_i^{\text{true}}) vs (x_i^{\text{kernel}})) |
| **Figure 6** | Absolute error distribution (shaded fill style)                      |
| **Figure 7** | 3D trajectory visualization — RK45 vs PQC                            |

All figures are exported automatically as `.png` and `.eps` (vector) formats:

```python
plt.savefig("Figure/3D_Trajectory.eps", bbox_inches="tight")
```

---

##  Reproducibility and Notes

* PQC parameters are initialized uniformly in ([0, \pi]).
* Regularization parameter: (\lambda = 10^{-3}).
* All results are reproducible using a CPU simulator—no quantum hardware required.
* Random seeds can be fixed by setting:

  ```python
  np.random.seed(42)
  ```

---

##  Citation

If you use this code, please cite:

```bibtex
@article{PIQKM2025,
  title   = {Physics-Informed Quantum Kernel Method for Linear Differential Equations: Theory and Application},
  author  = {Youle Wang, Wenbin Yu*, Hongyu Wei, Lei Zhang},
  year    = {2025},
  journal = {under review},
  url     = {https://github.com/WenbinJackYu/PIQKM}
}
```

---

##  Data and Code Availability

All simulation codes and generated figures are fully open-sourced at:
**[https://github.com/WenbinJackYu/PIQKM](https://github.com/WenbinJackYu/PIQKM)**

Generated data and results are automatically saved under the `results/` directory after execution.
No proprietary datasets or hardware-specific resources are required.

---

## 📄 License

Released under the **MIT License**, allowing free academic and industrial use with attribution.

```text
MIT License
Copyright (c) 2025
Permission is hereby granted, free of charge, to any person obtaining a copy...
```

---

## 🧭 Contact

* **Corresponding Author:** [Wenbin Yu]
* **Institution:** [School of Software, Nanjing University of Information Science and Technology]
* **Email:** [[ywb@nuist.edu.cn](mailto:ywb@nuist.edu.cn)]