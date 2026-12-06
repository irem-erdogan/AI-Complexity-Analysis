# AI-Complexity-Analysis
# Empirical & Theoretical Complexity Analysis of Neural Network Architectures

This repository contains a reproducible benchmarking framework designed to evaluate the **theoretical complexity** ($O$-notation, parameter count, and FLOPs) and **empirical hardware resource footprint** (wall-clock execution time, peak RAM/VRAM usage, energy consumption, and predictive accuracy) across four progressively deeper neural network architectures on CIFAR-10.

## 1. Evaluated Model Architectures

| Model | Architecture Overview | Total Parameters | Inductive Bias |
| :--- | :--- | :---: | :--- |
| **MLP** | 3-Layer Fully Connected (`3072 -> 512 -> 128 -> 10`) with ReLU | 1,707,274 | None (Global dense connections) |
| **SmallCNN** | 2 Conv blocks (`32, 64` filters) + MaxPool + Dense (`128 -> 10`) | 268,650 | Spatial locality & translation equivariance |
| **MediumCNN** | 3 Conv blocks (`64, 128, 256` filters) + BatchNorm + Dense (`256 -> 10`) | 2,193,674 | Hierarchical feature extraction |
| **DeepCNN** | 4 Double-Conv VGG-style blocks (`64 -> 512` filters) + BatchNorm + Dropout | 2,659,402 | Deep hierarchical representations |

## 2. Experimental Protocol

* **Dataset Scaling:** Each model is trained across 5 dataset fractions: **20%, 40%, 60%, 80%, and 100%** of CIFAR-10 (10,000 to 50,000 training images), evaluated on the full 10,000-image test set.
* **Statistical Rigor:** Every `(model, data_fraction)` configuration is repeated **5 times** with fixed random seeds (`42, 101, 202, 303, 404`) for **10 epochs** (`batch_size=128`, Adam optimizer, `lr=1e-3`), yielding **100 total runs per hardware platform**.
* **Tracked Metrics:**
  * Predictive Quality: Top-1 Test Accuracy, Macro F1-Score
  * Compute & Memory: Training/Inference Time (`s`), Peak Process RAM (`MB`), Peak GPU VRAM (`MB`)
  * Energy Footprint: Training & Inference Energy (`Joules`) measured via `CodeCarbon`

## 3. Repository Structure

```text
AI-Complexity-Analysis/
├── src/
│   ├── models.py            # MLP, SmallCNN, MediumCNN, DeepCNN definitions
│   ├── metrics.py           # Energy (CodeCarbon), RAM/VRAM, and latency profilers
│   ├── run_experiments.py   # 100-run automated benchmark runner with checkpointing
│   └── generate_plots.py    # 300 DPI publication plot & LaTeX table generator
├── results/
│   └── HW1_Zenbook14_285H/  # Intel Core Ultra 9 285H (CPU) empirical results & plots
├── requirements.txt
└── README.md