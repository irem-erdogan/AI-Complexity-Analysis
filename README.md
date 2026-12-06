# Empirical & Theoretical Complexity Analysis of Neural Network Architectures

This repository presents a reproducible benchmarking framework and empirical study evaluating the **theoretical complexity** ($O$-notation, trainable parameters, and FLOPs) alongside the **empirical hardware resource footprint** (wall-clock execution time, peak RAM/VRAM allocation, energy consumption, and predictive performance) across four progressively deeper neural network architectures on CIFAR-10.

## 1. Evaluated Model Architectures

| Model | Architecture Overview | Total Parameters | Inductive Bias |
| :--- | :--- | :---: | :--- |
| **MLP** | 3-Layer Fully Connected (`3072 -> 512 -> 128 -> 10`) with ReLU | 1,707,274 | None (Global dense connections) |
| **SmallCNN** | 2 Conv blocks (`32, 64` filters) + MaxPool + Dense (`128 -> 10`) | 268,650 | Spatial locality & translation equivariance |
| **MediumCNN** | 3 Conv blocks (`64, 128, 256` filters) + BatchNorm + Dense (`256 -> 10`) | 2,193,674 | Hierarchical feature extraction |
| **DeepCNN** | 4 Double-Conv VGG-style blocks (`64 -> 512` filters) + BatchNorm + Dropout | 2,659,402 | Deep hierarchical representations |

## 2. Experimental Protocol & Metrics

* **Dataset Scaling:** Models are trained across 5 stratified dataset fractions—**20%, 40%, 60%, 80%, and 100%** of CIFAR-10 (10,000 to 50,000 training images)—and evaluated on the fixed 10,000-image test set.
* **Statistical Rigor:** Every `(model, data_fraction)` configuration is executed across **5 deterministic random seeds** (`42, 101, 202, 303, 404`) for **10 epochs** (`batch_size=128`, Adam optimizer, `lr=1e-3`), yielding **100 runs per hardware platform** (**200 total runs** across the study).
* **Tracked Metrics:**
  * **Predictive Quality:** Top-1 Test Accuracy, Macro F1-Score
  * **Compute & Memory:** Training/Inference Latency (`s`), Peak Process RAM (`MB`), Peak GPU VRAM (`MB`)
  * **Energy Footprint:** Training & Inference Energy (`Joules`) measured via `CodeCarbon`

## 3. Benchmarked Hardware Platforms

| Component | HW1 (CPU-Only Execution) | HW2 (GPU-Accelerated Execution) |
| :--- | :--- | :--- |
| **CPU** | Intel Core Ultra 9 285H (16 Cores) | Intel Core i7-12700H (14 Cores) |
| **GPU** | Integrated Intel Arc 140T *(Unused — `--device cpu`)* | NVIDIA GeForce RTX 3060 Laptop (6 GB VRAM, Driver 617.14) |
| **System RAM** | 32 GB | 16 GB |
| **Operating System** | Windows 11 (Build 26200) | Windows 10 Pro (Build 19045) |
| **Software Stack** | Python 3.12.10, PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu, CodeCarbon 3.3.3 | Python 3.12.10, PyTorch 2.11.0+cu128, torchvision 0.26.0, CodeCarbon 3.3.3 |

## 4. Repository Structure

```text
AI-Complexity-Analysis/
├── src/
│   ├── models.py             # MLP, SmallCNN, MediumCNN, and DeepCNN definitions
│   ├── metrics.py            # CodeCarbon energy, RAM/VRAM, and latency profilers
│   ├── run_experiments.py    # Automated 100-run benchmark runner with checkpointing
│   └── generate_plots.py     # 300 DPI single & cross-hardware plot and LaTeX table generator
├── results/
│   ├── HW1_Zenbook14_285H/   # HW1 raw/summary CSVs, 300 DPI plots, and LaTeX table
│   ├── HW2_Laptop_RTX3060/   # HW2 raw/summary CSVs, 300 DPI plots, and LaTeX table
│   └── comparison/           # Cross-hardware comparative plots (comp1, comp2) and LaTeX table
├── requirements.txt
└── README.md
```

## 5. Reproduction Instructions

1. **Install dependencies:**
   ```bash
   git clone [https://github.com/irem-erdogan/AI-Complexity-Analysis.git](https://github.com/irem-erdogan/AI-Complexity-Analysis.git)
   cd AI-Complexity-Analysis
   python -m venv venv
   # Windows: venv\Scripts\activate  |  Linux/macOS: source venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Run benchmarks:**
   ```bash
   # CPU execution
   python src/run_experiments.py --hardware_name HW1_CustomCPU --device cpu

   # CUDA GPU execution
   python src/run_experiments.py --hardware_name HW2_CustomGPU --device cuda
   ```

3. **Generate all publication figures (300 DPI PNG/PDF) and LaTeX tables:**
   ```bash
   python src/generate_plots.py
   ```