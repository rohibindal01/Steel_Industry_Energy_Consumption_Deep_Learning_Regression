# ⚡ Steel Industry Energy Consumption — Deep Learning Regression

A PyTorch deep learning project that predicts **active power usage (kWh)** in a steel manufacturing plant using industrial IoT sensor data.

---

## 📌 Project Overview

| | |
|---|---|
| **Dataset** | [Steel Industry Energy Consumption](https://www.kaggle.com/datasets/csafrit2/steel-industry-energy-consumption) |
| **Source** | UCI ML Repository via Kaggle |
| **Task** | Regression — predict `Usage_kWh` |
| **Model** | Residual Multi-Layer Perceptron (PyTorch) |
| **Framework** | Python 3.9+ · PyTorch · scikit-learn |

The dataset contains 35,040 time-stamped records from a South Korean steel plant, capturing reactive power, power factor, CO₂ emissions, and load type — a less commonly explored domain in deep learning tutorials.

---

## 🗂️ Repository Structure

```
├── steel_energy_dl.py        # Main script — runs end-to-end in one command
├── README.md
└── outputs/                  # Auto-generated after running the script
    ├── best_model.pt
    ├── 01_target_distribution.png
    ├── 02_correlation_heatmap.png
    ├── 03_loss_curve.png
    ├── 04_predictions.png
    ├── 05_feature_importance.png
    └── summary.txt
```

---

## 🚀 Quickstart

### 1. Clone & install dependencies

```bash
git clone https://github.com/<your-username>/steel-energy-dl.git
cd steel-energy-dl
pip install torch pandas scikit-learn matplotlib seaborn kaggle
```

### 2. Download the dataset

You need a [Kaggle API key](https://www.kaggle.com/docs/api) saved at `~/.kaggle/kaggle.json`.

```bash
kaggle datasets download -d csafrit2/steel-industry-energy-consumption
```

### 3. Run the full pipeline

```bash
python steel_energy_dl.py
```

Everything — preprocessing, training, evaluation, and plots — runs in a single pass. All outputs are saved to `./outputs/`.

---

## 🧠 Model Architecture

```
Input (N features)
       │
       ├─────────────────────────────────────────┐  (skip connection)
       │                                         │
  Linear → BatchNorm → GELU → Dropout(0.25)      │
  Linear → BatchNorm → GELU → Dropout(0.25)      │
  Linear → BatchNorm → GELU → Dropout(0.25)      │
  Linear → BatchNorm → GELU → Dropout(0.25)      │
       │                                         │
  Linear(→1)  +  Linear(→1) ──────────────────────┘
       │
    Output (predicted kWh)
```

- **Activation:** GELU
- **Regularisation:** BatchNorm + Dropout + weight decay
- **Optimizer:** AdamW (`lr=1e-3`, `wd=1e-4`)
- **Loss:** Huber loss (`delta=1.0`) — robust to outliers
- **Scheduler:** ReduceLROnPlateau (halves LR on plateau)
- **Early stopping:** patience = 12 epochs

---

## 📊 Pipeline

```
Raw CSV
  └─► Datetime feature extraction (hour, day-of-week, month)
  └─► Label encoding of categorical columns
  └─► Outlier removal (>99.5th percentile)
  └─► Train / Val / Test split (70 / 15 / 15 %)
  └─► StandardScaler (fit on train only)
  └─► Residual MLP training with early stopping
  └─► Evaluation: RMSE, MAE, R², MAPE
  └─► Permutation feature importance
  └─► Saved plots + model weights
```

---

## 📈 Sample Results

| Metric | Value |
|--------|-------|
| RMSE   | ~X.XX kWh |
| MAE    | ~X.XX kWh |
| R²     | ~0.XX     |
| MAPE   | ~X.XX %   |

> Exact values depend on random seed and dataset version. Run the script to reproduce.

---

## 🖼️ Output Plots

| File | Description |
|------|-------------|
| `01_target_distribution.png` | Raw and log-transformed target histograms |
| `02_correlation_heatmap.png` | Pearson correlation matrix of all features |
| `03_loss_curve.png` | Training and validation loss over epochs |
| `04_predictions.png` | Actual vs predicted scatter + residual plot |
| `05_feature_importance.png` | Permutation-based feature importance |

---

## 🔧 Configuration

Key hyperparameters are defined as constants near the top of `steel_energy_dl.py`:

```python
EPOCHS   = 100
LR       = 1e-3
PATIENCE = 12
```

The model automatically uses **CUDA** if a GPU is available, falling back to CPU.

---

## 📦 Requirements

```
torch>=2.0
pandas>=1.5
scikit-learn>=1.2
matplotlib>=3.6
seaborn>=0.12
kaggle>=1.5
numpy>=1.23
```

Install all at once:

```bash
pip install torch pandas scikit-learn matplotlib seaborn kaggle numpy
```

---

## 📄 Dataset Citation

> Sathishkumar V E, Jangwoo Park, and Yongyun Cho.  
> "Using data mining techniques for day ahead electrical power consumption forecasting."  
> *Alexandria Engineering Journal*, 2021.

---

## 📝 License

MIT License — free to use, modify, and distribute.
