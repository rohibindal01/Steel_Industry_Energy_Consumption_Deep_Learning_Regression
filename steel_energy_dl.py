"""
=============================================================================
 Steel Industry Energy Consumption — Deep Learning Regression
=============================================================================
 Dataset : Steel Industry Energy Consumption (UCI / Kaggle)
 Task    : Predict active power usage (kWh) from industrial sensor readings
 Model   : Multi-layer Perceptron (PyTorch)
 Author  : <your-name>
 Usage   :
   pip install torch pandas scikit-learn matplotlib seaborn kaggle
   kaggle datasets download -d csafrit2/steel-industry-energy-consumption
   python steel_energy_dl.py
=============================================================================
"""

# ── 0. Imports ────────────────────────────────────────────────────────────────
import os
import zipfile
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # headless backend — safe on any OS
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import StandardScaler, LabelEncoder
from sklearn.metrics         import mean_squared_error, mean_absolute_error, r2_score

import torch
import torch.nn            as nn
import torch.optim         as optim
from   torch.utils.data    import DataLoader, TensorDataset

warnings.filterwarnings("ignore")
torch.manual_seed(42)
np.random.seed(42)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Using device : {DEVICE}")

# ── 1. Download / Load Dataset ────────────────────────────────────────────────
# The Kaggle CLI places the zip in the current directory.
ZIP_FILE = "steel-industry-energy-consumption.zip"
CSV_FILE = "Steel_industry_data.csv"

def load_data(csv_path: str) -> pd.DataFrame:
    """Load raw CSV; handle minor column-name quirks."""
    df = pd.read_csv(csv_path)
    # Normalise column names: strip spaces, lower-case
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    print(f"[INFO] Loaded {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df

if os.path.exists(CSV_FILE):
    df = load_data(CSV_FILE)
elif os.path.exists(ZIP_FILE):
    with zipfile.ZipFile(ZIP_FILE, "r") as z:
        z.extractall(".")
    # Find the extracted CSV (name may differ slightly)
    for f in os.listdir("."):
        if f.endswith(".csv"):
            CSV_FILE = f
            break
    df = load_data(CSV_FILE)
else:
    raise FileNotFoundError(
        "Dataset not found.\n"
        "Run:  kaggle datasets download -d csafrit2/steel-industry-energy-consumption\n"
        "Then re-run this script."
    )

# ── 2. Exploratory Data Analysis (EDA) ────────────────────────────────────────
print("\n── EDA ──────────────────────────────────────────────────────────────────")
print(df.head(3).to_string())
print("\nDtypes:\n", df.dtypes)
print("\nMissing values:\n", df.isnull().sum())
print("\nDescriptive stats:\n", df.describe().round(2))

os.makedirs("outputs", exist_ok=True)

# Target column detection — dataset uses 'usage_kwh' or similar
TARGET_CANDIDATES = ["usage_kwh", "lagging_current_reactive_power_kvarh",
                     "leading_current_reactive_power_kvarh"]
TARGET = next((c for c in df.columns if "usage_kwh" in c), None)
if TARGET is None:
    # Fallback: pick the first numeric column that looks like energy
    TARGET = df.select_dtypes(include=[np.number]).columns[0]
print(f"\n[INFO] Target column: '{TARGET}'")

# Target distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(df[TARGET], bins=50, color="#5DCAA5", edgecolor="white", linewidth=0.4)
axes[0].set_title("Target distribution (raw)", fontsize=13)
axes[0].set_xlabel(TARGET)
axes[0].set_ylabel("Frequency")

axes[1].hist(np.log1p(df[TARGET]), bins=50, color="#7F77DD", edgecolor="white", linewidth=0.4)
axes[1].set_title("Target distribution (log1p)", fontsize=13)
axes[1].set_xlabel(f"log1p({TARGET})")
plt.tight_layout()
plt.savefig("outputs/01_target_distribution.png", dpi=150)
plt.close()
print("[INFO] Saved outputs/01_target_distribution.png")

# Correlation heatmap (numeric only)
num_df = df.select_dtypes(include=[np.number])
fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(num_df.corr(), dtype=bool))
sns.heatmap(num_df.corr(), mask=mask, annot=True, fmt=".2f",
            cmap="coolwarm", center=0, ax=ax, linewidths=0.3, annot_kws={"size": 8})
ax.set_title("Feature Correlation Matrix", fontsize=13)
plt.tight_layout()
plt.savefig("outputs/02_correlation_heatmap.png", dpi=150)
plt.close()
print("[INFO] Saved outputs/02_correlation_heatmap.png")

# ── 3. Feature Engineering & Preprocessing ───────────────────────────────────
print("\n── Preprocessing ────────────────────────────────────────────────────────")

# 3a. Parse datetime if present
if "date" in df.columns:
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    df["hour"]       = df["date"].dt.hour
    df["dayofweek"]  = df["date"].dt.dayofweek
    df["month"]      = df["date"].dt.month
    df.drop(columns=["date"], inplace=True)

# 3b. Encode categorical columns
cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col].astype(str))
    print(f"  Label-encoded: {col}")

# 3c. Drop rows with NaN
df.dropna(inplace=True)

# 3d. Remove obvious outliers from target (>99.5th percentile)
upper_cap = df[TARGET].quantile(0.995)
df = df[df[TARGET] <= upper_cap].copy()
print(f"  Rows after outlier removal : {len(df):,}")

# 3e. Features / target split
X = df.drop(columns=[TARGET]).values.astype(np.float32)
y = df[TARGET].values.astype(np.float32).reshape(-1, 1)

print(f"  X shape: {X.shape}   y shape: {y.shape}")

# 3f. Train / val / test split  (70 / 15 / 15)
X_temp, X_test,  y_temp, y_test  = train_test_split(X, y, test_size=0.15, random_state=42)
X_train, X_val,  y_train, y_val  = train_test_split(X_temp, y_temp, test_size=0.1765, random_state=42)
print(f"  Train: {len(X_train):,}   Val: {len(X_val):,}   Test: {len(X_test):,}")

# 3g. Scale features (fit on train only)
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train = scaler_X.fit_transform(X_train)
X_val   = scaler_X.transform(X_val)
X_test  = scaler_X.transform(X_test)

y_train = scaler_y.fit_transform(y_train)
y_val   = scaler_y.transform(y_val)
# y_test stays in original scale for final evaluation

# ── 4. PyTorch Dataset & DataLoader ──────────────────────────────────────────
def to_tensor(*arrays):
    return [torch.tensor(a, dtype=torch.float32).to(DEVICE) for a in arrays]

Xt, yt = to_tensor(X_train, y_train)
Xv, yv = to_tensor(X_val,   y_val)
Xs, ys = to_tensor(X_test,  y_test)          # test set in original scale

train_loader = DataLoader(TensorDataset(Xt, yt), batch_size=256, shuffle=True)
val_loader   = DataLoader(TensorDataset(Xv, yv), batch_size=512)

# ── 5. Model Definition ───────────────────────────────────────────────────────
class EnergyMLP(nn.Module):
    """
    Residual Multi-Layer Perceptron for regression.
    Architecture  : 4 hidden blocks with skip connections.
    Regularisation: BatchNorm + Dropout.
    """
    def __init__(self, input_dim: int, hidden_dims=(256, 128, 64, 32),
                 dropout: float = 0.25):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.GELU(),
                nn.Dropout(dropout),
            ]
            prev = h
        self.net    = nn.Sequential(*layers)
        self.out    = nn.Linear(prev, 1)
        # Skip connection: project input → output dim if dims differ
        self.skip   = nn.Linear(input_dim, 1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.out(self.net(x)) + self.skip(x)   # residual path

INPUT_DIM = X_train.shape[1]
model = EnergyMLP(INPUT_DIM).to(DEVICE)
print(f"\n── Model ────────────────────────────────────────────────────────────────")
print(model)
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  Trainable parameters: {total_params:,}")

# ── 6. Training ───────────────────────────────────────────────────────────────
EPOCHS        = 100
LR            = 1e-3
PATIENCE      = 12        # early stopping patience

criterion   = nn.HuberLoss(delta=1.0)           # robust to outliers
optimizer   = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler   = optim.lr_scheduler.ReduceLROnPlateau(
                  optimizer, mode="min", factor=0.5, patience=5, verbose=False)

history = {"train_loss": [], "val_loss": []}
best_val, patience_ctr, best_state = float("inf"), 0, None

print("\n── Training ─────────────────────────────────────────────────────────────")
for epoch in range(1, EPOCHS + 1):
    # ─ train ─
    model.train()
    train_loss = 0.0
    for xb, yb in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        train_loss += loss.item() * len(xb)
    train_loss /= len(Xt)

    # ─ validate ─
    model.eval()
    with torch.no_grad():
        val_loss = criterion(model(Xv), yv).item()

    scheduler.step(val_loss)
    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)

    # ─ early stopping ─
    if val_loss < best_val:
        best_val       = val_loss
        patience_ctr   = 0
        best_state     = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    else:
        patience_ctr  += 1

    if epoch % 10 == 0 or patience_ctr == PATIENCE:
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"  Epoch {epoch:3d}/{EPOCHS}  "
              f"train={train_loss:.4f}  val={val_loss:.4f}  "
              f"lr={lr_now:.2e}  patience={patience_ctr}")

    if patience_ctr >= PATIENCE:
        print(f"\n  [Early stop] Best val loss = {best_val:.4f} at epoch {epoch - PATIENCE}")
        break

# Restore best weights
model.load_state_dict(best_state)
torch.save(model.state_dict(), "outputs/best_model.pt")
print("\n[INFO] Best model saved to outputs/best_model.pt")

# ── 7. Loss Curve ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(history["train_loss"], label="Train loss", color="#7F77DD", linewidth=1.5)
ax.plot(history["val_loss"],   label="Val loss",   color="#D85A30", linewidth=1.5)
ax.set_xlabel("Epoch")
ax.set_ylabel("Huber Loss")
ax.set_title("Training & Validation Loss")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/03_loss_curve.png", dpi=150)
plt.close()
print("[INFO] Saved outputs/03_loss_curve.png")

# ── 8. Evaluation on Test Set ─────────────────────────────────────────────────
print("\n── Evaluation ───────────────────────────────────────────────────────────")
model.eval()
with torch.no_grad():
    y_pred_scaled = model(Xs).cpu().numpy()

# Inverse-transform predictions back to original kWh scale
y_pred = scaler_y.inverse_transform(y_pred_scaled).flatten()
y_true = y_test.flatten()                  # already in original scale

rmse = np.sqrt(mean_squared_error(y_true, y_pred))
mae  = mean_absolute_error(y_true, y_pred)
r2   = r2_score(y_true, y_pred)
mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100

print(f"  RMSE : {rmse:.4f} kWh")
print(f"  MAE  : {mae:.4f}  kWh")
print(f"  R²   : {r2:.4f}")
print(f"  MAPE : {mape:.2f} %")

# ── 9. Prediction vs Actual Plot ──────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Scatter: actual vs predicted
ax = axes[0]
ax.scatter(y_true, y_pred, alpha=0.35, s=8, color="#378ADD", linewidths=0)
lim = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
ax.plot(lim, lim, "r--", linewidth=1.2, label="Perfect fit")
ax.set_xlabel("Actual (kWh)")
ax.set_ylabel("Predicted (kWh)")
ax.set_title(f"Actual vs Predicted  (R² = {r2:.3f})")
ax.legend()
ax.grid(True, alpha=0.25)

# Residuals
ax = axes[1]
residuals = y_true - y_pred
ax.scatter(y_pred, residuals, alpha=0.35, s=8, color="#1D9E75", linewidths=0)
ax.axhline(0, color="red", linewidth=1.2, linestyle="--")
ax.set_xlabel("Predicted (kWh)")
ax.set_ylabel("Residual (kWh)")
ax.set_title("Residual Plot")
ax.grid(True, alpha=0.25)

plt.tight_layout()
plt.savefig("outputs/04_predictions.png", dpi=150)
plt.close()
print("[INFO] Saved outputs/04_predictions.png")

# ── 10. Feature Importance (Permutation-based) ────────────────────────────────
print("\n── Feature Importance ───────────────────────────────────────────────────")

feature_names = df.drop(columns=[TARGET]).columns.tolist()

def model_rmse(X_tensor):
    model.eval()
    with torch.no_grad():
        p = model(X_tensor).cpu().numpy()
    p = scaler_y.inverse_transform(p).flatten()
    return np.sqrt(mean_squared_error(y_true, p))

baseline_rmse = model_rmse(Xs)
importances   = {}

for i, name in enumerate(feature_names):
    Xs_perm       = Xs.clone()
    idx           = torch.randperm(Xs.size(0))
    Xs_perm[:, i] = Xs_perm[idx, i]           # shuffle column i
    importances[name] = model_rmse(Xs_perm) - baseline_rmse

imp_df = (pd.DataFrame.from_dict(importances, orient="index", columns=["importance"])
            .sort_values("importance", ascending=False))
print(imp_df.round(4).to_string())

fig, ax = plt.subplots(figsize=(9, max(4, len(feature_names) * 0.45)))
colors = ["#5DCAA5" if v >= 0 else "#F0997B" for v in imp_df["importance"]]
ax.barh(imp_df.index, imp_df["importance"], color=colors, edgecolor="none")
ax.axvline(0, color="gray", linewidth=0.8)
ax.set_xlabel("RMSE increase when feature is shuffled")
ax.set_title("Permutation Feature Importance")
ax.invert_yaxis()
plt.tight_layout()
plt.savefig("outputs/05_feature_importance.png", dpi=150)
plt.close()
print("[INFO] Saved outputs/05_feature_importance.png")

# ── 11. Summary Report ────────────────────────────────────────────────────────
summary = f"""
=============================================================================
 STEEL INDUSTRY ENERGY CONSUMPTION — MODEL SUMMARY
=============================================================================
 Dataset rows (after cleaning) : {len(df):,}
 Features                       : {INPUT_DIM}
 Train / Val / Test split       : 70 / 15 / 15 %
 Model                          : Residual MLP (PyTorch)
 Parameters                     : {total_params:,}
 Optimizer                      : AdamW (lr={LR}, wd=1e-4)
 Loss function                  : Huber (delta=1.0)
 Early stopping patience        : {PATIENCE} epochs

 ── Test-set metrics ──────────────────────────────────────────────────────
 RMSE : {rmse:.4f} kWh
 MAE  : {mae:.4f}  kWh
 R²   : {r2:.4f}
 MAPE : {mape:.2f} %

 Saved artefacts (./outputs/)
   best_model.pt              — trained weights
   01_target_distribution.png
   02_correlation_heatmap.png
   03_loss_curve.png
   04_predictions.png
   05_feature_importance.png
=============================================================================
"""
print(summary)
with open("outputs/summary.txt", "w") as f:
    f.write(summary)

print("[DONE] All outputs written to ./outputs/")
