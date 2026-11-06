import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Paths
results_dir = Path("results")
export_dir = Path("paper/figures/exports")
export_dir.mkdir(parents=True, exist_ok=True)

# Load history
with open(results_dir / "hirota_v2_results.json") as f:
    v2_data = json.load(f)
with open(results_dir / "lstm_results.json") as f:
    lstm_data = json.load(f)

# Truncate to convergence point (epochs 1 to 10)
max_epoch = 10
epochs = [h["epoch"] for h in v2_data["history"][:max_epoch]]
v2_train_loss = [h["train_loss"] for h in v2_data["history"][:max_epoch]]
v2_val_loss = [h["val_loss"] for h in v2_data["history"][:max_epoch]]
lstm_val_loss = [h["val_loss"] for h in lstm_data["history"][:max_epoch]]

# Confusion matrix computed earlier from best checkpoints
cm = np.array([
    [1319, 35, 55],
    [45, 63, 59],
    [84, 24, 1482]
])
classes = ["Negative", "Neutral", "Positive"]

# Set style
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 3.4), dpi=300)

# (a) Loss curves
ax1.plot(epochs, v2_train_loss, label="Proposed (Train)", color="#1f77b4", linewidth=2.0)
ax1.plot(epochs, v2_val_loss, label="Proposed (Val)", color="#1f77b4", linestyle="--", linewidth=2.0)
ax1.plot(epochs, lstm_val_loss, label="LSTM (Val)", color="#ff7f0e", linestyle=":", linewidth=1.8)
ax1.set_xlabel("Epoch", fontsize=10, fontweight="bold")
ax1.set_ylabel("Cross-Entropy Loss", fontsize=10, fontweight="bold")
ax1.set_title("(a) Convergence Loss Trajectories", fontsize=11, fontweight="bold")
ax1.legend(loc="upper right", frameon=True, fontsize=8.5)
ax1.set_xlim([1, max_epoch])
ax1.set_xticks(range(1, max_epoch + 1))
ax1.grid(True, linestyle="--", alpha=0.6)

# (b) Confusion matrix heatmap
cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
annot = np.empty_like(cm, dtype=object)
for i in range(3):
    for j in range(3):
        annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"

sns.heatmap(cm, annot=annot, fmt="", cmap="Blues", cbar=True, ax=ax2,
            xticklabels=classes, yticklabels=classes, linewidths=0.5, linecolor="gray",
            annot_kws={"size": 9, "weight": "bold"})
ax2.set_xlabel("Predicted Sentiment Class", fontsize=10, fontweight="bold")
ax2.set_ylabel("True Sentiment Class", fontsize=10, fontweight="bold")
ax2.set_title("(b) Test Set Confusion Matrix (Proposed)", fontsize=11, fontweight="bold")

plt.tight_layout()
pdf_path = export_dir / "loss_and_confusion_matrix.pdf"
png_path = export_dir / "loss_and_confusion_matrix.png"
plt.savefig(pdf_path, bbox_inches="tight")
plt.savefig(png_path, bbox_inches="tight")
print(f"Plots successfully regenerated and saved to {pdf_path} and {png_path}")
