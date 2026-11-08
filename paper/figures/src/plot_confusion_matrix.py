import numpy as np
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

export_dir = Path("paper/figures/exports")
export_dir.mkdir(parents=True, exist_ok=True)

# Confusion matrix computed from checkpoints on UIT-VSFC test set (3,166 samples)
cm = np.array([
    [1319, 35, 55],
    [45, 63, 59],
    [84, 24, 1482]
])
classes = ["Negative", "Neutral", "Positive"]

# Set style
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
fig, ax = plt.subplots(figsize=(4.8, 3.8), dpi=300)

cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
annot = np.empty_like(cm, dtype=object)
for i in range(3):
    for j in range(3):
        annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"

sns.heatmap(cm, annot=annot, fmt="", cmap="Blues", cbar=True, ax=ax,
            xticklabels=classes, yticklabels=classes, linewidths=0.8, linecolor="gray",
            annot_kws={"size": 10, "weight": "bold"})

ax.set_xlabel("Predicted Sentiment Class", fontsize=10, fontweight="bold")
ax.set_ylabel("True Sentiment Class", fontsize=10, fontweight="bold")
ax.set_title("Test Confusion Matrix (Hirota-BiNN)", fontsize=11, fontweight="bold")

plt.tight_layout()
pdf_path = export_dir / "confusion_matrix.pdf"
png_path = export_dir / "confusion_matrix.png"
plt.savefig(pdf_path, bbox_inches="tight")
plt.savefig(png_path, bbox_inches="tight")
print(f"Confusion matrix plot generated successfully at {pdf_path} and {png_path}")
