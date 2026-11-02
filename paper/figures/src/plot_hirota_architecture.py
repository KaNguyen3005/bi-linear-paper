# paper/figures/src/plot_hirota_architecture.py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path

def draw_block(
    ax, x, y, width, height, title, subtitle="",
    fill="#F8F9FA", edge="#111111", text_color="#111111", subtitle_color="#444444"
):
    box = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.03,rounding_size=0.06",
        facecolor=fill, edgecolor=edge, lw=1.3
    )
    ax.add_patch(box)
    if title:
        ax.text(x + width / 2.0, y + height / 2.0 + (0.12 if subtitle else 0.0), title,
                ha="center", va="center", fontsize=9.5, fontweight="bold", color=text_color)
    if subtitle:
        ax.text(x + width / 2.0, y + height / 2.0 - 0.16, subtitle,
                ha="center", va="center", fontsize=8.0, color=subtitle_color)

def draw_arrow(ax, x1, y1, x2, y2, label=""):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color="#111111", lw=1.3, mutation_scale=12)
    )
    if label:
        ax.text((x1 + x2) / 2.0 + 0.15, (y1 + y2) / 2.0, label,
                ha="left", va="center", fontsize=8.0, fontstyle="italic", color="#222222")

def plot_hirota_architecture(export_dir: Path):
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.0, 10.0), dpi=300)
    ax.set_xlim(0, 8.0)
    ax.set_ylim(0, 10.0)
    ax.axis("off")

    # Title
    ax.text(4.0, 9.6, "Figure 2: Proposed Sequential Hirota-BiNN Architecture",
            ha="center", va="center", fontsize=12, fontweight="bold", color="#000000")

    # 1. Input Tokens
    draw_block(ax, 2.2, 8.6, 3.6, 0.7, "Input Token IDs [B, L]", 'Sample: "thầy dạy rất tốt !"', fill="#FFFFFF")
    draw_arrow(ax, 4.0, 8.6, 4.0, 7.9)

    # 2. Embedding Layer
    draw_block(ax, 2.2, 7.2, 3.6, 0.7, "Embedding Layer", "nn.Embedding(vocab_size, D) + Dropout", fill="#F4F4F4")
    draw_arrow(ax, 4.0, 7.2, 4.0, 6.5, "[B, L, D]")

    # 3. BiLSTM Encoder
    draw_block(ax, 2.0, 5.5, 4.0, 1.0, "Bidirectional LSTM Encoder", "Forward states h_fwd  ||  Backward states h_bwd", fill="#EAEAEA")
    draw_arrow(ax, 3.0, 5.5, 3.0, 4.7, "h_fwd")
    draw_arrow(ax, 5.0, 5.5, 5.0, 4.7, "h_bwd")

    # 4. Masked Pooling
    draw_block(ax, 2.0, 4.1, 1.8, 0.6, "Masked Pool", r"$f \in \mathbb{R}^H$", fill="#F8F9FA")
    draw_block(ax, 4.2, 4.1, 1.8, 0.6, "Masked Pool", r"$g \in \mathbb{R}^H$", fill="#F8F9FA")
    draw_arrow(ax, 2.9, 4.1, 3.3, 3.5)
    draw_arrow(ax, 5.1, 4.1, 4.7, 3.5)

    # 5. Hirota Bilinear Fusion Container
    container = FancyBboxPatch((1.2, 1.8), 5.6, 1.7, boxstyle="round,pad=0.04", facecolor="#FAFAFA", edgecolor="#000000", lw=1.5, ls="--")
    ax.add_patch(container)
    ax.text(4.0, 3.25, "Hirota Bilinear Interaction Block", ha="center", va="center", fontsize=9.5, fontweight="bold")
    ax.text(4.0, 2.85, r"Differential: $z_{\mathrm{diff}} = (W_1 f) \odot g - f \odot (W_2 g)$", ha="center", va="center", fontsize=8.5, color="#111111")
    ax.text(4.0, 2.50, r"Multiplicative: $z_{\mathrm{mult}} = (W_m f) \odot (W_m g)$  |  Skip: $[f \parallel g]$", ha="center", va="center", fontsize=8.0, color="#333333")
    ax.text(4.0, 2.15, "Projection + LayerNorm + GELU", ha="center", va="center", fontsize=8.0, fontstyle="italic", color="#222222")

    draw_arrow(ax, 4.0, 1.8, 4.0, 1.2, "[B, H]")

    # 6. Classifier Head
    draw_block(
        ax, 2.2, 0.5, 3.6, 0.7,
        "Sentiment Classifier Head",
        "Linear(H, 3) ──► Logits [B, 3] (Neg/Neu/Pos)",
        fill="#000000", edge="#000000", text_color="#FFFFFF", subtitle_color="#EAEAEA"
    )

    pdf_path = export_dir / "hirota_binn_architecture.pdf"
    png_path = export_dir / "hirota_binn_architecture.png"

    plt.tight_layout()
    plt.savefig(pdf_path, format="pdf", bbox_inches="tight")
    plt.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated: {pdf_path}")
    print(f"Generated: {png_path}")

if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    default_export_dir = script_dir.parent / "exports"
    plot_hirota_architecture(default_export_dir)
