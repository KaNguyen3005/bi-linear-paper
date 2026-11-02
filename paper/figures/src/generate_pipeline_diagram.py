# paper/figures/src/generate_pipeline_diagram.py
import matplotlib
matplotlib.use("Agg")  # Non-interactive headless backend
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path

def draw_stage_box(ax, x, y, width, height, title, items, fill_color="#F8F8F8", edge_color="#111111"):
    """Draw a clean publication-standard rounded box with a title and bullet items."""
    box = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor=fill_color,
        edgecolor=edge_color,
        linewidth=1.4
    )
    ax.add_patch(box)

    # Title Banner
    ax.text(
        x + width / 2.0, y + height - 0.28, title,
        ha="center", va="center",
        fontsize=10.5, fontweight="bold", color="#000000"
    )

    # Dividing line under title
    ax.plot([x + 0.1, x + width - 0.1], [y + height - 0.5, y + height - 0.5], color=edge_color, lw=0.9)

    # Content lines
    line_y = y + height - 0.8
    for item in items:
        ax.text(
            x + 0.15, line_y, item,
            ha="left", va="center",
            fontsize=8.5, color="#222222"
        )
        line_y -= 0.32

def draw_arrow(ax, x_start, y_start, x_end, y_end, label=""):
    """Draw a clean solid connecting arrow between pipeline stages."""
    ax.annotate(
        "",
        xy=(x_end, y_end), xycoords="data",
        xytext=(x_start, y_start), textcoords="data",
        arrowprops=dict(
            arrowstyle="-|>",
            color="#111111",
            lw=1.5,
            mutation_scale=14
        )
    )
    if label:
        ax.text(
            (x_start + x_end) / 2.0, (y_start + y_end) / 2.0 + 0.18, label,
            ha="center", va="bottom",
            fontsize=8.0, fontstyle="italic", color="#333333"
        )

def generate_diagram(output_dir: Path):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(13.0, 4.2), dpi=300)
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    # Stage 1: Raw Data Ingestion
    draw_stage_box(
        ax, 0.4, 0.8, 2.5, 2.6,
        "1. Raw Corpus",
        [
            "Dataset: UIT-VSFC",
            "Splits: Train / Val / Test",
            'Sample: "thầy dạy rất tốt!"',
            "Sentiment: 2 (Positive)",
            "Topic: 0 (Lecturer)"
        ],
        fill_color="#FAFAFA"
    )

    draw_arrow(ax, 2.9, 2.1, 3.6, 2.1, "Raw text")

    # Stage 2: Normalization & Tokenization
    draw_stage_box(
        ax, 3.6, 0.8, 2.7, 2.6,
        "2. Preprocessing",
        [
            "• Lowercasing",
            "• Punctuation padding: ' ! '",
            "• Whitespace collapse",
            "• Whitespace Tokenization",
            'Tokens: ["thầy", "dạy",',
            '         "rất", "tốt", "!"]'
        ],
        fill_color="#F2F2F2"
    )

    draw_arrow(ax, 6.3, 2.1, 7.0, 2.1, "Tokens")

    # Stage 3: Vocabulary & Numericalization
    draw_stage_box(
        ax, 7.0, 0.8, 2.6, 2.6,
        "3. Vocabulary",
        [
            "• Built from Train split",
            "• Filter: min_freq ≥ 2",
            "• Special: <pad>:0, <unk>:1",
            "• Token-to-Index encode",
            'Token IDs: [45, 12,',
            '            89, 102, 14]'
        ],
        fill_color="#EBEBEB"
    )

    draw_arrow(ax, 9.6, 2.1, 10.3, 2.1, "Token IDs")

    # Stage 4: PyTorch Batching & Collation
    draw_stage_box(
        ax, 10.3, 0.8, 2.4, 2.6,
        "4. Batch Collation",
        [
            "• PyTorch UITVSFCDataset",
            "• Truncate to max_len (128)",
            "• Dynamic batch padding",
            "Tensors to GPU/Model:",
            "• input_ids: [B, L_batch]",
            "• lengths:   [B]",
            "• labels:    [B]"
        ],
        fill_color="#FFFFFF",
        edge_color="#000000"
    )

    # Subtitle / Figure Caption at the top
    ax.text(
        6.5, 3.85,
        "Figure 1: End-to-end Vietnamese Student Feedback (UIT-VSFC) Data Preprocessing & PyTorch Batching Pipeline",
        ha="center", va="center",
        fontsize=10.5, fontweight="semibold", color="#111111"
    )

    pdf_path = output_dir / "data_pipeline.pdf"
    png_path = output_dir / "data_pipeline.png"

    plt.tight_layout()
    plt.savefig(pdf_path, format="pdf", bbox_inches="tight")
    plt.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Generated: {pdf_path}")
    print(f"Generated: {png_path}")
    return pdf_path, png_path

if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    default_export_dir = script_dir.parent / "exports"
    generate_diagram(default_export_dir)
