# Data Pipeline Flow Diagram Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create an automated, reproducible generator that renders a publication-grade, black-and-white (monochrome) vector diagram of the UIT-VSFC data pipeline and stores source and exported assets in dedicated `paper/figures/` directories.

**Architecture:** A standalone Python script using `matplotlib` renders a crisp, high-resolution vector PDF and 300+ DPI PNG showing the complete data flow (Raw Input → Preprocessor/Tokenizer → Vocabulary Numericalization → PyTorch Dataset/DataLoader Dynamic Collation). The script is placed in `paper/figures/src/` and verified with automated unit tests in `tests/test_paper_figures.py`.

**Tech Stack:** Python 3.12, Matplotlib (vector rendering engine `pdf` / `png`), Pytest.

**Spec:** [`docs/superpowers/specs/2026-10-31-data-pipeline-design.md`](file:///e:/2027/NCKH/Bi-Linear%20Paper/docs/superpowers/specs/2026-10-31-data-pipeline-design.md)

## Global Constraints

- **Color Palette:** Strict monochrome / grayscale suitable for IEEE/ACM academic printing (pure black `#000000`, dark gray `#333333`, light fill `#F5F5F5` / `#EBEBEB`, and pure white `#FFFFFF`).
- **Vector Quality:** Must export `.pdf` (lossless vector for LaTeX `\includegraphics`) and `.png` (300 DPI for quick preview/web rendering).
- **Directory Structure:** Source generation script lives in `paper/figures/src/`, rendered assets live in `paper/figures/exports/`.
- **Reproducibility:** The generator must run headlessly (`matplotlib.use('Agg')`) without requiring an active GUI display.

## Review Focus

1. **Headless Execution:** Generator must use the `'Agg'` backend to avoid crashing on headless CI or remote servers without display servers.
2. **Font & Text Boundary Clipping:** Text labels with subscripts or multiple lines must not bleed outside bounding boxes or get clipped by figure margins (`bbox_inches='tight'`).
3. **Data Pipeline Accuracy:** Diagram stage names and tensor dimensions must accurately match our implemented codebase (`[B, L]`, `<pad>: 0`, `<unk>: 1`, sentiment labels `[B]`).
4. **Valid File Outputs:** Generator must produce non-empty files (> 10KB) with valid PDF/PNG headers.
5. **Standalone Execution:** Running `python paper/figures/src/generate_pipeline_diagram.py` directly from CLI must exit cleanly with code 0.

---

### Task 1: Setup Figure Directories and Verification Test Suite

**Files:**
- Create: `paper/figures/src/.gitkeep`
- Create: `paper/figures/exports/.gitkeep`
- Test: `tests/test_paper_figures.py`

**Interfaces:**
- Consumes: None
- Produces: Test harness expecting `paper/figures/src/generate_pipeline_diagram.py` and checking exports `paper/figures/exports/data_pipeline.pdf` and `paper/figures/exports/data_pipeline.png`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_paper_figures.py
from pathlib import Path
import subprocess
import sys

def test_pipeline_diagram_generation():
    repo_root = Path(__file__).resolve().parent.parent
    src_script = repo_root / "paper" / "figures" / "src" / "generate_pipeline_diagram.py"
    export_dir = repo_root / "paper" / "figures" / "exports"
    pdf_path = export_dir / "data_pipeline.pdf"
    png_path = export_dir / "data_pipeline.png"

    assert src_script.exists(), f"Generator script {src_script} does not exist"

    # Execute generator script
    result = subprocess.run([sys.executable, str(src_script)], capture_output=True, text=True)
    assert result.returncode == 0, f"Generator failed with error: {result.stderr}"

    # Verify exported assets exist and are non-empty
    assert pdf_path.exists(), f"PDF output {pdf_path} was not created"
    assert pdf_path.stat().st_size > 5000, "PDF output is suspiciously small or empty"

    assert png_path.exists(), f"PNG output {png_path} was not created"
    assert png_path.stat().st_size > 5000, "PNG output is suspiciously small or empty"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_paper_figures.py -v`
Expected: FAIL with `AssertionError: Generator script ... does not exist`

- [ ] **Step 3: Create directory structure**

Create directories:
- `paper/figures/src/`
- `paper/figures/exports/`

- [ ] **Step 4: Commit**

```bash
git add paper/figures/ tests/test_paper_figures.py
git commit -m "test: add test harness for paper figure generation"
```

---

### Task 2: Implement Academic Monochrome Diagram Generator

**Files:**
- Create: `paper/figures/src/generate_pipeline_diagram.py`
- Test: `tests/test_paper_figures.py`

**Interfaces:**
- Consumes: `matplotlib.pyplot`, `matplotlib.patches`, `pathlib.Path`
- Produces: `generate_diagram(output_dir: Path) -> Tuple[Path, Path]` producing `data_pipeline.pdf` and `data_pipeline.png`.

- [ ] **Step 1: Implement `generate_pipeline_diagram.py`**

```python
# paper/figures/src/generate_pipeline_diagram.py
import matplotlib
matplotlib.use("Agg")  # Non-interactive headless backend
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Arrow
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
```

- [ ] **Step 2: Run test to verify it passes**

Run: `pytest tests/test_paper_figures.py -v`
Expected: PASS with 1 passed test.

- [ ] **Step 3: Commit**

```bash
git add paper/figures/src/generate_pipeline_diagram.py tests/test_paper_figures.py
git commit -m "feat(paper): add data pipeline monochrome diagram generator"
```

---

### Task 3: Execution and Visual Inspection of Generated Assets

**Files:**
- Create: `paper/figures/exports/data_pipeline.pdf`
- Create: `paper/figures/exports/data_pipeline.png`

**Interfaces:**
- Consumes: `paper/figures/src/generate_pipeline_diagram.py`
- Produces: Final publication assets in `paper/figures/exports/`.

- [ ] **Step 1: Execute generator directly from CLI**

Run: `python paper/figures/src/generate_pipeline_diagram.py`
Expected:
`Generated: .../paper/figures/exports/data_pipeline.pdf`
`Generated: .../paper/figures/exports/data_pipeline.png`

- [ ] **Step 2: Run the full test suite to guarantee regression-free status**

Run: `pytest tests/ -v`
Expected: All tests pass (including existing `test_preprocessor.py`, `test_vocab.py`, `test_dataset.py`, and `test_paper_figures.py`).

- [ ] **Step 3: Commit the generated figure assets**

```bash
git add paper/figures/exports/
git commit -m "docs(paper): render initial black-and-white data pipeline figures"
```
