# LaTeX TikZ Architecture Diagram (Style 1: Keras Table Style) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create publication-grade LaTeX TikZ vector diagrams for the Proposed Hirota-BiNN architecture (and the Lecturer CNN reference model) matching the Keras table layout (Style 1), compile them to vector PDFs, and clean up obsolete Draw.io files.

**Architecture:** TikZ vector scripts using `standalone` class and structured tabular nodes (`\usepackage[table]{xcolor}`, `\usetikzlibrary{positioning, arrows.meta, calc}`) that render solid black title headers and subdivided `Input shape` / `Output shape` rows with orthogonal directed arrows.

**Tech Stack:** LaTeX, TikZ (`standalone`, `arrows.meta`, `positioning`, `calc`), `pdflatex` compiler, Git.

**Spec:** `docs/superpowers/specs/2026-11-02-hirota-binn-architecture-design.md` and user-approved Style 1 design.

## Global Constraints
- Must match Keras `plot_model` visual hierarchy (Style 1): solid black header with bold white text `layer_name (Class)`, white split body showing `Input shape` and `Output shape`.
- Diagrams must compile cleanly with `pdflatex` without errors or missing packages.
- Must be modular: can be compiled directly as standalone vector PDFs or included inside a paper manuscript via `\input{...}`.
- Remove obsolete Draw.io diagrams (`paper/figures/src/*.drawio`) per user request.
- Strictly adhere to the Global Test File Cleanup Policy: any temporary test scripts created for verification must be deleted immediately after verification.

## Review Focus
1. **Compilation Independence:** Standalone compilation must produce vector PDFs in `paper/figures/exports/` without requiring external image assets.
2. **Dimension Precision:** Input and output shapes in the Hirota-BiNN TikZ diagram must match the PyTorch `torchinfo` model reflection exactly (`[None, 24]`, `[None, 24, 128]`, `[None, 128]`, `[None, 3]`).
3. **Manuscript Embeddability:** Code must support embedding into an overarching IEEE/ACM LaTeX paper template without macro collisions.
4. **Branching Clarity:** Forward and backward pooling branches (and deep vs skip CNN branches) must separate and merge cleanly into the Hirota bilinear fusion node without overlapping arrow paths.
5. **Clean Working Tree:** Obsolete `.drawio` source files must be removed, leaving only the LaTeX sources in `paper/figures/src/` and compiled vector PDFs in `paper/figures/exports/`.

---

### Task 1: Clean Up Obsolete Draw.io Files

**Files:**
- Delete: `paper/figures/src/hirota_binn_architecture.drawio`
- Delete: `paper/figures/src/lecturer_cnn_hirota.drawio`

**Interfaces:**
- Consumes: Existing Draw.io diagrams in `paper/figures/src/`.
- Produces: Cleaned `paper/figures/src/` directory ready for LaTeX TikZ sources.

- [x] **Step 1: Check existing drawio files**
Run: `git status --short paper/figures/src/`

- [x] **Step 2: Remove obsolete Draw.io diagram files**
Run:
```powershell
git rm -f paper/figures/src/hirota_binn_architecture.drawio paper/figures/src/lecturer_cnn_hirota.drawio
```

- [x] **Step 3: Commit removal of obsolete diagram files**
```bash
git commit -m "chore(paper): remove obsolete Draw.io diagram files in favor of LaTeX TikZ"
```

---

### Task 2: Implement Proposed Hirota-BiNN Architecture in LaTeX TikZ

**Files:**
- Create: `paper/figures/src/hirota_binn_architecture.tex`

**Interfaces:**
- Consumes: Model layer specifications and tensor shapes from `src/models/hirota_binn.py` and `docs/hirota_binn_architecture.md`.
- Produces: Standalone and embeddable LaTeX TikZ diagram rendering the Hirota-BiNN architecture in Style 1.

- [x] **Step 1: Write `paper/figures/src/hirota_binn_architecture.tex`**
Create the standalone TikZ file containing:
- Documentclass: `\documentclass[tikz, border=10pt]{standalone}`
- Packages: `\usepackage[table]{xcolor}`, `\usepackage{tikz}`, `\usetikzlibrary{positioning, arrows.meta, calc}`
- Custom node style macro `\kerasnode` rendering:
  - Header: Black background, white bold text: `layer_name (Class)`
  - Body: Split two-column table with thin borders: `Input shape: ...` & `Output shape: ...`
- Layers included:
  1. `input_ids (InputLayer)`: `Output shape: (None, 24)`
  2. `embedding (Embedding)`: `Input: (None, 24) | Output: (None, 24, 128)`
  3. `bilstm (Bidirectional-LSTM)`: `Input: (None, 24, 128) | Output: (None, 24, 256)`
  4. `forward_pooling (MaskedMeanPooling)`: `Input: (None, 24, 128) | Output: (None, 128)`
  5. `backward_pooling (MaskedMeanPooling)`: `Input: (None, 24, 128) | Output: (None, 128)`
  6. `hirota_bilinear_fusion (HirotaBilinearFusion)`: `Input: [(None, 128), (None, 128)] | Output: (None, 128)`
  7. `classifier (Dense)`: `Input: (None, 128) | Output: (None, 3)`
- Connections: Directed orthogonal arrows with `{Stealth[scale=1.2]}` arrowheads.

- [x] **Step 2: Commit TikZ implementation**
```bash
git add paper/figures/src/hirota_binn_architecture.tex
git commit -m "feat(paper): add Proposed Hirota-BiNN architecture diagram in LaTeX TikZ (Style 1)"
```

---

### Task 3: Implement Lecturer 1D-CNN Architecture in LaTeX TikZ

**Files:**
- Create: `paper/figures/src/lecturer_cnn_architecture.tex`

**Interfaces:**
- Consumes: The reference model structure from the user's uploaded image.
- Produces: Exact LaTeX TikZ replication of the lecturer's 1D-CNN + Hirota Bilinear model.

- [x] **Step 1: Write `paper/figures/src/lecturer_cnn_architecture.tex`**
Create the standalone TikZ file containing:
- Documentclass: `\documentclass[tikz, border=10pt]{standalone}`
- Packages: `\usepackage[table]{xcolor}`, `\usepackage{tikz}`, `\usetikzlibrary{positioning, arrows.meta, calc}`
- Layers included:
  1. `input_layer (InputLayer)`: `Output shape: (None, 256, 1)`
  2. `conv1d (Conv1D)`: `Input: (None, 256, 1) | Output: (None, 256, 16)`
  3. `max_pooling1d (MaxPooling1D)`: `Input: (None, 256, 16) | Output: (None, 128, 16)`
  4. `conv1d_1 (Conv1D)`: `Input: (None, 128, 16) | Output: (None, 128, 32)`
  5. `max_pooling1d_1 (MaxPooling1D)`: `Input: (None, 128, 32) | Output: (None, 64, 32)`
  6. `flatten_1 (Flatten)`: `Input: (None, 64, 32) | Output: (None, 2048)`
  7. `flatten (Flatten)`: `Input: (None, 128, 16) | Output: (None, 2048)` (parallel skip from `max_pooling1d`)
  8. `hirota_bilinear (HirotaBilinear)`: `Input: [(None, 2048), (None, 2048)] | Output: (None, 32)`
  9. `dense (Dense)`: `Input: (None, 32) | Output: (None, 32)`
  10. `dense_1 (Dense)`: `Input: (None, 32) | Output: (None, 1)`
- Connections matching the exact layout of the reference image.

- [x] **Step 2: Commit Lecturer CNN TikZ implementation**
```bash
git add paper/figures/src/lecturer_cnn_architecture.tex
git commit -m "feat(paper): add Lecturer CNN reference diagram in LaTeX TikZ (Style 1)"
```

---

### Task 4: Compile TikZ Diagrams to Vector PDFs & Verify

**Files:**
- Create: `paper/figures/exports/hirota_binn_architecture.pdf`
- Create: `paper/figures/exports/lecturer_cnn_architecture.pdf`

**Interfaces:**
- Consumes: `pdflatex` compiler and `.tex` source files.
- Produces: Crisp, vector-quality PDF figures in `paper/figures/exports/`.

- [x] **Step 1: Compile `hirota_binn_architecture.tex`**
Run:
```powershell
pdflatex -interaction=nonstopmode -output-directory=paper/figures/exports paper/figures/src/hirota_binn_architecture.tex
```
Expected: Exit code 0, `paper/figures/exports/hirota_binn_architecture.pdf` generated.

- [x] **Step 2: Compile `lecturer_cnn_architecture.tex`**
Run:
```powershell
pdflatex -interaction=nonstopmode -output-directory=paper/figures/exports paper/figures/src/lecturer_cnn_architecture.tex
```
Expected: Exit code 0, `paper/figures/exports/lecturer_cnn_architecture.pdf` generated.

- [x] **Step 3: Clean auxiliary compiler artifacts (.aux, .log)**
Remove compiler auxiliary files (`*.aux`, `*.log`) from `paper/figures/exports/`, preserving only `.pdf` and `.gitkeep`.
Run:
```powershell
Remove-Item paper/figures/exports/*.aux, paper/figures/exports/*.log -Force
```

- [x] **Step 4: Commit generated vector PDFs**
```bash
git add paper/figures/exports/*.pdf
git commit -m "build(paper): compile LaTeX TikZ architecture diagrams to publication vector PDFs"
```

---

### Task 5: Update Documentation with LaTeX Embedding Instructions

**Files:**
- Modify: `docs/hirota_binn_architecture.md`

**Interfaces:**
- Consumes: Compiled TikZ diagrams and usage examples.
- Produces: Updated markdown documentation explaining how to compile standalone and how to include `\input{...}` or `\includegraphics{...}` in a paper manuscript.

- [x] **Step 1: Add LaTeX embedding guide to `docs/hirota_binn_architecture.md`**
Include:
- Method 1: Direct manuscript inclusion via `\input{paper/figures/src/hirota_binn_architecture.tex}`
- Method 2: Vector graphic inclusion via `\includegraphics[width=\linewidth]{paper/figures/exports/hirota_binn_architecture.pdf}`
- Required LaTeX preamble packages (`tikz`, `xcolor` with `table`, `arrows.meta`, `calc`, `positioning`).

- [x] **Step 2: Commit documentation update**
```bash
git add docs/hirota_binn_architecture.md
git commit -m "docs(paper): document LaTeX TikZ architecture diagram and paper embedding methods"
```
