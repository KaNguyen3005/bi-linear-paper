# Hirota-BiNN 6-Page Conference Research Paper Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Author, format, and compile a publication-grade 6-page conference research paper (`paper/sn-article.pdf`) introducing the Hirota Bilinear Neural Network (Hirota-BiNN) for Vietnamese educational sentiment analysis using the Springer Nature template and `Master-cai/Research-Paper-Writing-Skills` standards.

**Architecture:** A modular LaTeX manuscript divided into discrete section files (`sections/01_introduction.tex` through `05_conclusion.tex`) coordinated by `sn-article.tex`, incorporating publication-ready vector figures (`hirota_binn_architecture.pdf`), empirical benchmark results (`results/table.tex`), linguistic corpus analysis of UIT-VSFC, and a curated BibTeX bibliography.

**Tech Stack:** LaTeX2e, MiKTeX (`pdflatex`, `bibtex`), Springer Nature class (`sn-jnl.cls`), TikZ / PGF, Python 3.12, Git.

**Spec:** [`docs/superpowers/specs/2026-11-06-hirota-binn-conference-paper-design.md`](file:///e:/2027/NCKH/Bi-Linear%20Paper/docs/superpowers/specs/2026-11-06-hirota-binn-conference-paper-design.md)

## Global Constraints

- **Page Limit:** Strictly 6 pages total including title, abstract, figures, tables, and references.
- **Template:** Springer Nature single-column (`sn-jnl.cls` with `pdflatex,sn-mathphys-num`).
- **Nomenclature:** Exactly `Hirota-BiNN (Base)`, `Hirota-BiNN (Proposed)`, `SimpleRNN`, `LSTM`, and `Transformer`.
- **Metric Veracity:** Accuracy (90.46%), Macro-F1 (76.32%), Latency (0.07 ms), Throughput (14,177.1), Params (592,771) must match `results/summary.csv` verbatim.
- **Writing Standards:** Strictly adhere to [`Master-cai/Research-Paper-Writing-Skills`](https://github.com/Master-cai/Research-Paper-Writing-Skills) (one message per paragraph, topic sentence upfront, claim-evidence mapping, reviewer-facing defense).

## Review Focus

1. **Page Count Boundary:** The final compiled PDF must not exceed 6 pages, nor leave awkward whitespace (e.g., stopping prematurely at 5.2 pages).
2. **Vietnamese Linguistic Analysis:** Section 4.1 must provide tangible corpus insights (token lengths, class skew, colloquial abbreviations, negation words) to satisfy the supervisor's explicit directive.
3. **Mathematical Formulations:** Hirota continuous differential operator $D_x(f \cdot g) = f_x g - f g_x$ and discrete neural parameterization ($\mathbf{z}_{\text{diff}}$, $\mathbf{z}_{\text{mult}}$, $\mathbf{z}_{\text{skip}}$) must be mathematically sound and notationally consistent.
4. **Figure & Table References:** All figures and tables must be explicitly referenced in the body text (`Figure~\ref{...}`, `Table~\ref{...}`) before or adjacent to their appearance.
5. **No Broken Citations:** Clean `bibtex` pass with zero `[?]` references.

---

### Task 1: Manuscript Modularization, Preamble & BibTeX Database

**Files:**
- Create: `paper/references.bib`
- Create: `paper/sections/.gitkeep`
- Modify: `paper/sn-article.tex`

**Interfaces:**
- Consumes: `paper/sn-article.tex`, `paper/sn-jnl.cls`
- Produces: `paper/references.bib`, modular `sn-article.tex` structure compiling cleanly without errors.

- [ ] **Step 1: Create `paper/references.bib` with curated citations**
Include foundational citations: UIT-VSFC dataset (Nguyen et al., 2018), Hirota's original bilinear paper (Hirota, 1971), Bilinear/Tensor fusion in NLP/CV (Fukui et al., 2016; Ben-younes et al., 2017), LSTM (Hochreiter & Schmidhuber, 1997), Transformer (Vaswani et al., 2017), and recent educational sentiment analysis literature.

- [ ] **Step 2: Update `paper/sn-article.tex` preamble and modular structure**
Keep author: Nguyen Minh Tuan (`minhtuan@ptit.edu.vn`), Posts and Telecommunications Institute of Technology. Set title to: `Hirota-BiNN: A Bilinear Differential Recurrent Network for Low-Resource Educational Sentiment Analysis`. Replace monolithic body with `\input{sections/01_introduction.tex}`, `\input{sections/02_related_work.tex}`, etc. Set bibliography to `\bibliography{references}`.

- [ ] **Step 3: Test compilation with pdflatex and bibtex**
Run:
```powershell
cd "E:\2027\NCKH\Bi-Linear Paper\paper"
pdflatex -interaction=nonstopmode sn-article.tex
bibtex sn-article
pdflatex -interaction=nonstopmode sn-article.tex
```
Expected: Clean PDF generation (`sn-article.pdf`), exit code 0.

- [ ] **Step 4: Commit**
```powershell
git add paper/references.bib paper/sn-article.tex
git commit -m "chore(paper): modularize LaTeX manuscript and configure BibTeX database"
```

---

### Task 2: Frontmatter & Section 1: Introduction

**Files:**
- Create: `paper/sections/01_introduction.tex`
- Modify: `paper/sn-article.tex` (abstract and keywords)

**Interfaces:**
- Consumes: `docs/superpowers/specs/2026-11-06-hirota-binn-conference-paper-design.md`, `references.bib`
- Produces: Abstract, keywords, and Section 1 (Introduction) with motivation, technical challenge, and 3 explicit contributions.

- [ ] **Step 1: Write Abstract and Keywords**
Draft a 160-word abstract following the 4-element structure from `Research-Paper-Writing-Skills`: (1) Task context & value, (2) Core challenge of linear concatenation in BiRNNs, (3) Proposed Hirota bilinear differential token fusion, (4) Empirical results on UIT-VSFC (90.46% Acc, 76.32% Macro-F1, 0.07 ms latency). Keywords: *Bilinear Neural Networks, Hirota Operator, Sentiment Analysis, Low-Resource NLP, Student Feedback*.

- [ ] **Step 2: Write Section 1: Introduction**
Implement with 4 focused paragraphs (one message per paragraph):
  1. *Task & educational significance:* Student feedback sentiment analysis in academic quality assurance; colloquial Vietnamese nuances.
  2. *Deficiency of existing architectures:* Standard BiRNNs use linear concatenation $[\vec{f} \,\|\, \vec{g}]$, failing to model non-linear opposing context and destructive interference (e.g. contrastive connectors *"tuy nhiên", "nhưng"*).
  3. *Our solution & intuition:* Introducing the Hirota bilinear differential operator to model non-linear cross-directional token interactions through antisymmetric differential and symmetric multiplicative channels.
  4. *Bulleted contributions:*
     - Theoretical adaptation of continuous Hirota bilinear differential operator into discrete neural NLP.
     - Dual architectural exploration: sequence-level `Hirota-BiNN (Base)` and token-level attentive `Hirota-BiNN (Proposed)`.
     - Rigorous linguistic analysis and empirical validation on UIT-VSFC achieving state-of-the-art Macro-F1 while retaining edge-level 0.07 ms latency.

- [ ] **Step 3: Compile and verify PDF**
Run `pdflatex` on `paper/sn-article.tex` and verify Section 1 renders cleanly without overflow, fitting on Page 1.

- [ ] **Step 4: Commit**
```powershell
git add paper/sections/01_introduction.tex paper/sn-article.tex
git commit -m "feat(paper): draft Abstract and Section 1 Introduction"
```

---

### Task 3: Section 2: Related Work & Section 3: Methodology

**Files:**
- Create: `paper/sections/02_related_work.tex`
- Create: `paper/sections/03_methodology.tex`

**Interfaces:**
- Consumes: `docs/superpowers/specs/2026-11-06-hirota-binn-conference-paper-design.md`, `paper/figures/exports/hirota_binn_architecture.pdf`
- Produces: Section 2 (Related Work) and Section 3 (Methodology with math formulations and Figure 1).

- [ ] **Step 1: Write Section 2: Related Work**
  - *2.1 Educational Sentiment Analysis & Vietnamese NLP:* Review UIT-VSFC, CNN/LSTM baselines, and data sparsity challenges.
  - *2.2 Bilinear Pooling & Differential Operators:* Contrast with tensor bilinear pooling (MCB, MLB) and explain why differential bilinear modeling is well-suited for opposing contextual flows.

- [ ] **Step 2: Write Section 3: Hirota Bilinear Neural Network Architecture**
  - *3.1 Hirota Bilinear Operator Formulation:* State continuous definition $D_x(f \cdot g) = f_x g - f g_x$. Detail discrete neural parameterization: $\mathbf{z}_{\text{diff}} = (\mathbf{W}_1 \mathbf{f}) \odot \mathbf{g} - \mathbf{f} \odot (\mathbf{W}_2 \mathbf{g})$, $\mathbf{z}_{\text{mult}} = (\mathbf{W}_m^f \mathbf{f}) \odot (\mathbf{W}_m^g \mathbf{g})$, and $\mathbf{z}_{\text{skip}} = [\mathbf{f} \,\|\, \mathbf{g}]$.
  - *3.2 Base vs. Proposed Architecture:* Contrast sequence-level `Hirota-BiNN (Base)` with token-level attentive `Hirota-BiNN (Proposed)`. Formulate self-attentive pooling over valid token lengths.
  - *3.3 Figure 1 Integration:* Embed `\includegraphics[width=\linewidth]{figures/exports/hirota_binn_architecture.pdf}` with descriptive caption.
  - *3.4 Complexity & Inference Efficiency:* Detail parameter count (592k) and $O(L)$ linear sequential time complexity.

- [ ] **Step 3: Compile and verify PDF**
Compile `paper/sn-article.tex`, verifying that Figure 1 and mathematical equations render crisply without overflowing column bounds.

- [ ] **Step 4: Commit**
```powershell
git add paper/sections/02_related_work.tex paper/sections/03_methodology.tex
git commit -m "feat(paper): draft Section 2 Related Work and Section 3 Methodology with Figure 1"
```

---

### Task 4: Section 4: Linguistic Data Analysis & Experimental Evaluation

**Files:**
- Create: `paper/sections/04_experiments.tex`
- Embed: `results/table.tex` (adapted with standardized model nomenclature)

**Interfaces:**
- Consumes: `results/table.tex`, `results/summary.csv`, UIT-VSFC dataset statistics from `src/data/dataset.py`
- Produces: Section 4 with comprehensive linguistic corpus analysis, experimental protocol, Table 1, and in-depth discussion.

- [ ] **Step 1: Write 4.1 Linguistic Data Analysis of UIT-VSFC**
Directly address the supervisor's instruction with deep language data analysis:
  - Corpus breakdown: 16,175 samples (Train: 11,426, Val: 1,583, Test: 3,166).
  - Class distribution skew: Positive (54.5%), Negative (38.5%), Neutral (7.0%). Note that the tiny neutral class presents the primary classification hurdle.
  - Colloquial language patterns: Vietnamese teencode/abbreviations (*"ko/k"*, *"đc"*, *"th"*), sentiment-flipping negation particles (*"không", "chẳng", "chưa"*), and multi-clause contrastive feedback (*"giảng viên nhiệt tình nhưng bài tập quá nhiều"*).

- [ ] **Step 2: Write 4.2 Experimental Setup & Baselines**
Document 50-epoch protocol, Adam optimizer ($\eta = 10^{-3}$, $\beta_1=0.9, \beta_2=0.999$), batch size 64, categorical cross-entropy, gradient clipping norm 5.0. Define baselines (`SimpleRNN`, `LSTM`, `Transformer`).

- [ ] **Step 3: Integrate Table 1 and Write 4.3 Benchmark Results**
Integrate Table 1 showing Accuracy, Macro-Precision, Macro-Recall, Macro-F1, Latency, Throughput, Train Time, and Params. Highlight Macro-F1 progression: SimpleRNN (75.05%) $\rightarrow$ LSTM (75.63%) $\rightarrow$ Hirota-BiNN (Base) (75.91%) $\rightarrow$ Hirota-BiNN (Proposed) (76.32%).

- [ ] **Step 4: Write 4.4 In-Depth Discussion & Inductive Bias**
Explain why `Hirota-BiNN (Proposed)` outperforms `Transformer` (74.58%) by +1.74% Macro-F1: self-attention requires massive pre-training data to establish token relational bias, whereas Hirota bilinear differential operators enforce a sharp inductive bias for contrastive token collisions with only 592k parameters.

- [ ] **Step 5: Compile and verify PDF**
Ensure Table 1 and all subsections compile cleanly.

- [ ] **Step 6: Commit**
```powershell
git add paper/sections/04_experiments.tex
git commit -m "feat(paper): draft Section 4 with linguistic data analysis and benchmark results"
```

---

### Task 5: Section 5: Conclusion & 6-Page Layout Calibration

**Files:**
- Create: `paper/sections/05_conclusion.tex`
- Modify: `paper/sn-article.tex` (spacing and page layout tuning)

**Interfaces:**
- Consumes: All preceding section files
- Produces: Complete 6-page compiled PDF document `paper/sn-article.pdf`.

- [ ] **Step 1: Write Section 5: Conclusion & Future Work**
Summarize key contributions: formulation of the discrete Hirota bilinear operator, empirical validation on UIT-VSFC, and edge viability (0.07 ms latency). Suggest future avenues: aspect-based sentiment and multimodal feedback analysis.

- [ ] **Step 2: Full compilation pass**
Run full compilation sequence:
```powershell
cd "E:\2027\NCKH\Bi-Linear Paper\paper"
pdflatex -interaction=nonstopmode sn-article.tex
bibtex sn-article
pdflatex -interaction=nonstopmode sn-article.tex
pdflatex -interaction=nonstopmode sn-article.tex
```

- [ ] **Step 3: Strict 6-page calibration check**
Inspect page count of `paper/sn-article.pdf` using PowerShell or pdfinfo:
```powershell
$pdfBytes = [System.IO.File]::ReadAllBytes("E:\2027\NCKH\Bi-Linear Paper\paper\sn-article.pdf")
$pdfText = [System.Text.Encoding]::ASCII.GetString($pdfBytes)
$pageMatches = [regex]::Matches($pdfText, "/Type\s*/Page[^s]")
Write-Output "Total PDF Pages: $($pageMatches.Count)"
```
Adjust paragraph spacing, vertical skips (`\vspace`), or table sizing so the document ends precisely on **Page 6** without overflowing to Page 7 or stranding blank sections.

- [ ] **Step 4: Commit**
```powershell
git add paper/sections/05_conclusion.tex paper/sn-article.tex
git commit -m "feat(paper): complete Section 5 and calibrate 6-page layout"
```

---

### Task 6: Reviewer-Facing Adversarial Self-Review

**Files:**
- Verify: Full compiled manuscript `paper/sn-article.pdf`
- Reference: `Master-cai/Research-Paper-Writing-Skills/research-paper-writing/references/paper-review.md`

**Interfaces:**
- Consumes: `paper/sn-article.pdf`, `paper-review.md`
- Produces: Verification assessment across the 5 reviewer dimensions.

- [ ] **Step 1: Run five-dimension paper review**
  1. *Contribution:* Is the theoretical novelty of Hirota operator clear?
  2. *Writing clarity:* Does every paragraph obey one-message-per-paragraph?
  3. *Experimental strength:* Are baseline models compared fairly under identical protocol?
  4. *Evaluation completeness:* Are latency, throughput, and parameter efficiency reported alongside accuracy and Macro-F1?
  5. *Linguistic depth:* Does Section 4.1 thoroughly analyze the Vietnamese language characteristics per the supervisor's instructions?

- [ ] **Step 2: Final git status check and clean build**
Verify no lingering temporary or untracked scratch files remain.
