# Hirota-BiNN Architecture (Sequential Backbone + Hirota Bilinear Fusion)

## 1. Mathematical Formulation

The Hirota Bilinear interaction layer models bidirectional context interaction through Hirota's bilinear differential operator:
$$D_x(f \cdot g) = \left.\left(\frac{\partial}{\partial x} - \frac{\partial}{\partial x'}\right) f(x) g(x')\right|_{x'=x} = f_x g - f g_x$$

In our neural network parameterization:
1. **Differential Term ($\mathbf{z}_{\text{diff}}$):**
   $$\mathbf{z}_{\text{diff}} = (\mathbf{W}_1 \mathbf{f}) \odot \mathbf{g} - \mathbf{f} \odot (\mathbf{W}_2 \mathbf{g})$$
2. **Symmetric Multiplicative Term ($\mathbf{z}_{\text{mult}}$):**
   $$\mathbf{z}_{\text{mult}} = (\mathbf{W}_m^f \mathbf{f}) \odot (\mathbf{W}_m^g \mathbf{g})$$
3. **Linear Skip Term ($\mathbf{z}_{\text{skip}}$):**
   $$\mathbf{z}_{\text{skip}} = [\mathbf{f} \,\|\, \mathbf{g}]$$
4. **Fusion Projection & Regularization:**
   $$\mathbf{h}_{\text{fused}} = \text{Dropout}\left(\text{GELU}\left(\text{LayerNorm}\left(\mathbf{W}_{\text{proj}} [\mathbf{z}_{\text{diff}} \,\|\, \mathbf{z}_{\text{mult}} \,\|\, \mathbf{z}_{\text{skip}}] + \mathbf{b}\right)\right)\right)$$

## 2. PyTorch Layer & Parameter Summary (`torchinfo`)

```text
===================================================================================================================
Layer (type:depth-idx)                   Input Shape               Output Shape              Param #
===================================================================================================================
HirotaBiNN                               [8, 24]                   [8, 3]                    --
├─Embedding: 1-1                         [8, 24]                   [8, 24, 128]              128,000
├─Dropout: 1-2                           [8, 24, 128]              [8, 24, 128]              --
├─LSTM: 1-3                              [192, 128]                [192, 256]                264,192
├─HirotaBilinearFusion: 1-4              [8, 128]                  [8, 128]                  --
│    └─Linear: 2-1                       [8, 128]                  [8, 128]                  16,384
│    └─Linear: 2-2                       [8, 128]                  [8, 128]                  16,384
│    └─Linear: 2-3                       [8, 128]                  [8, 128]                  16,384
│    └─Linear: 2-4                       [8, 128]                  [8, 128]                  16,384
│    └─Linear: 2-5                       [8, 512]                  [8, 128]                  65,664
│    └─LayerNorm: 2-6                    [8, 128]                  [8, 128]                  256
│    └─GELU: 2-7                         [8, 128]                  [8, 128]                  --
│    └─Dropout: 2-8                      [8, 128]                  [8, 128]                  --
├─Linear: 1-5                            [8, 128]                  [8, 3]                    387
===================================================================================================================
Total params: 524,035
Trainable params: 524,035
Non-trainable params: 0
Total mult-adds (Units.GIGABYTES): 12.99
===================================================================================================================
Input size (MB): 0.00
Forward/backward pass size (MB): 0.64
Params size (MB): 2.10
Estimated Total Size (MB): 2.74
===================================================================================================================
```

## 3. LaTeX TikZ Architecture Diagrams (Style 1: Keras Table Layout)

All architecture diagrams are implemented in publication-grade LaTeX TikZ with solid black header bars and split `Input shape` / `Output shape` table rows.

### Files
- **Proposed Architecture Source:** [`paper/figures/src/hirota_binn_architecture.tex`](file:///e:/2027/NCKH/Bi-Linear%20Paper/paper/figures/src/hirota_binn_architecture.tex)
- **Proposed Architecture Vector PDF:** [`paper/figures/exports/hirota_binn_architecture.pdf`](file:///e:/2027/NCKH/Bi-Linear%20Paper/paper/figures/exports/hirota_binn_architecture.pdf)
- **Lecturer 1D-CNN Reference Source:** [`paper/figures/src/lecturer_cnn_architecture.tex`](file:///e:/2027/NCKH/Bi-Linear%20Paper/paper/figures/src/lecturer_cnn_architecture.tex)
- **Lecturer 1D-CNN Vector PDF:** [`paper/figures/exports/lecturer_cnn_architecture.pdf`](file:///e:/2027/NCKH/Bi-Linear%20Paper/paper/figures/exports/lecturer_cnn_architecture.pdf)

### Recompiling Standalone Diagrams
```bash
pdflatex -interaction=nonstopmode -output-directory=paper/figures/exports paper/figures/src/hirota_binn_architecture.tex
pdflatex -interaction=nonstopmode -output-directory=paper/figures/exports paper/figures/src/lecturer_cnn_architecture.tex
```

### Embedding into a LaTeX Manuscript
In your main LaTeX document:
```latex
\usepackage{graphicx}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.95\linewidth]{paper/figures/exports/hirota_binn_architecture.pdf}
  \caption{Proposed Sequential Hirota Bilinear Neural Network (Hirota-BiNN) architecture for student feedback sentiment classification.}
  \label{fig:hirota_binn_arch}
\end{figure}
```
Alternatively, using direct `\input` with the `standalone` package:
```latex
\usepackage{standalone}
\usepackage[table]{xcolor}
\usepackage{tikz}
\usetikzlibrary{positioning, arrows.meta, calc}

\begin{figure}[htbp]
  \centering
  \input{paper/figures/src/hirota_binn_architecture.tex}
  \caption{Proposed Sequential Hirota Bilinear Neural Network (Hirota-BiNN) architecture.}
  \label{fig:hirota_binn_arch}
\end{figure}
```
