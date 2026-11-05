# Hirota-BiNN Architecture (Sequential Backbone + Hirota Bilinear Fusion)

## 1. Architectural Flow Diagram (Mermaid)

```mermaid
flowchart TD
    %% Input Layer
    subgraph INPUT ["1. Input Representation"]
        tokens["Input Token Sequence: x = [x1, x2, ..., xL] (B x L)"]
        lens["Sequence Lengths: lengths (B)"]
    end

    %% Embedding Layer
    subgraph EMBED ["2. Embedding & Dropout"]
        emb["Embedding Layer: Vocab Size -> Embed Dim (128)"]
        drop_emb["Embedding Dropout (p = 0.3)"]
        tokens --> emb --> drop_emb
    end

    %% Recurrent Encoder Layer
    subgraph ENCODER ["3. Bidirectional Recurrent Backbone (BiLSTM)"]
        pack["Pack Padded Sequence (lengths.cpu)"]
        bilstm["Bidirectional LSTM (Hidden Dim = 128)"]
        pad["Pad Packed Sequence"]
        drop_emb --> pack
        lens -.-> pack
        pack --> bilstm --> pad
        
        split_fwd["Forward Sequence States: h_fwd (B x L x 128)"]
        split_bwd["Backward Sequence States: h_bwd (B x L x 128)"]
        pad --> split_fwd
        pad --> split_bwd
    end

    %% Masked Pooling
    subgraph POOLING ["4. Length-Masked Mean Pooling"]
        pool_f["Forward Masked Mean-Pooling -> Vector f (B x 128)"]
        pool_g["Backward Masked Mean-Pooling -> Vector g (B x 128)"]
        split_fwd --> pool_f
        split_bwd --> pool_g
        lens -.-> pool_f
        lens -.-> pool_g
    end

    %% Hirota Bilinear Interaction Layer
    subgraph HIROTA ["5. Hirota Bilinear Interaction Layer (Discrete D_x Operator)"]
        subgraph DIFF_BRANCH ["Differential Branch (z_diff)"]
            diff["z_diff = (W1 f) ⊙ g - f ⊙ (W2 g)"]
        end

        subgraph MULT_BRANCH ["Multiplicative Branch (z_mult)"]
            mult["z_mult = (Wm_f f) ⊙ (Wm_g g)"]
        end

        subgraph SKIP_BRANCH ["Linear Skip Branch (z_skip)"]
            skip["z_skip = [f || g]"]
        end

        pool_f --> diff
        pool_g --> diff
        pool_f --> mult
        pool_g --> mult
        pool_f --> skip
        pool_g --> skip

        concat["Feature Concatenation: [z_diff || z_mult || z_skip] (B x 512)"]
        diff --> concat
        mult --> concat
        skip --> concat

        proj["Dense Projection: W_proj (512 -> 128)"]
        norm["LayerNorm (128)"]
        act["GELU Non-Linearity"]
        drop_hirota["Dropout (p = 0.3)"]

        concat --> proj --> norm --> act --> drop_hirota
    end

    %% Output Head
    subgraph OUTPUT ["6. Classification Head"]
        cls["Linear Classifier Head: W_cls (128 -> 3)"]
        logits["Sentiment Logits: [Negative, Neutral, Positive] (B x 3)"]
        drop_hirota --> cls --> logits
    end

    %% Styling
    classDef default fill:#ffffff,stroke:#333333,stroke-width:1.5px;
    classDef container fill:#f8f9fa,stroke:#495057,stroke-width:2px,stroke-dasharray: 5 5;
    classDef highlight fill:#e9ecef,stroke:#212529,stroke-width:2px;
    classDef endpoint fill:#212529,stroke:#000000,stroke-width:2px,color:#ffffff;

    class INPUT,EMBED,ENCODER,POOLING,HIROTA,OUTPUT container;
    class diff,mult,skip highlight;
    class logits endpoint;
```

## 2. Mathematical Formulation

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

## 3. PyTorch Layer & Parameter Summary (`torchinfo`)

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
