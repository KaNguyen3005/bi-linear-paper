# Vast.ai Training & Execution Guide for Hirota-BiNN

This guide provides step-by-step instructions for running the complete experimental suite on a **Vast.ai** GPU instance (RTX 3090, RTX 4090, A4000, or A5000).

---

## 1. Instance Recommendation
- **GPU:** 1x RTX 3090, RTX 4090, or A4000 (~$0.15 - $0.30/hr)
- **Image:** `pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime` (or any modern PyTorch image)
- **Disk:** 15 GB minimum
- **Estimated Runtime:** ~10 to 15 minutes total for all experiments (5 ablation runs + 10 multi-seed runs).

---

## 2. Uploading the Code to Vast.ai

From your local machine terminal, compress and transfer the repository:

```bash
# 1. Archive the necessary folders (excluding large caches)
tar --exclude='.git' --exclude='paper/*.pdf' --exclude='*.pt' -czvf hirota_experiment_bundle.tar.gz .

# 2. Copy to your Vast.ai instance (replace PORT and SSH_HOST with your Vast.ai SSH info)
scp -P <SSH_PORT> hirota_experiment_bundle.tar.gz root@<SSH_HOST>:/root/
```

Or, if your code is pushed to GitHub:
```bash
git clone <YOUR_REPO_URL>
cd "Bi-Linear Paper"
```

---

## 3. Running All Experiments with One Command

SSH into your Vast.ai instance:
```bash
ssh -p <SSH_PORT> root@<SSH_HOST>
cd /root/
tar -xzvf hirota_experiment_bundle.tar.gz
cd "Bi-Linear Paper"

# Make the script executable and run:
chmod +x run_vast_experiments.sh
./run_vast_experiments.sh
```

### What `run_vast_experiments.sh` Does Automatically:
1. Installs requirements (`torch`, `scikit-learn`, `pandas`, `scipy`, `matplotlib`, `seaborn`).
2. **Runs the 5 Ablation Variants (50 epochs each):**
   - `ablation_full`: Proposed model with all channels $[\mathbf{z}_{\text{diff}} \,\|\, \mathbf{z}_{\text{mult}} \,\|\, \mathbf{z}_{\text{skip}}]$.
   - `ablation_no_diff`: w/o Differential Channel $[\mathbf{z}_{\text{mult}} \,\|\, \mathbf{z}_{\text{skip}}]$.
   - `ablation_no_mult`: w/o Multiplicative Channel $[\mathbf{z}_{\text{diff}} \,\|\, \mathbf{z}_{\text{skip}}]$.
   - `ablation_no_skip`: w/o Linear Skip Connection $[\mathbf{z}_{\text{diff}} \,\|\, \mathbf{z}_{\text{mult}}]$.
   - `ablation_tied`: Strict Hirota Antisymmetry with tied weights $\mathbf{W}_1 = \mathbf{W}_2$.
3. **Runs the 5-Seed Robustness Suite:**
   - 5 seeds (`42, 100, 2024, 777, 999`) for `Hirota-BiNN v2`.
   - 5 seeds (`42, 100, 2024, 777, 999`) for `BiLSTM`.
4. **Aggregates Results & Generates LaTeX:**
   - Automatically computes Mean $\pm$ Std and paired t-test $p$-values.
   - Generates `results/ablation_table.tex`.
   - Generates `results/multiseed_table.tex`.
   - Compresses all logs and LaTeX tables into `results/vast_experiments_bundle.tar.gz`.

---

## 4. Downloading Results Back to Local Workspace

From your local machine:
```bash
scp -P <SSH_PORT> root@<SSH_HOST>:/root/"Bi-Linear Paper"/results/vast_experiments_bundle.tar.gz ./results/
tar -xzvf results/vast_experiments_bundle.tar.gz -C ./results/
```

Once extracted, we will immediately compile the generated `table.tex` and update [04_experiments.tex](file:///e:/2027/NCKH/Bi-Linear%20Paper/paper/sections/04_experiments.tex)!
