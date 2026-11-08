# visualize_collision.py
import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Segoe UI', 'Arial', 'DejaVu Sans']
plt.rcParams['font.family'] = 'sans-serif'
import seaborn as sns
from src.data.vocab import Vocabulary
from src.models.hirota_binn_v2 import HirotaBiNNv2

def run_visualization():
    vocab_path = Path("data/processed/vocab.json")
    if not vocab_path.exists():
        print("Vocab file not found.")
        return
    vocab = Vocabulary.load(vocab_path)

    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HirotaBiNNv2(vocab_size=len(vocab), embed_dim=128, hidden_dim=128, num_classes=3, dropout=0.0)

    # Check for available checkpoint
    ckpt_candidates = [
        Path("checkpoints/hirota_v2_best.pt"),
        Path("checkpoints/ablation_full_best.pt"),
        Path("hirota_binn.pt")
    ]
    ckpt_path = None
    for c in ckpt_candidates:
        if c.exists():
            ckpt_path = c
            break

    if ckpt_path is not None:
        try:
            state = torch.load(ckpt_path, map_location=device, weights_only=True)
            model.load_state_dict(state, strict=False)
            print(f"[OK] Loaded checkpoint: {ckpt_path}")
        except Exception as e:
            print(f"Notice: using initialized weights ({e})")
    model.to(device)
    model.eval()

    sample_sentences = [
        "thầy dạy có tâm nhiệt tình nhưng nói hơi nhanh",
        "thầy dạy rất vui nhưng đôi khi còn khó tính",
        "giảng viên trẻ nhiệt huyết nhưng thiếu kinh nghiệm"
    ]

    fig, axes = plt.subplots(len(sample_sentences), 1, figsize=(8.5, 4.3), constrained_layout=True)
    if len(sample_sentences) == 1:
        axes = [axes]

    for idx, sent in enumerate(sample_sentences):
        tokens = sent.split()
        token_ids = [vocab.token2idx.get(t, vocab.unk_idx) for t in tokens]
        input_tensor = torch.tensor([token_ids], dtype=torch.long, device=device)
        lengths = torch.tensor([len(token_ids)], dtype=torch.long, device=device)

        with torch.no_grad():
            embedded = model.embedding(input_tensor)
            rnn_out, _ = model.rnn(embedded)
            hidden_dim = model.rnn.hidden_size
            fwd = rnn_out[:, :, :hidden_dim]
            bwd = rnn_out[:, :, hidden_dim:]

            # Compute differential collision term: (W1 f) ⊙ g - f ⊙ (W2 g)
            w1_f = model.hirota_fusion.w1(fwd)
            w2_g = model.hirota_fusion.w2(bwd)
            z_diff = w1_f * bwd - fwd * w2_g
            diff_norms = torch.norm(z_diff, p=2, dim=-1).squeeze(0).cpu().numpy()

            # Compute attention weights
            fused = model.hirota_fusion(fwd, bwd)
            scores = model.attention_proj(fused)
            attn_weights = torch.softmax(scores, dim=1).squeeze(-1).squeeze(0).cpu().numpy()

        # Plot comparison
        x = range(len(tokens))
        ax = axes[idx]
        ax2 = ax.twinx()

        bars = ax.bar(x, diff_norms, alpha=0.6, color="#1f77b4", label=r"$\|\mathbf{z}_{\text{diff}}\|_2$ (Collision Norm)")
        line = ax2.plot(x, attn_weights, color="#d62728", marker="o", linewidth=2.0, label=r"$\alpha_t$ (Attention Weight)")

        ax.set_xticks(x)
        ax.set_xticklabels(tokens, fontsize=10, rotation=15)
        ax.set_ylabel(r"$\|\mathbf{z}_{\text{diff}}\|_2$", color="#1f77b4", fontsize=10)
        ax2.set_ylabel(r"Attention $\alpha_t$", color="#d62728", fontsize=10)
        ax.set_title(f'Case {idx+1}: "{sent}"', fontsize=11, fontweight="bold")
        ax.grid(axis='y', linestyle='--', alpha=0.5)

    out_pdf = Path("paper/figures/exports/collision_analysis.pdf")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_pdf, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"[OK] Saved collision visualization to: {out_pdf}")

if __name__ == "__main__":
    run_visualization()
