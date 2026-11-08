# aggregate_vast_results.py
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

def process_ablations(results_dir: Path):
    ablation_keys = [
        ("ablation_full", "Hirota-BiNN (Proposed, Full)", r"$\mathbf{z}_{\text{diff}} + \mathbf{z}_{\text{mult}} + \mathbf{z}_{\text{skip}}$", "Decoupled"),
        ("ablation_no_diff", "w/o Differential Channel", r"$\mathbf{z}_{\text{mult}} + \mathbf{z}_{\text{skip}}$", "None"),
        ("ablation_no_mult", "w/o Multiplicative Channel", r"$\mathbf{z}_{\text{diff}} + \mathbf{z}_{\text{skip}}$", "Decoupled"),
        ("ablation_no_skip", "w/o Linear Skip Connection", r"$\mathbf{z}_{\text{diff}} + \mathbf{z}_{\text{mult}}$", "Decoupled"),
        ("ablation_tied", "Strict Hirota Antisymmetry", r"$\mathbf{z}_{\text{diff}} + \mathbf{z}_{\text{mult}} + \mathbf{z}_{\text{skip}}$", r"Tied ($\mathbf{W}_1=\mathbf{W}_2$)"),
    ]

    rows = []
    for key, label, formulation, weights_mode in ablation_keys:
        fpath = results_dir / f"{key}_results.json"
        if not fpath.exists():
            continue
        with open(fpath, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        test_m = data.get("test_metrics", {})
        acc = test_m.get("accuracy", 0.0) * 100.0
        f1_macro = test_m.get("macro_f1", 0.0) * 100.0
        f1_neu = test_m.get("f1_neu", test_m.get("per_class", {}).get("neutral", {}).get("f1", 0.0)) * 100.0
        p_neu = test_m.get("precision_neu", test_m.get("per_class", {}).get("neutral", {}).get("precision", 0.0)) * 100.0
        params = data.get("param_count", 0)

        rows.append({
            "Configuration": label,
            "Active Channels": formulation,
            "Weights": weights_mode,
            "Acc (%)": acc,
            "Macro-F1 (%)": f1_macro,
            "F1_neu (%)": f1_neu,
            "P_neu (%)": p_neu,
            "Params": params
        })

    if not rows:
        return

    df_ablation = pd.DataFrame(rows)
    df_ablation.to_csv(results_dir / "ablation_summary.csv", index=False)

    # LaTeX Table Generation
    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Ablation Study of Hirota Bilinear Fusion Components on UIT-VSFC Benchmark}",
        r"\label{tab:ablation_study}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Configuration} & \textbf{Active Channels} & \textbf{Acc (\%)} & \textbf{Macro-F1 (\%)} & \textbf{F1$_{\text{neu}}$ (\%)} & \textbf{P$_{\text{neu}}$ (\%)} \\",
        r"\midrule"
    ]
    for r in rows:
        is_full = "Full" in r["Configuration"]
        pfx = r"\textbf{" if is_full else ""
        sfx = "}" if is_full else ""
        line = (
            f"{pfx}{r['Configuration']}{sfx} & {r['Active Channels']} & "
            f"{pfx}{r['Acc (%)']:.2f}{sfx} & {pfx}{r['Macro-F1 (%)']:.2f}{sfx} & "
            f"{r['F1_neu (%)']:.2f} & {r['P_neu (%)']:.2f} \\\\"
        )
        tex_lines.append(line)
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}"
    ])
    (results_dir / "ablation_table.tex").write_text("\n".join(tex_lines), encoding="utf-8")
    print(f"[OK] Generated {results_dir / 'ablation_table.tex'}")

def process_multiseed(results_dir: Path):
    seeds = [42, 100, 2024, 777, 999]
    models = ["hirota_v2", "lstm", "lstm_attn"]
    model_labels = {
        "hirota_v2": "Hirota-BiNN (Proposed)",
        "lstm": "BiLSTM Baseline",
        "lstm_attn": "BiLSTM + Attention"
    }
    data_by_model = {m: [] for m in models}

    for m in models:
        for s in seeds:
            fpath = results_dir / f"multiseed_{m}_s{s}_results.json"
            if not fpath.exists():
                continue
            with open(fpath, "r", encoding="utf-8") as fp:
                d = json.load(fp)
            tm = d.get("test_metrics", {})
            data_by_model[m].append({
                "seed": s,
                "acc": tm.get("accuracy", 0.0) * 100.0,
                "macro_f1": tm.get("macro_f1", 0.0) * 100.0,
                "f1_neu": tm.get("f1_neu", tm.get("per_class", {}).get("neutral", {}).get("f1", 0.0)) * 100.0,
                "precision_neu": tm.get("precision_neu", tm.get("per_class", {}).get("neutral", {}).get("precision", 0.0)) * 100.0
            })

    active_models = [m for m in models if len(data_by_model[m]) > 0]
    if not active_models:
        return

    multiseed_summary = []
    for m in active_models:
        df = pd.DataFrame(data_by_model[m])
        multiseed_summary.append({
            "Model": model_labels[m],
            "Runs": len(df),
            "Acc Mean": df["acc"].mean(),
            "Acc Std": df["acc"].std(),
            "F1 Mean": df["macro_f1"].mean(),
            "F1 Std": df["macro_f1"].std(),
            "F1_neu Mean": df["f1_neu"].mean(),
            "F1_neu Std": df["f1_neu"].std(),
            "P_neu Mean": df["precision_neu"].mean(),
            "P_neu Std": df["precision_neu"].std(),
        })

    pd.DataFrame(multiseed_summary).to_csv(results_dir / "multiseed_summary.csv", index=False)
    print(f"[OK] Generated {results_dir / 'multiseed_summary.csv'}")

    # Format LaTeX
    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Multi-Seed Robustness Evaluation (Mean $\pm$ Std across seeds: 42, 100, 2024, 777, 999)}",
        r"\label{tab:multiseed_results}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Acc (\%)} & \textbf{Macro-F1 (\%)} & \textbf{F1$_{\text{neu}}$ (\%)} & \textbf{P$_{\text{neu}}$ (\%)} \\",
        r"\midrule"
    ]
    for row in multiseed_summary:
        is_prop = "Proposed" in row["Model"]
        pfx = r"\textbf{" if is_prop else ""
        sfx = "}" if is_prop else ""
        tex_lines.append(
            f"{pfx}{row['Model']}{sfx} & {pfx}{row['Acc Mean']:.2f} $\\pm$ {row['Acc Std']:.2f}{sfx} & "
            f"{pfx}{row['F1 Mean']:.2f} $\\pm$ {row['F1 Std']:.2f}{sfx} & "
            f"{row['F1_neu Mean']:.2f} $\\pm$ {row['F1_neu Std']:.2f} & "
            f"{pfx}{row['P_neu Mean']:.2f} $\\pm$ {row['P_neu Std']:.2f}{sfx} \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}"
    ])
    (results_dir / "multiseed_table.tex").write_text("\n".join(tex_lines), encoding="utf-8")
    print(f"[OK] Generated {results_dir / 'multiseed_table.tex'}")

    if "hirota_v2" in active_models and "lstm" in active_models:
        df_h = pd.DataFrame(data_by_model["hirota_v2"])
        df_l = pd.DataFrame(data_by_model["lstm"])
        if len(df_h) == len(df_l) and len(df_h) > 1:
            p_val_f1 = stats.ttest_rel(df_h["macro_f1"], df_l["macro_f1"]).pvalue
            p_val_acc = stats.ttest_rel(df_h["acc"], df_l["acc"]).pvalue
            print(f"Paired t-test Macro-F1 p-value (Hirota vs BiLSTM): {p_val_f1:.4e} (Significant: {p_val_f1 < 0.05})")

def main():
    results_dir = Path("results")
    process_ablations(results_dir)
    process_multiseed(results_dir)

if __name__ == "__main__":
    main()
