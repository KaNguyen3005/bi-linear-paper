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
    models = ["hirota_v2", "lstm"]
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

    if not data_by_model["hirota_v2"] or not data_by_model["lstm"]:
        return

    df_h = pd.DataFrame(data_by_model["hirota_v2"])
    df_l = pd.DataFrame(data_by_model["lstm"])

    # Compute p-values if seeds match
    p_val_f1 = stats.ttest_rel(df_h["macro_f1"], df_l["macro_f1"]).pvalue if len(df_h) == len(df_l) and len(df_h) > 1 else None
    p_val_acc = stats.ttest_rel(df_h["acc"], df_l["acc"]).pvalue if len(df_h) == len(df_l) and len(df_h) > 1 else None

    multiseed_summary = [
        {
            "Model": "Hirota-BiNN (Proposed)",
            "Acc Mean": df_h["acc"].mean(),
            "Acc Std": df_h["acc"].std(),
            "F1 Mean": df_h["macro_f1"].mean(),
            "F1 Std": df_h["macro_f1"].std(),
            "F1_neu Mean": df_h["f1_neu"].mean(),
            "F1_neu Std": df_h["f1_neu"].std(),
            "P_neu Mean": df_h["precision_neu"].mean(),
            "P_neu Std": df_h["precision_neu"].std(),
        },
        {
            "Model": "BiLSTM Baseline",
            "Acc Mean": df_l["acc"].mean(),
            "Acc Std": df_l["acc"].std(),
            "F1 Mean": df_l["macro_f1"].mean(),
            "F1 Std": df_l["macro_f1"].std(),
            "F1_neu Mean": df_l["f1_neu"].mean(),
            "F1_neu Std": df_l["f1_neu"].std(),
            "P_neu Mean": df_l["precision_neu"].mean(),
            "P_neu Std": df_l["precision_neu"].std(),
        }
    ]
    pd.DataFrame(multiseed_summary).to_csv(results_dir / "multiseed_summary.csv", index=False)

    # Format LaTeX
    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Multi-Seed Robustness Evaluation (Mean $\pm$ Std across 5 seeds: 42, 100, 2024, 777, 999)}",
        r"\label{tab:multiseed_results}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Acc (\%)} & \textbf{Macro-F1 (\%)} & \textbf{F1$_{\text{neu}}$ (\%)} & \textbf{P$_{\text{neu}}$ (\%)} \\",
        r"\midrule",
        f"\\textbf{{Hirota-BiNN (Proposed)}} & \\textbf{{{df_h['acc'].mean():.2f} $\\pm$ {df_h['acc'].std():.2f}}} & \\textbf{{{df_h['macro_f1'].mean():.2f} $\\pm$ {df_h['macro_f1'].std():.2f}}} & {df_h['f1_neu'].mean():.2f} $\\pm$ {df_h['f1_neu'].std():.2f} & \\textbf{{{df_h['precision_neu'].mean():.2f} $\\pm$ {df_h['precision_neu'].std():.2f}}} \\\\",
        f"BiLSTM Baseline & {df_l['acc'].mean():.2f} $\\pm$ {df_l['acc'].std():.2f} & {df_l['macro_f1'].mean():.2f} $\\pm$ {df_l['macro_f1'].std():.2f} & {df_l['f1_neu'].mean():.2f} $\\pm$ {df_l['f1_neu'].std():.2f} & {df_l['precision_neu'].mean():.2f} $\\pm$ {df_l['precision_neu'].std():.2f} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}"
    ]
    (results_dir / "multiseed_table.tex").write_text("\n".join(tex_lines), encoding="utf-8")
    print(f"[OK] Generated {results_dir / 'multiseed_table.tex'}")
    if p_val_f1 is not None:
        print(f"Paired t-test Macro-F1 p-value: {p_val_f1:.4e} (Significant: {p_val_f1 < 0.05})")

def main():
    results_dir = Path("results")
    process_ablations(results_dir)
    process_multiseed(results_dir)

if __name__ == "__main__":
    main()
