import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats


def extract_run_metrics(fpath: Path, seed: int) -> Dict[str, Any]:
    with open(fpath, "r", encoding="utf-8") as fp:
        data = json.load(fp)
    tm = data.get("test_metrics", {})
    neu = tm.get("per_class", {}).get("neutral", {})
    return {
        "seed": seed,
        "acc": tm.get("accuracy", 0.0) * 100.0,
        "macro_f1": tm.get("macro_f1", 0.0) * 100.0,
        "f1_neu": tm.get("f1_neu", neu.get("f1", 0.0)) * 100.0,
        "precision_neu": tm.get("precision_neu", neu.get("precision", 0.0)) * 100.0,
        "recall_neu": tm.get("recall_neu", neu.get("recall", 0.0)) * 100.0,
        "latency_ms": float(data.get("latency_ms", 0.0)),
        "param_count": int(data.get("param_count", 0)),
    }


def process_multiseed_ablations(results_dir: Path, seeds: List[int]) -> None:
    ablation_specs = [
        ("full", "Hirota-BiNN (Full)", r"$\mathbf{z}_{\text{diff}} + \mathbf{z}_{\text{mult}} + \mathbf{z}_{\text{skip}}$"),
        ("no_diff", "w/o Differential", r"$\mathbf{z}_{\text{mult}} + \mathbf{z}_{\text{skip}}$"),
        ("no_mult", "w/o Multiplicative", r"$\mathbf{z}_{\text{diff}} + \mathbf{z}_{\text{skip}}$"),
        ("no_skip", "w/o Skip", r"$\mathbf{z}_{\text{diff}} + \mathbf{z}_{\text{mult}}$"),
        ("tied", "Tied Weights ($W_1=W_2$)", r"$\mathbf{z}_{\text{diff}} + \mathbf{z}_{\text{mult}} + \mathbf{z}_{\text{skip}}$"),
    ]

    summary_rows = []
    for key, label, channels in ablation_specs:
        runs = []
        for s in seeds:
            fpath = results_dir / f"ablation_{key}_s{s}_results.json"
            if fpath.exists():
                runs.append(extract_run_metrics(fpath, s))
        if not runs:
            continue
        df = pd.DataFrame(runs)
        summary_rows.append(
            {
                "Configuration": label,
                "Active Channels": channels,
                "Seeds": len(df),
                "Acc Mean": df["acc"].mean(),
                "Acc Std": df["acc"].std(ddof=1) if len(df) > 1 else 0.0,
                "F1 Mean": df["macro_f1"].mean(),
                "F1 Std": df["macro_f1"].std(ddof=1) if len(df) > 1 else 0.0,
                "Neu-Rec Mean": df["recall_neu"].mean(),
                "Neu-Rec Std": df["recall_neu"].std(ddof=1) if len(df) > 1 else 0.0,
                "Neu-F1 Mean": df["f1_neu"].mean(),
                "Neu-F1 Std": df["f1_neu"].std(ddof=1) if len(df) > 1 else 0.0,
                "Params": int(df["param_count"].iloc[0]),
            }
        )

    if not summary_rows:
        return

    pd.DataFrame(summary_rows).to_csv(results_dir / "camera_ready_ablation_summary.csv", index=False)

    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Multi-Seed Ablation Study on UIT-VSFC (Mean $\pm$ Std across 3 Seeds)}",
        r"\label{tab:ablation_multiseed}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\textbf{Variant} & \textbf{Acc (\%)} & \textbf{Macro-F1 (\%)} & \textbf{Neu-Rec (\%)} & \textbf{Neu-F1 (\%)} \\",
        r"\midrule",
    ]
    for r in summary_rows:
        tex_lines.append(
            f"{r['Configuration']} & "
            f"{r['Acc Mean']:.2f} $\\pm$ {r['Acc Std']:.2f} & "
            f"{r['F1 Mean']:.2f} $\\pm$ {r['F1 Std']:.2f} & "
            f"{r['Neu-Rec Mean']:.2f} $\\pm$ {r['Neu-Rec Std']:.2f} & "
            f"{r['Neu-F1 Mean']:.2f} $\\pm$ {r['Neu-F1 Std']:.2f} \\\\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (results_dir / "camera_ready_ablation_table.tex").write_text("\n".join(tex_lines), encoding="utf-8")
    print(f"[OK] Saved {results_dir / 'camera_ready_ablation_table.tex'}")


def process_main_comparison(results_dir: Path, seeds: List[int]) -> None:
    model_specs = [
        ("lstm", "BiLSTM"),
        ("lstm_attn", "BiLSTM + Attention"),
        ("hirota_v2", "Hirota-BiNN (Proposed)"),
        ("phobert", "PhoBERT-base-v2"),
    ]

    data_by_model: Dict[str, List[Dict[str, Any]]] = {}
    summary_rows = []

    for key, label in model_specs:
        runs = []
        for s in seeds:
            fpath = results_dir / f"multiseed_{key}_s{s}_results.json"
            if fpath.exists():
                runs.append(extract_run_metrics(fpath, s))
        if not runs:
            continue
        data_by_model[key] = runs
        df = pd.DataFrame(runs)
        summary_rows.append(
            {
                "Model": label,
                "Seeds": len(df),
                "Acc Mean": df["acc"].mean(),
                "Acc Std": df["acc"].std(ddof=1) if len(df) > 1 else 0.0,
                "F1 Mean": df["macro_f1"].mean(),
                "F1 Std": df["macro_f1"].std(ddof=1) if len(df) > 1 else 0.0,
                "Neu-Rec Mean": df["recall_neu"].mean(),
                "Neu-Rec Std": df["recall_neu"].std(ddof=1) if len(df) > 1 else 0.0,
                "Neu-F1 Mean": df["f1_neu"].mean(),
                "Neu-F1 Std": df["f1_neu"].std(ddof=1) if len(df) > 1 else 0.0,
                "Params": int(df["param_count"].iloc[0]),
                "Latency (ms)": df["latency_ms"].mean(),
            }
        )

    if not summary_rows:
        return

    pd.DataFrame(summary_rows).to_csv(results_dir / "camera_ready_main_summary.csv", index=False)

    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Multi-Seed Comparison with Baselines and Pretrained Vietnamese LM on UIT-VSFC (Mean $\pm$ Std)}",
        r"\label{tab:main_comparison}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Acc (\%)} & \textbf{Macro-F1 (\%)} & \textbf{Neu-Rec (\%)} & \textbf{Neu-F1 (\%)} & \textbf{Params} & \textbf{Latency (ms)} \\",
        r"\midrule",
    ]
    for r in summary_rows:
        params_m = f"{r['Params'] / 1e6:.2f}M"
        tex_lines.append(
            f"{r['Model']} & "
            f"{r['Acc Mean']:.2f} $\\pm$ {r['Acc Std']:.2f} & "
            f"{r['F1 Mean']:.2f} $\\pm$ {r['F1 Std']:.2f} & "
            f"{r['Neu-Rec Mean']:.2f} $\\pm$ {r['Neu-Rec Std']:.2f} & "
            f"{r['Neu-F1 Mean']:.2f} $\\pm$ {r['Neu-F1 Std']:.2f} & "
            f"{params_m} & {r['Latency (ms)']:.3f} \\\\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (results_dir / "camera_ready_main_table.tex").write_text("\n".join(tex_lines), encoding="utf-8")
    print(f"[OK] Saved {results_dir / 'camera_ready_main_table.tex'}")

    stat_results: Dict[str, Any] = {}
    if "hirota_v2" in data_by_model and "lstm" in data_by_model:
        df_h = pd.DataFrame(data_by_model["hirota_v2"]).sort_values("seed")
        df_l = pd.DataFrame(data_by_model["lstm"]).sort_values("seed")
        common_seeds = sorted(set(df_h["seed"]).intersection(set(df_l["seed"])))
        df_h = df_h[df_h["seed"].isin(common_seeds)]
        df_l = df_l[df_l["seed"].isin(common_seeds)]
        if len(common_seeds) >= 2:
            for metric in ["acc", "macro_f1", "recall_neu", "f1_neu"]:
                diffs = df_h[metric].values - df_l[metric].values
                t_stat, p_val = stats.ttest_rel(df_h[metric].values, df_l[metric].values)
                stat_results[f"hirota_vs_lstm_{metric}"] = {
                    "seeds": common_seeds,
                    "hirota_mean": float(df_h[metric].mean()),
                    "lstm_mean": float(df_l[metric].mean()),
                    "mean_diff": float(np.mean(diffs)),
                    "t_stat": float(t_stat),
                    "p_value": float(p_val),
                    "significant_005": bool(p_val < 0.05),
                }
                print(
                    f"[STAT] Hirota vs BiLSTM ({metric}): "
                    f"diff={np.mean(diffs):+.3f}%, t={t_stat:.4f}, p={p_val:.4e}"
                )

    with open(results_dir / "camera_ready_stat_tests.json", "w", encoding="utf-8") as fp:
        json.dump(stat_results, fp, indent=2)
    print(f"[OK] Saved {results_dir / 'camera_ready_stat_tests.json'}")


def main() -> None:
    results_dir = Path("results")
    seeds = [42, 100, 2024]
    process_multiseed_ablations(results_dir, seeds)
    process_main_comparison(results_dir, seeds)


if __name__ == "__main__":
    main()
