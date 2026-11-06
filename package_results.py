# package_results.py
import json
import tarfile
from pathlib import Path
from typing import List, Tuple
import pandas as pd

DISPLAY_NAMES = {
    "hirota": "Hirota-BiNN (v1 Base)",
    "hirota_v2": "Hirota-BiNN v2 (Attentive)",
    "rnn": "SimpleRNN",
    "lstm": "LSTM",
    "transformer": "Transformer"
}

def generate_consolidated_summary(results_dir: Path) -> Tuple[pd.DataFrame, str]:
    results_dir = Path(results_dir)
    rows = []

    for f in results_dir.glob("*_results.json"):
        if f.name == "summary.json":
            continue
        with open(f, "r", encoding="utf-8") as fp:
            data = json.load(fp)

        name = data.get("model_name", f.stem.replace("_results", ""))
        metrics = data.get("test_metrics", {})
        rows.append({
            "Model": DISPLAY_NAMES.get(name, name),
            "Accuracy (%)": metrics.get("accuracy", 0.0) * 100.0,
            "Macro-Precision (%)": metrics.get("macro_precision", 0.0) * 100.0,
            "Macro-Recall (%)": metrics.get("macro_recall", 0.0) * 100.0,
            "Macro-F1 (%)": metrics.get("macro_f1", 0.0) * 100.0,
            "Latency (ms)": data.get("latency_ms", 0.0),
            "Throughput (samples/s)": data.get("throughput", 0.0),
            "Train Time (s)": data.get("total_train_time", 0.0),
            "Params": data.get("param_count", 0)
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(by="Macro-F1 (%)", ascending=False)

    csv_path = results_dir / "summary.csv"
    json_path = results_dir / "summary.json"
    tex_path = results_dir / "table.tex"

    df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump(rows, fp, indent=2)

    # Format LaTeX table
    latex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Empirical Comparison on UIT-VSFC Benchmark (50 Epochs, Adam $\eta=10^{-3}$)}",
        r"\label{tab:comparative_results}",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Acc (\%)} & \textbf{Macro-P (\%)} & \textbf{Macro-R (\%)} & \textbf{Macro-F1 (\%)} & \textbf{Latency (ms)} & \textbf{Throughput (seq/s)} & \textbf{Train Time (s)} & \textbf{Params} \\",
        r"\midrule"
    ]
    for _, r in df.iterrows():
        is_ours = "Hirota" in r["Model"]
        prefix = r"\textbf{" if is_ours else ""
        suffix = "}" if is_ours else ""
        line = (
            f"{prefix}{r['Model']}{suffix} & "
            f"{r['Accuracy (%)']:.2f} & "
            f"{r['Macro-Precision (%)']:.2f} & "
            f"{r['Macro-Recall (%)']:.2f} & "
            f"{r['Macro-F1 (%)']:.2f} & "
            f"{r['Latency (ms)']:.2f} & "
            f"{r['Throughput (samples/s)']:.1f} & "
            f"{r['Train Time (s)']:.1f} & "
            f"{int(r['Params']):,} \\\\"
        )
        latex_lines.append(line)

    latex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}"
    ])
    latex_str = "\n".join(latex_lines)
    tex_path.write_text(latex_str, encoding="utf-8")

    return df, latex_str

def create_archive(bundle_path: Path, directories: List[Path]) -> None:
    bundle_path = Path(bundle_path)
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_path, "w:gz") as tar:
        for d in directories:
            d = Path(d)
            if d.exists():
                tar.add(d, arcname=d.name)

def main():
    results_dir = Path("results")
    checkpoint_dir = Path("checkpoints")
    bundle_path = Path("experiments_bundle.tar.gz")

    df, _ = generate_consolidated_summary(results_dir)
    print("\n================ BENCHMARK RESULTS SUMMARY ================")
    if not df.empty:
        print(df.to_string(index=False))
    else:
        print("No individual model results found in results/")

    create_archive(bundle_path, [results_dir, checkpoint_dir])
    print(f"\n[+] Bundled checkpoints and results into: {bundle_path.resolve()}")
    print("\n--------------------------------------------------------------")
    print("To download the bundle to your local machine, run:")
    print(f"scp -P <SSH_PORT> root@<VAST_IP>:{Path.cwd() / 'experiments_bundle.tar.gz'} ./")
    print("--------------------------------------------------------------\n")

if __name__ == "__main__":
    main()
