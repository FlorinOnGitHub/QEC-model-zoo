"""
Regenerate the paper's accuracy-vs-inference-time Pareto panels with updated MLP accuracies.

Only the MLP cell of the selected datasets changes; every other decoder's accuracy and every
inference time (including the MLP's) are the paper's values from
`datasets/full decoders/full_decoder_{metric,timing}_results 3.csv`. The plotting and Pareto
computation are the unmodified code cells of `QEC_full_decoders_Pareto_frontiers.ipynb`, so the
panels match the paper's styling.

Each `--run` maps a dataset name (as in the results CSV) to an inference experiment folder under
`experiments/results/` that contains an `mlp.json`. Example (the latest runs):

    python QEC_model_zoo/analysis/pareto_with_updated_mlp.py --tag mlp_valloss_l2 \
        --run "Google Surf d3=inference_full_decoders_neural_models_googled3_bs256_lr1e-3_valloss_l2" \
        --run "Google Surf d5=inference_full_decoders_neural_models_googled5_2x256_valloss_l2"

Outputs:
    figures/<tag>/<dataset>.{pdf,png}                                  panels for the given datasets
    datasets/full decoders/full_decoder_metric_results_<tag>.csv       metrics CSV with the MLP cells replaced

Caveat: the MLP keeps the paper's inference time. That is exact when the architecture is unchanged
and an upper bound for a smaller network; re-time on the paper's hardware before publishing.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ANALYSIS = Path(__file__).resolve().parent
ROOT = ANALYSIS.parents[1]
RESULTS = ROOT / "experiments" / "results"
METRICS_CSV = ANALYSIS / "datasets" / "full decoders" / "full_decoder_metric_results 3.csv"
NOTEBOOK = ANALYSIS / "QEC_full_decoders_Pareto_frontiers.ipynb"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True, metavar="DATASET=EXPERIMENT",
                        help="Dataset name from the results CSV and the inference experiment folder with the new mlp.json.")
    parser.add_argument("--tag", required=True, help="Name for the output figure folder and patched CSV.")
    return parser.parse_args()


def mlp_metric(experiment: str) -> str:
    """Return the new MLP cell ('accuracy=...; LER=...') from an inference experiment's mlp.json."""
    runs = list(json.load(open(RESULTS / experiment / "mlp.json"))["metrics"].values())
    if len({r["accuracy"] for r in runs}) != 1:
        raise ValueError(f"{experiment}: accuracy differs across repetitions; expected deterministic inference.")
    return f"accuracy={runs[0]['accuracy']:.6f}; LER={runs[0]['ler']:.6f}"


def main() -> None:
    args = parse_args()
    new = {}
    for item in args.run:
        dataset, sep, experiment = item.partition("=")
        if not sep:
            raise ValueError(f"--run must look like 'DATASET=EXPERIMENT', got {item!r}")
        new[dataset.strip()] = mlp_metric(experiment.strip())

    # 1. Metrics CSV with only the MLP cell of the selected datasets replaced.
    rows = list(csv.reader(open(METRICS_CSV, newline="")))
    mlp_col = rows[0].index("mlp")
    missing = set(new) - {r[0] for r in rows[1:]}
    if missing:
        raise ValueError(f"Datasets not in {METRICS_CSV.name}: {sorted(missing)}")
    for r in rows[1:]:
        if r[0] in new:
            print(f"{r[0]}: MLP {r[mlp_col]}  ->  {new[r[0]]}")
            r[mlp_col] = new[r[0]]
    patched = METRICS_CSV.with_name(f"full_decoder_metric_results_{args.tag}.csv")
    with open(patched, "w", newline="") as f:
        csv.writer(f).writerows(rows)

    # 2. Run the notebook's loading and plotting cells with patched paths, restricted to these datasets.
    out_dir = ANALYSIS / "figures" / args.tag
    cells = json.load(open(NOTEBOOK))["cells"]
    load_src = "".join(cells[2]["source"])
    plot_src = "".join(cells[4]["source"])
    replacements = [
        (load_src, 'Path("datasets/full decoders/full_decoder_metric_results 3.csv")', f"Path({str(patched)!r})"),
        (plot_src, 'OUTPUT_DIR = Path("figures")', f"OUTPUT_DIR = Path({str(out_dir)!r})"),
        (plot_src, "OUTPUT_DIR.mkdir(exist_ok=True)", "OUTPUT_DIR.mkdir(parents=True, exist_ok=True)"),
        (plot_src, 'datasets = valid_results["dataset"].drop_duplicates().tolist()',
         f'datasets = [d for d in valid_results["dataset"].drop_duplicates().tolist() if d in {sorted(new)!r}]'),
    ]
    for source, old, _ in replacements:
        if old not in source:
            raise RuntimeError(f"Notebook code changed; could not find {old!r}. Update this script.")
    load_src = load_src.replace(replacements[0][1], replacements[0][2])
    for _, old, repl in replacements[1:]:
        plot_src = plot_src.replace(old, repl)

    os.chdir(ANALYSIS)  # the notebook uses paths relative to analysis/
    namespace = {"display": lambda _: None, "__name__": "__main__"}
    exec(compile(load_src, "notebook cell 2", "exec"), namespace)
    exec(compile(plot_src, "notebook cell 4", "exec"), namespace)

    frontiers = namespace["pareto_frontiers"]
    for dataset in sorted(new):
        front = frontiers[frontiers["dataset"] == dataset].sort_values("inference_mean_us_per_shot")
        print(f"\n{dataset} Pareto frontier:")
        for _, r in front.iterrows():
            print(f"  {r['decoder']:9s} acc={r['accuracy']:.4f}  {r['inference_mean_us_per_shot']:.2f} µs/shot")
    print(f"\nFigures: {out_dir}\nMetrics CSV: {patched}")


if __name__ == "__main__":
    main()
