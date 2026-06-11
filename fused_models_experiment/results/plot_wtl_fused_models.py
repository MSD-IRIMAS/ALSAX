from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import wilcoxon


def plot_wtl(ax: plt.Axes, x_values: pd.Series, y_values: pd.Series, title: str, x_label: str, y_label: str) -> None:
    x = pd.to_numeric(x_values, errors="coerce")
    y = pd.to_numeric(y_values, errors="coerce")
    valid = x.notna() & y.notna()
    x = x[valid]
    y = y[valid]

    if x.empty or y.empty:
        ax.set_title(f"{title} (no data)")
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        return

    wins = y > x
    losses = y < x
    ties = y == x

    ax.scatter(x[wins], y[wins], marker="o", label=f"Win ({wins.sum()})", alpha=0.7)
    ax.scatter(x[losses], y[losses], marker="x", label=f"Loss ({losses.sum()})", alpha=0.7)
    ax.scatter(x[ties], y[ties], marker="s", label=f"Tie ({ties.sum()})", alpha=0.7)

    try:
        _, p_value = wilcoxon(y, x, zero_method="pratt")
        p_value_text = f"{p_value:.2e}"
    except ValueError:
        p_value_text = "n/a"

    min_val = min(x.min(), y.min())
    max_val = max(x.max(), y.max())
    ax.plot([min_val, max_val], [min_val, max_val], linestyle="--", color="black")
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(f"{title} (Wilcoxon p-value = {p_value_text})")
    ax.legend()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot WTL diagrams comparing fused accuracy against single-model baselines."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path(__file__).with_name("fused_models_results.csv"),
        help="Path to the fused models results CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent,
        help="Directory where the plots will be saved.",
    )
    return parser


def extract_single_model_columns(columns: pd.Index) -> list[str]:
    excluded = {"single_mean_accuracy", "single_best_accuracy"}
    single_cols = [
        col
        for col in columns
        if col.startswith("single_") and col.endswith("_accuracy") and col not in excluded
    ]

    def sort_key(col: str) -> tuple[int, float | str]:
        ratio_str = col[len("single_") : -len("_accuracy")]
        try:
            return (0, float(ratio_str))
        except ValueError:
            return (1, ratio_str)

    return sorted(single_cols, key=sort_key)


def main() -> None:
    args = build_parser().parse_args()

    if not args.csv.exists():
        raise FileNotFoundError(f"CSV file not found: {args.csv}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    required_columns = {"dataset", "fused_accuracy"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        missing_str = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required columns in CSV: {missing_str}")

    single_cols = extract_single_model_columns(df.columns)
    if not single_cols:
        raise ValueError("No single model accuracy columns found (expected columns like single_0.1_accuracy)")

    n_plots = len(single_cols)
    n_cols = min(3, n_plots)
    n_rows = math.ceil(n_plots / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 6 * n_rows))
    axes_flat = axes.ravel() if hasattr(axes, "ravel") else [axes]

    for i, single_col in enumerate(single_cols):
        ratio = single_col[len("single_") : -len("_accuracy")]
        title = f"WTL fused vs single model ({ratio})"
        x_label = f"Single {ratio} accuracy"
        y_label = "Fused accuracy"
        plot_wtl(axes_flat[i], df[single_col], df["fused_accuracy"], title, x_label, y_label)

    for i in range(n_plots, len(axes_flat)):
        axes_flat[i].axis("off")

    fig.tight_layout()
    output_path = args.output_dir / "WTL_fused_vs_each_single_model_accuracy.pdf"
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()