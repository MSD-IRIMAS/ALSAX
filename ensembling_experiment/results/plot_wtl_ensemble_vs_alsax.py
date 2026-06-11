from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import wilcoxon


def plot_wtl(ax: plt.Axes, x_values: pd.Series, y_values: pd.Series, title: str) -> None:
    x = pd.to_numeric(x_values, errors="coerce")
    y = pd.to_numeric(y_values, errors="coerce")
    valid = x.notna() & y.notna()
    x = x[valid]
    y = y[valid]

    if x.empty or y.empty:
        ax.set_title(f"{title} (no data)")
        ax.set_xlabel("alsax_accuracy")
        ax.set_ylabel("ensemble_accuracy")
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
    ax.set_xlabel("alsax_accuracy")
    ax.set_ylabel("ensemble_accuracy")
    ax.set_title(f"{title} (Wilcoxon p-value = {p_value_text})")
    ax.legend()


def main() -> None:
    base_dir = Path(__file__).parent
    csv_path = base_dir / "ensemble_results.csv"
    output_path = base_dir / "WTL_ensemble_vs_alsax_accuracy.pdf"

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required_columns = {"ensemble_accuracy", "alsax_accuracy"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        missing_str = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required columns in CSV: {missing_str}")

    fig, ax = plt.subplots(figsize=(10, 10))
    plot_wtl(ax, df["alsax_accuracy"], df["ensemble_accuracy"], "WTL ensemble vs ALSAX accuracy")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()