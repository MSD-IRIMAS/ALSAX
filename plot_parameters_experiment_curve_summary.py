import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


root = Path("/home/dporcher/Documents/Neuro-Symbolic-x-Time-Series/Empirical_SAX")
output_dir = root / "plots" / "parameters_experiment"
output_dir.mkdir(parents=True, exist_ok=True)

records = []
for path in root.glob("Resultats/**/metrics.csv"):
    parts = path.parts
    if any("before_pattern_fix" in part for part in parts):
        continue

    meta = {"method": None, "win_ratio": None}
    for part in parts:
        if part.startswith("method="):
            meta["method"] = part.split("=", 1)[1]
        elif part.startswith("win_ratio="):
            meta["win_ratio"] = part.split("=", 1)[1]

    if meta["method"] not in {"fra", "paa"}:
        continue

    with path.open(newline="") as handle:
        row = next(csv.DictReader(handle), None)
        if not row:
            continue

    try:
        alsax_acc = float(row.get("ALSAX_accuracy", ""))
        sax_acc = float(row.get("SAX_accuracy", ""))
    except ValueError:
        continue

    records.append(
        {
            "method": meta["method"],
            "win_ratio": meta["win_ratio"],
            "ALSAX_accuracy": alsax_acc,
            "SAX_accuracy": sax_acc,
        }
    )

if not records:
    raise RuntimeError("No FRA/PAA records found in Resultats metrics.csv")


def to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


grouped = defaultdict(list)
for rec in records:
    grouped[(rec["method"], rec["win_ratio"])].append(rec)

summary = []
for (method, win_ratio), group in grouped.items():
    alsax_mean = sum(r["ALSAX_accuracy"] for r in group) / len(group)
    sax_mean = sum(r["SAX_accuracy"] for r in group) / len(group)
    summary.append(
        {
            "method": method,
            "win_ratio": win_ratio,
            "ALSAX_accuracy_mean": alsax_mean,
            "SAX_accuracy_mean": sax_mean,
            "n_rows": len(group),
        }
    )

summary.sort(key=lambda r: (r["method"], to_float(r["win_ratio"]) or 0.0))

fra = [r for r in summary if r["method"] == "fra"]
paa = [r for r in summary if r["method"] == "paa"]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)

axes[0].plot(
    [r["win_ratio"] for r in fra],
    [r["ALSAX_accuracy_mean"] for r in fra],
    marker="o",
    label="FRA ALSAX",
)
axes[0].plot(
    [r["win_ratio"] for r in paa],
    [r["ALSAX_accuracy_mean"] for r in paa],
    marker="o",
    label="PAA ALSAX",
)
axes[0].set_title("Mean ALSAX accuracy vs win_ratio")
axes[0].set_xlabel("win_ratio")
axes[0].set_ylabel("mean accuracy")
axes[0].grid(True, alpha=0.3)
axes[0].legend()

axes[1].plot(
    [r["win_ratio"] for r in fra],
    [r["SAX_accuracy_mean"] for r in fra],
    marker="o",
    label="FRA SAX",
)
axes[1].plot(
    [r["win_ratio"] for r in paa],
    [r["SAX_accuracy_mean"] for r in paa],
    marker="o",
    label="PAA SAX",
)
axes[1].set_title("Mean SAX accuracy vs win_ratio")
axes[1].set_xlabel("win_ratio")
axes[1].set_ylabel("mean accuracy")
axes[1].grid(True, alpha=0.3)
axes[1].legend()

fig.tight_layout()
plot_path = output_dir / "mean_accuracy_by_win_ratio_fra_paa.png"
fig.savefig(plot_path, bbox_inches="tight")

print(f"Wrote plot to {plot_path}")
