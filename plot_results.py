"""Plot the benchmark summary and a representative braking trajectory."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LABELS = {"raw": "Raw", "hold": "Hold last", "kalman": "Kalman"}
COLORS = {"raw": "#4c78a8", "hold": "#e08535", "kalman": "#128774"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("benchmark.png"))
    args = parser.parse_args()

    summary = json.loads((args.results / "summary.json").read_text(encoding="utf-8"))
    with (args.results / "trace.csv").open(newline="", encoding="utf-8") as source:
        frames = [row for row in csv.DictReader(source) if row["scenario"] == "braking"]
    t = [float(row["time_s"]) for row in frames]
    hidden = [float(row["time_s"]) for row in frames if row["visible"] == "0"]

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    fig.suptitle("Camera distance estimates from synthetic box widths", fontsize=15, weight="bold")
    left.axvspan(hidden[0], hidden[-1] + summary["frame_interval_s"], color="#dae0e5", label="Occluded")
    left.plot(t, [float(row["truth_m"]) for row in frames], color="#263238", lw=2.2, label="Ground truth")
    left.scatter(t, [float(row["raw"]) if row["raw"] else float("nan") for row in frames],
                 s=12, alpha=0.58, color=COLORS["raw"], label=LABELS["raw"])
    for method in ("hold", "kalman"):
        left.plot(t, [float(row[method]) for row in frames], lw=1.55,
                  color=COLORS[method], label=LABELS[method])
    left.set(title="Braking during an occlusion", xlabel="Time (s)", ylabel="Distance (m)")
    left.legend(loc="lower left", fontsize=8, ncols=2, frameon=False)

    scenarios = summary["scenarios"]
    names = list(scenarios)
    x = list(range(len(names)))
    for offset, method in ((-0.17, "raw"), (0.17, "kalman")):
        bars = right.bar([i + offset for i in x], [scenarios[name][method]["visible_mae_m"] for name in names],
                         width=0.31, color=COLORS[method], label=LABELS[method])
        right.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    right.set_xticks(x, ["Steady", "Occlusion", "Braking", "Width bias"])
    right.set(title="Mean absolute error on visible frames", ylabel="Distance error (m)")
    right.margins(y=0.15)
    right.legend(frameon=False, loc="upper left")
    for axes in (left, right):
        axes.grid(axis="y", alpha=0.18)
        axes.set_axisbelow(True)
        axes.spines[["top", "right"]].set_visible(False)
    fig.savefig(args.output, dpi=150)


if __name__ == "__main__":
    main()
