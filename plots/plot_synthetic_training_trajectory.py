#!/usr/bin/env python3
"""Plot VO and same-period Q/K loss against optimizer updates."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullLocator


ROOT = Path(__file__).resolve().parents[1] / "figures"
DATA_ROOT = ROOT.parent / "data/synthetic"
OUTPUT_STEM = ROOT / "synthetic_training_loss"
MAX_UPDATE = 200_000


def read_vo_series() -> tuple[list[float], list[float]]:
    with (DATA_ROOT / "vo_training_seed42.csv").open(newline="") as stream:
        points = sorted((float(row["optimizer_update"]), float(row["train_loss"]))
                        for row in csv.DictReader(stream))
    points = [(step, loss) for step, loss in points if 0 < step <= MAX_UPDATE and loss > 0]
    if not points:
        raise ValueError("Missing VO loss history for seed 42")
    steps, losses = zip(*points)
    return list(steps), list(losses)


def read_qk_series() -> dict[int, list[tuple[int, float]]]:
    series = {seed: [] for seed in (42, 43, 44)}
    with (DATA_ROOT / "prime_qk_training_loss.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            series[int(row["seed"])].append((int(row["optimizer_update"]), float(row["train_loss"])))
    for seed, points in series.items():
        points.sort()
        if [step for step, _ in points] != list(range(200, 195_001, 200)):
            raise ValueError(f"Incomplete Q/K loss history: seed {seed}")
    return series


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman"],
            "font.size": 14.5,
            "axes.labelsize": 14.5,
            "axes.titlesize": 14.5,
            "legend.fontsize": 13.2,
            "mathtext.fontset": "cm",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(7.0, 3.15))
    xs, ys = read_vo_series()
    ax.plot(xs, ys, color="#84567A", linewidth=1.0, label="VO-Rotation (seed 42)")
    for i, points in enumerate(read_qk_series().values()):
        xs, ys = zip(*points)
        ax.plot(xs, ys, color="#087B78", linestyle="--", linewidth=0.85,
                alpha=0.8, label="Prime-period Q/K (3 seeds)" if i == 0 else None)

    ax.set_xscale("log")
    ax.set_xlim(1_000, MAX_UPDATE)
    ax.set_xticks([1_000, 10_000, 100_000])
    ax.set_xticklabels(["1k", "10k", "100k"])
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=7))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Optimizer update")
    ax.set_ylabel("Training loss")
    ax.legend(loc="lower left", frameon=False)
    ax.grid(True, axis="y", which="major", linewidth=0.7, color="#D7D7D7", alpha=0.7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#555555")
    ax.spines["bottom"].set_color("#555555")
    fig.tight_layout()
    fig.savefig(OUTPUT_STEM.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(OUTPUT_STEM.with_suffix(".png"), dpi=240, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
