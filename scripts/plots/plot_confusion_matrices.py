#!/usr/bin/env python3
"""Render unified-style confusion matrices for an arbitrary number of runs.

Takes any mix of MAFC run directories (``results.jsonl``) and VeriTaS baseline
result directories (``results.csv`` / ``results_detailed.jsonl``), and writes one
7-class and one 3-class (coarsened) confusion matrix per run into a single output
directory. Styling follows the human-evaluation plots of the VeriTaS repo
(``scripts/stats/human_evaluation/plot_human_vs_automatic.py``): distance-based
cell coloring (green on the diagonal, gray off-by-one, red far off) with
count-normalized alpha, and no titles.

Usage:
    python scripts/plots/plot_confusion_matrices.py RUN_DIR [RUN_DIR ...] -o OUT_DIR

Example:
python3 scripts/plots/plot_confusion_matrices.py \
  out/veritas-2026_q1-7class-gemma-single-strat/rejudge/claude_4.6_opus \
  out/veritas-2026_q1-7class-gemma-single-strat/rejudge/gemini_3_flash \
  out/veritas-2026_q1-7class-gemma-single-strat/rejudge/qwen_3.5_35b_a3b \
  out/veritas-2026_q1-7class-gemma-single-strat/rejudge/qwen_3.5_397b \
  -o plots/confusion_matrices/gemma-single-strat-rejudge

A run may be given as ``PATH`` or ``NAME=PATH`` to override the derived file name.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

# TUDa brand colors (mirrors VeriTaS scripts/stats/common.py)
COLORS = dict(
    negative="#E03440",
    neutral="#a1a1a1",
    positive="#09C479",
)

# Canonical label order: negative -> positive, so the tick labels run -1 … +1.
LABELS_7 = [
    "compromised (certain)",
    "compromised (rather certain)",
    "compromised (rather uncertain)",
    "unknown",
    "intact (rather uncertain)",
    "intact (rather certain)",
    "intact (certain)",
]
TICKS_7 = ["-1", "-2/3", "-1/3", "0", "+1/3", "+2/3", "+1"]

LABELS_3 = ["compromised", "unknown", "intact"]
TICKS_3 = ["-1", "0", "+1"]

COARSEN_7_TO_3 = {
    "compromised (certain)": "compromised",
    "compromised (rather certain)": "compromised",
    "compromised (rather uncertain)": "unknown",
    "unknown": "unknown",
    "intact (rather uncertain)": "unknown",
    "intact (rather certain)": "intact",
    "intact (certain)": "intact",
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def normalize_label(value: object) -> str | None:
    """Map a run's verdict string onto a canonical 7-class or 3-class label."""
    if value is None:
        return None
    label = re.sub(r"\s+", " ", str(value)).strip().lower()
    if not label:
        return None
    if label in LABELS_7 or label in LABELS_3:
        return label
    return None


def load_jsonl_run(path: Path) -> tuple[list[str], list[str], int]:
    """Load (gt, pred) label pairs from a MAFC ``results.jsonl``."""
    y_true: list[str] = []
    y_pred: list[str] = []
    skipped = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            gt = normalize_label(row.get("ground_truth"))
            pred = normalize_label(row.get("predicted"))
            if gt is None or pred is None:
                skipped += 1
                continue
            y_true.append(gt)
            y_pred.append(pred)
    return y_true, y_pred, skipped


def load_csv_run(path: Path) -> tuple[list[str], list[str], int]:
    """Load (gt, pred) label pairs from a VeriTaS baseline ``results.csv``."""
    y_true: list[str] = []
    y_pred: list[str] = []
    skipped = 0
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            status = (row.get("status") or "").strip()
            gt = normalize_label(row.get("gt_class"))
            pred = normalize_label(row.get("verdict"))
            if status and status != "success" or gt is None or pred is None:
                skipped += 1
                continue
            y_true.append(gt)
            y_pred.append(pred)
    return y_true, y_pred, skipped


def load_run(run_dir: Path) -> tuple[list[str], list[str], int]:
    """Dispatch on whichever results file the directory carries."""
    if run_dir.is_file():
        loader = load_csv_run if run_dir.suffix == ".csv" else load_jsonl_run
        return loader(run_dir)

    jsonl = run_dir / "results.jsonl"
    if jsonl.exists():
        return load_jsonl_run(jsonl)

    csv_path = run_dir / "results.csv"
    if csv_path.exists():
        return load_csv_run(csv_path)

    raise FileNotFoundError(f"No results.jsonl or results.csv in {run_dir}")


# ---------------------------------------------------------------------------
# Naming
# ---------------------------------------------------------------------------


def slugify(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
    return slug or "run"


def derive_names(specs: list[tuple[str | None, Path]]) -> list[str]:
    """Name each run after its directory, walking up on collisions."""
    names: list[str] = []
    depth = 1
    while True:
        names = []
        for explicit, path in specs:
            if explicit:
                names.append(slugify(explicit))
                continue
            parts = [p for p in path.resolve().parts if p not in ("/",)]
            names.append(slugify("_".join(parts[-depth:])))
        counts = Counter(names)
        if all(c == 1 for c in counts.values()) or depth >= 5:
            break
        depth += 1
    return names


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def build_confusion_matrix(y_true: list[str], y_pred: list[str], labels: list[str]) -> np.ndarray:
    idx = {label: i for i, label in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        ti, pi = idx.get(t), idx.get(p)
        if ti is not None and pi is not None:
            cm[ti, pi] += 1
    return cm


def _cell_color(i: int, j: int, n: int) -> np.ndarray:
    """Interpolate positive -> neutral -> negative with distance from the diagonal."""
    pos_rgb = np.array(mcolors.to_rgb(COLORS["positive"]))
    neu_rgb = np.array(mcolors.to_rgb(COLORS["neutral"]))
    neg_rgb = np.array(mcolors.to_rgb(COLORS["negative"]))

    distance = abs(i - j) / (n / 2)
    if distance <= 1:
        return pos_rgb * (1 - distance) + neu_rgb * distance
    distance = min(distance, 2.0)
    return neu_rgb * (2 - distance) + neg_rgb * (distance - 1)


# Base font sizes, scaled by --font-scale. Counts are set per scheme because the
# 7-class grid packs its cells tighter than the 3-class one.
FONT_TICKS = 24
FONT_AXIS_LABEL = 32
FONT_COUNT = {3: 30, 7: 24}

# Side length (inches) of the square plotting area, per scheme. Every figure of a
# scheme gets the same axes box and the same overall size, whether or not it draws
# axis labels, so panels placed side by side at equal width in a document line up
# and keep square cells. The surrounding margins are measured, not guessed, in
# _gutters() below.
AXES_SIDE = {3: 6.0, 7: 9.0}


PAD = 0.12  # inches of breathing room on the label-free sides
_GUTTER_CACHE: dict[tuple[int, float], tuple[float, float]] = {}


def _gutters(n: int, tick_labels: list[str], tick_fontsize: float,
             label_fontsize: float, side: float) -> tuple[float, float]:
    """Measure the (left, bottom) inches the labels need, via a throwaway render.

    Measuring beats estimating here: the left gutter is driven by the *width* of
    the widest y tick label, the bottom one only by text height, so a single
    formula for both leaves one of them badly padded. Labels are always drawn for
    the probe, so a plot that hides them still reserves the identical gutter and
    stays aligned with its neighbours.
    """
    key = (n, round(tick_fontsize, 3))
    if key in _GUTTER_CACHE:
        return _GUTTER_CACHE[key]

    slack = 4.0
    fig = plt.figure(figsize=(side + slack, side + slack), dpi=100)
    ax = fig.add_axes([(slack * 0.75) / (side + slack), (slack * 0.75) / (side + slack),
                       side / (side + slack), side / (side + slack)])
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(tick_labels, fontsize=tick_fontsize)
    ax.set_yticklabels(tick_labels, fontsize=tick_fontsize)
    ax.set_xlabel("Prediction", fontsize=label_fontsize)
    ax.set_ylabel("Ground Truth", fontsize=label_fontsize)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tight = ax.get_tightbbox(renderer)
    box = ax.get_window_extent(renderer)
    left = (box.x0 - tight.x0) / fig.dpi + PAD
    bottom = (box.y0 - tight.y0) / fig.dpi + PAD
    plt.close(fig)

    _GUTTER_CACHE[key] = (left, bottom)
    return left, bottom


def plot_cm(
    cm: np.ndarray,
    tick_labels: list[str],
    output_path: Path,
    font_scale: float = 1.0,
    show_xlabel: bool = True,
    show_ylabel: bool = True,
    tight: bool = False,
):
    n = len(tick_labels)
    scheme = 3 if n <= 3 else 7
    count_fontsize = FONT_COUNT[scheme] * font_scale
    tick_fontsize = FONT_TICKS * font_scale
    label_fontsize = FONT_AXIS_LABEL * font_scale

    side = AXES_SIDE[scheme]
    left, bottom = _gutters(n, tick_labels, tick_fontsize, label_fontsize, side)
    fig_w, fig_h = side + left + PAD, side + bottom + PAD
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300)
    ax = fig.add_axes([left / fig_w, bottom / fig_h, side / fig_w, side / fig_h])

    max_count = int(cm.max()) if cm.max() > 0 else 1

    for i in range(n):
        for j in range(n):
            count = int(cm[i, j])
            base_rgb = _cell_color(i, j, n)
            alpha = count / max_count
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=base_rgb, alpha=alpha))

            if count > 0:
                luminance = 0.299 * base_rgb[0] + 0.587 * base_rgb[1] + 0.114 * base_rgb[2]
                text_color = "white" if alpha > 0.5 and luminance < 0.5 else "black"
                ax.text(j, i, str(count), ha="center", va="center",
                        color=text_color, fontsize=count_fontsize, fontweight="bold")

    # Dropping an axis label drops its tick labels too, so a plot placed inside a
    # grid borrows both from its neighbour rather than repeating them. The gutter
    # they occupied stays reserved, which is what keeps the panels aligned.
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(tick_labels if show_xlabel else [""] * n, fontsize=tick_fontsize)
    ax.set_yticklabels(tick_labels if show_ylabel else [""] * n, fontsize=tick_fontsize)
    if show_xlabel:
        ax.set_xlabel("Prediction", fontsize=label_fontsize)
    if show_ylabel:
        ax.set_ylabel("Ground Truth", fontsize=label_fontsize)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_aspect("equal")

    plt.savefig(output_path, **({"bbox_inches": "tight"} if tight else {}))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_spec(spec: str) -> tuple[str | None, Path]:
    """Parse ``PATH`` or ``NAME=PATH``."""
    if "=" in spec:
        name, _, path = spec.partition("=")
        if name and not Path(spec).exists():
            return name, Path(path)
    return None, Path(spec)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="Run directories (or NAME=PATH) to plot")
    parser.add_argument("-o", "--out-dir", default="plots/confusion_matrices",
                        help="Directory to write the plots into (created if missing)")
    parser.add_argument("--bins", nargs="+", type=int, choices=[3, 7], default=[7, 3],
                        help="Which schemes to render (default: both)")
    parser.add_argument("--ext", default="pdf", help="Output file extension (pdf, png, svg)")
    parser.add_argument("--font-scale", type=float, default=1.0,
                        help="Multiplier applied to every font size (default: 1.0)")
    parser.add_argument("--no-ylabel", action="store_true",
                        help="Omit the 'Ground Truth' axis label and its tick labels "
                             "(for plots placed to the right in a grid)")
    parser.add_argument("--no-xlabel", action="store_true",
                        help="Omit the 'Prediction' axis label and its tick labels")
    parser.add_argument("--tight", action="store_true",
                        help="Crop each figure to its content instead of keeping the fixed, "
                             "uniform figure size (breaks alignment between panels)")
    args = parser.parse_args(argv)

    specs = [parse_spec(s) for s in args.runs]
    missing = [str(p) for _, p in specs if not p.exists()]
    if missing:
        parser.error("Path(s) not found: " + ", ".join(missing))

    names = derive_names(specs)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, (_, path) in zip(names, specs):
        y_true, y_pred, skipped = load_run(path)
        if not y_true:
            print(f"[skip] {name}: no usable predictions in {path}", file=sys.stderr)
            continue

        correct = sum(t == p for t, p in zip(y_true, y_pred))
        note = f", {skipped} unusable" if skipped else ""
        print(f"{name}: n={len(y_true)}{note}, 7-class acc={correct / len(y_true):.3f}")

        if 7 in args.bins:
            cm7 = build_confusion_matrix(y_true, y_pred, LABELS_7)
            out7 = out_dir / f"{name}_7class.{args.ext}"
            plot_cm(cm7, TICKS_7, out7, font_scale=args.font_scale, tight=args.tight,
                    show_xlabel=not args.no_xlabel, show_ylabel=not args.no_ylabel)
            print(f"  wrote {out7}")

        if 3 in args.bins:
            t3 = [COARSEN_7_TO_3.get(t, t) for t in y_true]
            p3 = [COARSEN_7_TO_3.get(p, p) for p in y_pred]
            cm3 = build_confusion_matrix(t3, p3, LABELS_3)
            out3 = out_dir / f"{name}_3class.{args.ext}"
            plot_cm(cm3, TICKS_3, out3, font_scale=args.font_scale, tight=args.tight,
                    show_xlabel=not args.no_xlabel, show_ylabel=not args.no_ylabel)
            print(f"  wrote {out3}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
