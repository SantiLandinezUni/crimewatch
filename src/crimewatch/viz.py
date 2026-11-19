"""Shared plot style and helpers that save figures to results/figures/ (title, axis labels, dpi 150).

One style for the whole report:
    * Okabe-Ito palette (Okabe & Ito, 2008, "Color Universal Design"), designed to stay
      distinguishable for the common types of colour blindness. Colours are given to models in
      a fixed order and every model also gets its own line style, so identity never relies on
      colour alone (also readable when printed in greyscale).
    * Fixed font sizes, a light grid behind the data, no top/right frame lines.

Every plot helper takes a title and axis labels, saves the figure through save_figure and
returns (fig, path). No helper ever shows video frames: plots of scores are preferred, and any
frame that must be shown goes through crimewatch.privacy.blur_faces first.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")  # file-only backend: works on laptops, the cluster and in tests without a display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (auc, average_precision_score, confusion_matrix,  # noqa: E402
                             precision_recall_curve, roc_curve)

from crimewatch.config import FIGURES_DIR  # noqa: E402

DPI: int = 150

# Okabe-Ito colours in the fixed order models receive them (yellow left out: too light on white).
PALETTE: list[str] = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#000000"]
LINESTYLES: list[str] = ["-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (3, 1, 1, 1, 1, 1)), (0, (1, 1))]
GREY: str = "#7F7F7F"         # reference lines (chance, threshold)
GT_COLOR: str = "#D55E00"     # ground-truth crime intervals (vermillion, shaded lightly)
SEQUENTIAL_CMAP: str = "Blues"  # one hue light -> dark for magnitudes (confusion matrix)


def set_style() -> None:
    """Apply the shared matplotlib style. Called once when this module is imported."""
    plt.rcParams.update({
        "figure.figsize": (6.4, 4.4),
        "figure.dpi": 100,
        "savefig.dpi": DPI,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "legend.frameon": False,
        "axes.prop_cycle": plt.cycler(color=PALETTE),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#DDDDDD",
        "grid.linewidth": 0.6,
        "lines.linewidth": 2.0,
    })


set_style()


def style_for(i: int) -> dict:
    """Colour and line style for the i-th series (fixed order, so model k always looks the same)."""
    return {"color": PALETTE[i % len(PALETTE)], "linestyle": LINESTYLES[i % len(LINESTYLES)]}


def _slug(name: str) -> str:
    """Turn a figure name into a safe file name, e.g. 'ROC curves (test)' -> 'roc_curves_test'."""
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    if not slug:
        raise ValueError("figure name must contain letters or digits")
    return slug


def save_figure(fig: plt.Figure, name: str, out_dir: Path | None = None) -> Path:
    """Save a figure as PNG at dpi 150 into results/figures/ (or out_dir) and close it.

    Args:
        fig: the matplotlib figure.
        name: meaningful file name without extension, e.g. "roc_binary_test".
        out_dir: folder to save into; defaults to crimewatch.config.FIGURES_DIR.

    Returns:
        Path of the saved PNG.
    """
    out_dir = Path(out_dir) if out_dir is not None else FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{_slug(name)}.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _label(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    """Set title and axis labels (every report figure must have all three)."""
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def _select_split(df: pd.DataFrame, split: str | None) -> pd.DataFrame:
    """Keep only rows of one split when a 'split' column exists (predictions.csv has one)."""
    if split is not None and "split" in df.columns:
        df = df[df["split"] == split]
    if df.empty or df["label"].nunique() < 2:
        raise ValueError("need both classes (label 0 and 1) to draw ROC/PR curves")
    return df


def plot_roc_curves(results: Mapping[str, pd.DataFrame], split: str | None = "test",
                    title: str = "ROC curves", name: str = "roc_curves",
                    out_dir: Path | None = None) -> tuple[plt.Figure, Path]:
    """ROC curves of several models on one figure, with AUC in the legend.

    Args:
        results: {model_name: DataFrame with columns label (0/1) and score}, i.e. predictions.csv.
        split: only use rows of this split if a 'split' column exists (None = all rows).
        title, name, out_dir: figure title, file name and folder.

    Returns:
        (figure, saved path).
    """
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    for i, (model, df) in enumerate(results.items()):
        df = _select_split(df, split)
        fpr, tpr, _ = roc_curve(df["label"], df["score"])
        ax.plot(fpr, tpr, label=f"{model} (AUC = {auc(fpr, tpr):.3f})", **style_for(i))
    ax.plot([0, 1], [0, 1], color=GREY, linestyle=":", linewidth=1, label="Chance (AUC = 0.500)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    _label(ax, title, "False positive rate", "True positive rate (recall)")
    ax.legend(loc="lower right")
    return fig, save_figure(fig, name, out_dir)


def plot_pr_curves(results: Mapping[str, pd.DataFrame], split: str | None = "test",
                   title: str = "Precision-recall curves", name: str = "pr_curves",
                   out_dir: Path | None = None) -> tuple[plt.Figure, Path]:
    """Precision-recall curves of several models, with average precision (AP) in the legend.

    The dashed grey line is the crime rate of the data, the AP of a random classifier.

    Args:
        results: {model_name: DataFrame with columns label (0/1) and score}.
        split: only use rows of this split if a 'split' column exists (None = all rows).
        title, name, out_dir: figure title, file name and folder.

    Returns:
        (figure, saved path).
    """
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    base_rate = None
    for i, (model, df) in enumerate(results.items()):
        df = _select_split(df, split)
        precision, recall, _ = precision_recall_curve(df["label"], df["score"])
        ap = average_precision_score(df["label"], df["score"])
        ax.step(recall, precision, where="post", label=f"{model} (AP = {ap:.3f})", **style_for(i))
        base_rate = float(df["label"].mean())
    if base_rate is not None:
        ax.axhline(base_rate, color=GREY, linestyle=":", linewidth=1, label=f"Chance (AP = {base_rate:.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    _label(ax, title, "Recall", "Precision")
    ax.legend(loc="lower left")
    return fig, save_figure(fig, name, out_dir)


def plot_confusion_matrix(y_true: Sequence, y_pred: Sequence, class_names: Sequence[str],
                          normalize: bool = True, title: str = "Confusion matrix",
                          name: str = "confusion_matrix",
                          out_dir: Path | None = None) -> tuple[plt.Figure, Path]:
    """Confusion matrix heatmap for the binary or 14-class task.

    Args:
        y_true, y_pred: true and predicted labels, given as class names or as integer indices
            into class_names.
        class_names: class names in display order (rows = true, columns = predicted).
        normalize: if True, each row sums to 1 (share of each true class), which is fair to
            rare classes; if False, raw counts.
        title, name, out_dir: figure title, file name and folder.

    Returns:
        (figure, saved path).
    """
    class_names = list(class_names)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.dtype.kind in "iub":  # integers -> names
        y_true = np.array(class_names, dtype=object)[y_true]
        y_pred = np.array(class_names, dtype=object)[y_pred]
    cm = confusion_matrix(y_true, y_pred, labels=class_names).astype(float)
    if normalize:
        cm = np.divide(cm, cm.sum(axis=1, keepdims=True), out=np.zeros_like(cm), where=cm.sum(axis=1, keepdims=True) > 0)

    n = len(class_names)
    size = max(4.5, 0.55 * n + 2)
    fig, ax = plt.subplots(figsize=(size + 1, size))
    im = ax.imshow(cm, cmap=SEQUENTIAL_CMAP, vmin=0, vmax=1 if normalize else None)
    ax.grid(False)
    ax.set_xticks(range(n), class_names, rotation=45 if n > 2 else 0, ha="right" if n > 2 else "center")
    ax.set_yticks(range(n), class_names)
    fmt = "{:.2f}" if normalize else "{:.0f}"
    threshold = (cm.max() or 1) / 2
    for r in range(n):
        for c in range(n):
            ax.text(c, r, fmt.format(cm[r, c]), ha="center", va="center", fontsize=8 if n > 6 else 10,
                    color="white" if cm[r, c] > threshold else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Share of true class" if normalize else "Count")
    _label(ax, title, "Predicted class", "True class")
    return fig, save_figure(fig, name, out_dir)


def plot_learning_curves(history_df: pd.DataFrame, title: str = "Learning curves",
                         name: str = "learning_curves",
                         out_dir: Path | None = None) -> tuple[plt.Figure, Path]:
    """Training vs validation curves per epoch: one panel per quantity (loss, then each metric).

    Args:
        history_df: one row per epoch with an 'epoch' column and columns named train_<x> and/or
            val_<x>, e.g. train_loss, val_loss, val_auc. Train is solid, validation dashed.
        title, name, out_dir: figure title, file name and folder.

    Returns:
        (figure, saved path).
    """
    if "epoch" not in history_df.columns:
        raise ValueError("history_df needs an 'epoch' column")
    quantities: list[str] = []
    for col in history_df.columns:
        match = re.fullmatch(r"(train|val)_(.+)", col)
        if match and match.group(2) not in quantities:
            quantities.append(match.group(2))
    if not quantities:
        raise ValueError("history_df needs columns named train_<x> or val_<x>")
    quantities.sort(key=lambda q: q != "loss")  # loss first

    fig, axes = plt.subplots(1, len(quantities), figsize=(5.0 * len(quantities), 4.0), squeeze=False)
    for ax, q in zip(axes[0], quantities):
        for i, split in enumerate(["train", "val"]):
            col = f"{split}_{q}"
            if col in history_df.columns:
                ax.plot(history_df["epoch"], history_df[col], marker="o", markersize=4,
                        label="Train" if split == "train" else "Validation", **style_for(i))
        _label(ax, q.replace("_", " ").capitalize(), "Epoch", q.replace("_", " "))
        ax.legend()
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig, save_figure(fig, name, out_dir)


def plot_segment_timeline(segment_scores: pd.DataFrame,
                          gt_intervals: Sequence[tuple[float, float]] | None = None,
                          threshold: float | None = None, title: str = "Anomaly score over time",
                          name: str = "segment_timeline",
                          out_dir: Path | None = None) -> tuple[plt.Figure, Path]:
    """Anomaly score of each segment of one video over time (what an operator would look at).

    Args:
        segment_scores: rows of segment_scores.csv for ONE video, columns start_sec, end_sec, score.
        gt_intervals: optional ground-truth crime intervals [(start_sec, end_sec), ...], shaded.
        threshold: optional decision threshold (chosen on validation), drawn as a dashed line.
        title, name, out_dir: figure title, file name and folder.

    Returns:
        (figure, saved path).
    """
    if "video_id" in segment_scores.columns and segment_scores["video_id"].nunique() > 1:
        raise ValueError("plot_segment_timeline expects the segments of a single video")
    df = segment_scores.sort_values("start_sec")
    fig, ax = plt.subplots(figsize=(9.0, 3.6))
    for i, (start, end) in enumerate(gt_intervals or []):
        ax.axvspan(start, end, color=GT_COLOR, alpha=0.15, linewidth=0,
                   label="Ground-truth crime" if i == 0 else None)
    # Each segment's score holds from its start to its end: a step line, closed at the last end.
    x = np.append(df["start_sec"].to_numpy(), df["end_sec"].iloc[-1])
    y = np.append(df["score"].to_numpy(), df["score"].iloc[-1])
    ax.step(x, y, where="post", label="Segment score", **style_for(0))
    if threshold is not None:
        ax.axhline(threshold, color=GREY, linestyle="--", linewidth=1.2, label=f"Threshold = {threshold:.2f}")
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(0, max(1.0, float(df["score"].max())) * 1.02)
    _label(ax, title, "Time (s)", "Anomaly score")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)  # below the axes: never covers a peak
    return fig, save_figure(fig, name, out_dir)


def plot_class_counts(table: pd.DataFrame, columns: Sequence[str], labels: Sequence[str] | None = None,
                      title: str = "Videos per class", xlabel: str = "Number of videos",
                      ylabel: str = "Class", name: str = "class_counts",
                      out_dir: Path | None = None) -> tuple[plt.Figure, Path]:
    """Horizontal grouped bars: one row per class, one bar per column (e.g. train vs test).

    Horizontal bars keep long class names readable. Each bar has its value written at its end.

    Args:
        table: DataFrame indexed by class name (e.g. crimewatch.eda.class_count_table).
        columns: columns of table to draw, e.g. ["train_n", "test_n"] or ["train_pct", "test_pct"].
        labels: legend names for the columns (default: the column names).
        title, xlabel, ylabel, name, out_dir: figure text, file name and folder.

    Returns:
        (figure, saved path).
    """
    labels = list(labels) if labels is not None else list(columns)
    n_classes, n_bars = len(table), len(columns)
    height = 0.8 / n_bars
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * n_classes * max(1, n_bars / 1.5) + 1.2))
    y = np.arange(n_classes)
    for i, (col, label) in enumerate(zip(columns, labels)):
        pos = y - 0.4 + height * (i + 0.5)
        bars = ax.barh(pos, table[col], height=height * 0.9, color=PALETTE[i % len(PALETTE)], label=label)
        is_pct = str(col).endswith("pct")
        ax.bar_label(bars, labels=[f"{v:.1f}%" if is_pct else f"{v:.0f}" for v in table[col]],
                     padding=2, fontsize=8, color="#333333")
    ax.set_yticks(y, table.index)
    ax.invert_yaxis()  # first class at the top
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, float(table[list(columns)].to_numpy().max()) * 1.15)
    _label(ax, title, xlabel, ylabel)
    if n_bars > 1:
        ax.legend(loc="lower right")
    return fig, save_figure(fig, name, out_dir)


def plot_values_by_group(df: pd.DataFrame, group_col: str, value_col: str, order: Sequence[str] | None = None,
                         log_x: bool = False, ref_line: float | None = None, ref_label: str | None = None,
                         point_label: str = "One event", title: str = "Values by group", xlabel: str = "Value", ylabel: str = "Group",
                         name: str = "values_by_group",
                         out_dir: Path | None = None) -> tuple[plt.Figure, Path]:
    """One dot per row, one line per group, with the group median as a black tick.

    Better than a box plot when some groups have only a few values: every value stays visible.

    Args:
        df: data with one row per observation.
        group_col: column with the group (e.g. class_name).
        value_col: numeric column to plot (e.g. duration_sec).
        order: order of the groups top to bottom (default: sorted by median, largest first).
        log_x: use a log scale on x (values spanning seconds to minutes).
        ref_line: optional vertical reference line (e.g. the 8 s segment length), with ref_label.
        point_label: legend text for one dot (e.g. "One event" or "One video").
        title, xlabel, ylabel, name, out_dir: figure text, file name and folder.

    Returns:
        (figure, saved path).
    """
    medians = df.groupby(group_col)[value_col].median()
    order = list(order) if order is not None else list(medians.sort_values(ascending=False).index)
    rng = np.random.default_rng(42)  # small vertical jitter so overlapping dots stay visible
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(order) + 1.2))
    for i, group in enumerate(order):
        values = df.loc[df[group_col] == group, value_col]
        ax.scatter(values, i + rng.uniform(-0.15, 0.15, len(values)), s=28, color=PALETTE[0],
                   alpha=0.7, edgecolor="white", linewidth=0.6, label=point_label if i == 0 else None)
        ax.plot([medians[group]] * 2, [i - 0.3, i + 0.3], color="black", linewidth=2.2,
                label="Median" if i == 0 else None)
    if ref_line is not None:
        ax.axvline(ref_line, color=GREY, linestyle="--", linewidth=1.2, label=ref_label)
    if log_x:
        ax.set_xscale("log")
    ax.set_yticks(range(len(order)), [f"{g} (n={int((df[group_col] == g).sum())})" for g in order])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    _label(ax, title, xlabel, ylabel)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12 - 0.6 / len(order)), ncol=3)
    return fig, save_figure(fig, name, out_dir)


def plot_histogram(values: Sequence[float], bins: int | Sequence[float] = 30, log_x: bool = False,
                   ref_line: float | None = None, ref_label: str | None = None,
                   title: str = "Histogram", xlabel: str = "Value", ylabel: str = "Count",
                   name: str = "histogram", out_dir: Path | None = None) -> tuple[plt.Figure, Path]:
    """Histogram of one variable, with an optional vertical reference line (e.g. the median or 8 s).

    Args:
        values: the numbers to count.
        bins: number of bins or explicit bin edges. With log_x, bins are spaced evenly on the log scale.
        log_x: log scale on x, for values spanning several orders of magnitude.
        ref_line, ref_label: optional dashed vertical line and its legend text.
        title, xlabel, ylabel, name, out_dir: figure text, file name and folder.

    Returns:
        (figure, saved path).
    """
    values = np.asarray(values, dtype=float)
    if log_x and isinstance(bins, int):
        positive = values[values > 0]
        bins = np.geomspace(positive.min(), positive.max(), bins + 1)
    fig, ax = plt.subplots()
    ax.hist(values, bins=bins, color=PALETTE[0], edgecolor="white", linewidth=0.8)
    if ref_line is not None:
        ax.axvline(ref_line, color=GREY, linestyle="--", linewidth=1.2, label=ref_label)
        if ref_label:
            ax.legend()
    if log_x:
        ax.set_xscale("log")
    ax.grid(axis="x", visible=False)
    _label(ax, title, xlabel, ylabel)
    return fig, save_figure(fig, name, out_dir)


def plot_embedding(points: np.ndarray, groups: Sequence[str], order: Sequence[str] | None = None,
                   small_multiples: bool = False, title: str = "2-D map of the videos",
                   xlabel: str = "Dimension 1", ylabel: str = "Dimension 2", name: str = "embedding",
                   out_dir: Path | None = None) -> tuple[plt.Figure, Path]:
    """Scatter plot of a 2-D embedding (e.g. t-SNE), one dot per video, coloured by group.

    With many groups, colours become impossible to tell apart, so ``small_multiples=True`` draws one
    small panel per group: that group in colour on top of all other points in light grey.

    Args:
        points: array of shape (n, 2).
        groups: group of each point (e.g. "Crime" / "Normal", or the class name).
        order: groups in display order (default: sorted).
        small_multiples: one panel per group instead of one panel with one colour per group.
        title, xlabel, ylabel, name, out_dir: figure text, file name and folder.

    Returns:
        (figure, saved path).
    """
    points, groups = np.asarray(points), np.asarray(groups)
    order = list(order) if order is not None else sorted(set(groups))
    if not small_multiples:
        fig, ax = plt.subplots(figsize=(6.4, 5.6))
        for i, group in enumerate(order):
            mask = groups == group
            ax.scatter(points[mask, 0], points[mask, 1], s=10, alpha=0.6, color=PALETTE[i % len(PALETTE)],
                       linewidth=0, label=f"{group} (n={mask.sum()})")
        ax.set_xticks([]), ax.set_yticks([])
        _label(ax, title, xlabel, ylabel)
        ax.legend(markerscale=2)
        return fig, save_figure(fig, name, out_dir)

    ncols = 4
    nrows = int(np.ceil(len(order) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 2.8 * nrows), squeeze=False)
    for ax, group in zip(axes.flat, order):
        mask = groups == group
        ax.scatter(points[~mask, 0], points[~mask, 1], s=4, color="#DDDDDD", linewidth=0)
        ax.scatter(points[mask, 0], points[mask, 1], s=8, color=PALETTE[0], linewidth=0)
        ax.set_title(f"{group} (n={mask.sum()})", fontsize=10, fontweight="normal")
        ax.set_xticks([]), ax.set_yticks([])
    for ax in list(axes.flat)[len(order):]:
        ax.set_visible(False)
    fig.supxlabel(xlabel)
    fig.supylabel(ylabel)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig, save_figure(fig, name, out_dir)
