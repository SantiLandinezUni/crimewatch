"""Tests for crimewatch.viz: every helper saves a PNG with a title and axis labels (tiny fake data)."""

import numpy as np
import pandas as pd
import pytest

from crimewatch import viz


@pytest.fixture
def predictions() -> dict[str, pd.DataFrame]:
    """Two fake models in the predictions.csv format (val and test rows)."""
    rng = np.random.default_rng(42)
    out = {}
    for model, signal in [("baseline", 0.5), ("cnn", 1.5)]:
        label = np.tile([0, 0, 1, 1], 10)  # both classes in val and in test
        out[model] = pd.DataFrame({"video_id": [f"v{i}" for i in range(40)],
                                   "split": ["val", "test"] * 20, "label": label,
                                   "score": 1 / (1 + np.exp(-(signal * label + rng.normal(size=40))))})
    return out


def _check(fig, path, title_contains):
    assert path.exists() and path.suffix == ".png" and path.stat().st_size > 0
    ax = fig.axes[0]
    assert ax.get_xlabel() and ax.get_ylabel()
    titles = [a.get_title() for a in fig.axes] + [fig._suptitle.get_text() if fig._suptitle else ""]
    assert any(title_contains in t for t in titles)


def test_save_figure_uses_slug_name_and_dpi(tmp_path):
    import matplotlib.pyplot as plt
    from PIL import Image
    fig, ax = plt.subplots(figsize=(2, 1))
    path = viz.save_figure(fig, "ROC curves (test)", out_dir=tmp_path)
    assert path.name == "roc_curves_test.png"
    assert round(Image.open(path).info["dpi"][0]) == 150


def test_roc_and_pr_curves(predictions, tmp_path):
    fig, path = viz.plot_roc_curves(predictions, title="ROC test", name="roc", out_dir=tmp_path)
    _check(fig, path, "ROC test")
    assert len(fig.axes[0].get_legend().get_texts()) == 3  # two models + chance
    fig, path = viz.plot_pr_curves(predictions, split="val", name="pr", out_dir=tmp_path)
    _check(fig, path, "Precision-recall")


def test_confusion_matrix_names_and_indices(tmp_path):
    names = ["Normal", "Abuse", "Arson"]
    fig, path = viz.plot_confusion_matrix([0, 1, 2, 2], [0, 2, 2, 1], names, out_dir=tmp_path)
    _check(fig, path, "Confusion")
    fig, path = viz.plot_confusion_matrix(["Normal", "Abuse"], ["Normal", "Normal"], names,
                                          normalize=False, name="cm_counts", out_dir=tmp_path)
    _check(fig, path, "Confusion")


def test_learning_curves(tmp_path):
    history = pd.DataFrame({"epoch": [1, 2, 3], "train_loss": [0.9, 0.6, 0.4],
                            "val_loss": [1.0, 0.8, 0.7], "val_auc": [0.6, 0.7, 0.75]})
    fig, path = viz.plot_learning_curves(history, out_dir=tmp_path)
    _check(fig, path, "Learning curves")
    assert len(fig.axes) == 2  # one panel for loss, one for auc


def test_segment_timeline(tmp_path):
    seg = pd.DataFrame({"video_id": "Abuse001_x264", "segment_idx": range(4),
                        "start_sec": [0, 8, 16, 24], "end_sec": [8, 16, 24, 32],
                        "score": [0.1, 0.7, 0.9, 0.2]})
    fig, path = viz.plot_segment_timeline(seg, gt_intervals=[(9, 22)], threshold=0.5, out_dir=tmp_path)
    _check(fig, path, "Anomaly score")


def test_errors_on_bad_input(predictions, tmp_path):
    only_one_class = {"m": pd.DataFrame({"label": [1, 1], "score": [0.2, 0.8]})}
    with pytest.raises(ValueError):
        viz.plot_roc_curves(only_one_class, out_dir=tmp_path)
    with pytest.raises(ValueError):
        viz.plot_learning_curves(pd.DataFrame({"loss": [1.0]}), out_dir=tmp_path)


def test_eda_plots(tmp_path):
    table = pd.DataFrame({"train_n": [800, 48], "test_n": [150, 2], "train_pct": [49.7, 3.0],
                          "test_pct": [51.7, 0.7]}, index=["Normal", "Abuse"])
    fig, path = viz.plot_class_counts(table, ["train_n", "test_n"], ["Train", "Test"], out_dir=tmp_path)
    _check(fig, path, "Videos per class")
    events = pd.DataFrame({"class_name": ["Abuse", "Abuse", "Arson"], "duration_sec": [2.5, 9.0, 20.0]})
    fig, path = viz.plot_values_by_group(events, "class_name", "duration_sec", log_x=True, ref_line=8,
                                         ref_label="8 s segment", out_dir=tmp_path)
    _check(fig, path, "Values by group")
    fig, path = viz.plot_histogram(events["duration_sec"], bins=5, log_x=True, ref_line=8, out_dir=tmp_path)
    _check(fig, path, "Histogram")


def test_plot_embedding(tmp_path):
    rng = np.random.default_rng(0)
    points = rng.normal(size=(30, 2))
    groups = ["Crime"] * 15 + ["Normal"] * 15
    fig, path = viz.plot_embedding(points, groups, title="t-SNE test", out_dir=tmp_path)
    _check(fig, path, "t-SNE test")
    classes = ["Abuse", "Arson", "Normal"] * 10
    fig, path = viz.plot_embedding(points, classes, small_multiples=True, title="By class",
                                   name="emb_classes", out_dir=tmp_path)
    assert path.exists() and fig._suptitle.get_text() == "By class"
    assert sum(ax.get_visible() for ax in fig.axes) == 3
