"""
Class-balanced test metrics for the repeated-split runs (addresses Checkpoint 2 feedback).

Accuracy alone rewards predicting the majority class (single-phase, 78.6% of every test set). This script reads the
saved test predictions of every split and reports, next to the majority-class baseline:
    accuracy, balanced accuracy (= macro recall), macro-F1, and recall of each class.
Nothing is re-fit: inputs are results_repeated_split/seed_<s>/test/test_predictions.csv (written by
conductor_repeated_split.py). Mapper "unassigned" predictions (-1) count as incorrect, as in the confusion matrices.

Outputs (results_class_balanced/):
    class_balanced_per_split.csv    one row per (split, method)
    class_balanced_summary.csv      mean, std over splits, plus per-class recall pooled over all splits
    class_balanced_metrics.png      one panel per metric, mean +/- std over splits, majority baseline dashed

Run:  python conductor_class_balanced.py   (from the project folder, after conductor_repeated_split.py)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, recall_score

# kept literal (not imported from conductor_repeated_split) so this script runs without torch / kmapper
CONFIG = {
    "input_root": "./results_repeated_split",
    "output_root": "./results_class_balanced",
    "seeds": list(range(10)),
    "true_col": "true",
    "target_col": "continuous phases",               # label column in each split's master_dataset_split.csv
    "classes": {0: "zero-phase", 1: "single-phase", 2: "multi-phase"},
    # display name -> prediction column in test_predictions.csv (None = majority-class baseline)
    "methods": {"FFT": "fft_logreg", "K-means": "kmeans_vote", "Mapper": "mapper_vote", "Majority": None},
    "colors": {"FFT": "#00539f", "K-means": "#ffd200", "Mapper": "#7f7f7f"},
    # every metric here is higher-is-better, so every panel label carries an up arrow
    "panels": [("accuracy", "accuracy ↑"),
               ("balanced_accuracy", "balanced accuracy ↑"),
               ("macro_f1", "macro-F1 ↑"),
               ("recall_0", "zero-phase recall ↑"),
               ("recall_2", "multi-phase recall ↑")],
    "plots": {"show": False, "dpi": 300},
}


def load_predictions(root, seeds):
    frames = [pd.read_csv(Path(root) / f"seed_{s}" / "test" / "test_predictions.csv").assign(split=s) for s in seeds]
    return pd.concat(frames, ignore_index=True)


def majority_prediction(seed_dir, target_col):
    """Majority class of the split's DEVELOPMENT set (what a constant predictor would learn)."""
    master = pd.read_csv(seed_dir / "master_dataset_split.csv")
    return int(master.loc[master["split"] == "dev", target_col].mode()[0])


def class_metrics(y_true, y_pred, labels):
    rec = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    out = {"accuracy": accuracy_score(y_true, y_pred),
           "balanced_accuracy": float(np.mean(rec)),          # unassigned (-1) count as misses
           "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)}
    out.update({f"recall_{c}": r for c, r in zip(labels, rec)})
    return out


def per_split_table(preds, cfg):
    labels = list(cfg["classes"])
    rows = []
    for s, df in preds.groupby("split"):
        y_true = df[cfg["true_col"]].to_numpy()
        for name, col in cfg["methods"].items():
            if col is None:
                maj = majority_prediction(Path(cfg["input_root"]) / f"seed_{s}", cfg["target_col"])
                y_pred = np.full_like(y_true, maj)
            else:
                y_pred = df[col].to_numpy()
            rows.append({"split": s, "method": name, "n_test": len(y_true),
                         "n_unassigned": int((~np.isin(y_pred, labels)).sum()),
                         **class_metrics(y_true, y_pred, labels)})
    return pd.DataFrame(rows)


def summary_table(per_split, preds, cfg):
    metric_cols = [c for c in per_split.columns if c not in ("split", "method", "n_test", "n_unassigned")]
    agg = per_split.groupby("method", sort=False)[metric_cols].agg(["mean", "std"])
    agg.columns = [f"{m}_{stat}" for m, stat in agg.columns]
    agg["n_unassigned_total"] = per_split.groupby("method", sort=False)["n_unassigned"].sum()
    # pooled recall over all splits (matches the pooled confusion matrices)
    y_true = preds[cfg["true_col"]].to_numpy()
    for name, col in cfg["methods"].items():
        if col is None:
            continue
        rec = recall_score(y_true, preds[col].to_numpy(), labels=list(cfg["classes"]), average=None, zero_division=0)
        for c, r in zip(cfg["classes"], rec):
            agg.loc[name, f"pooled_recall_{c}"] = r
    return agg.reset_index()


def plot_metrics(per_split, cfg, path):
    methods = [m for m, col in cfg["methods"].items() if col is not None]
    base = per_split[per_split["method"] == "Majority"]
    fig, axes = plt.subplots(1, len(cfg["panels"]), figsize=(3.0 * len(cfg["panels"]), 3.6), sharey=True)
    x = np.arange(len(methods))
    for ax, (metric, label) in zip(axes, cfg["panels"]):
        g = per_split.groupby("method")[metric]
        means, stds = g.mean().reindex(methods), g.std().reindex(methods)
        ax.bar(x, means, yerr=stds, width=0.65, capsize=4, color=[cfg["colors"][m] for m in methods],
               edgecolor="black", linewidth=0.8, error_kw={"elinewidth": 1.0})
        b = base[metric].mean()
        ax.axhline(b, color="black", linestyle="--", linewidth=1.2)
        ax.text(len(methods) - 0.5, b + 0.015, f"majority {b:.3f}", ha="right", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, fontsize=10, fontweight="bold")
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_ylim(0, 1)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("test score (mean ± std over 10 splits)", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=cfg["plots"]["dpi"], bbox_inches="tight")
    if cfg["plots"]["show"]:
        plt.show()
    plt.close(fig)


def main(cfg=CONFIG):
    out = Path(cfg["output_root"])
    out.mkdir(parents=True, exist_ok=True)
    preds = load_predictions(cfg["input_root"], cfg["seeds"])
    per_split = per_split_table(preds, cfg)
    summary = summary_table(per_split, preds, cfg)

    per_split.to_csv(out / "class_balanced_per_split.csv", index=False)
    summary.to_csv(out / "class_balanced_summary.csv", index=False)
    plot_metrics(per_split, cfg, out / "class_balanced_metrics.png")

    show = ["method"] + [f"{m}_mean" for m, _ in cfg["panels"]] + ["recall_1_mean", "n_unassigned_total"]
    print(summary[show].round(3).to_string(index=False))
    print(f"\nsaved to '{out}'")


if __name__ == "__main__":
    main()
