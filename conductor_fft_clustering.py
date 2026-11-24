#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Conductor: K-means and Mapper on FFT radial-profile features (backbone swap; Checkpoint 2 completion plan).

Question: is the failure of the unsupervised heads caused by the MoCo-v2 backbone or by the clustering heads?
Everything is held fixed except the input features:
  - same 10 dev/test splits (each split's master_dataset_split.csv is read from results_repeated_split/seed_<s>/)
  - same K-means settings (conductor_test), same Mapper grid / resampling (conductor_dev)
  - same automatic Mapper selection rule on the dev set (conductor_repeated_split)
  - features = log10 FFT radial profiles, exactly as fed to the logistic regression (multinomial_logistic_regression)

FFT features do not depend on the split, so they are computed once for all 629 images and re-partitioned per split.
The test set of a split is never used to choose anything.

Outputs (results_fft_clustering/):
  seed_<s>/dev/mapper_grid_search.csv, seed_<s>/mapper_selection.csv, seed_<s>/test/test_{summary,predictions}.csv
  selections.csv                      Mapper setting selected per split
  test_summary_per_split.csv          one row per (split, head)
  backbone_comparison.csv             MoCo vs FFT features, per head: mean / std over splits
  backbone_comparison.png             same, as bars (majority baseline dashed where it is defined)
  runtime.csv

Run:  python conductor_fft_clustering.py   (from the project folder, after conductor_repeated_split.py)
"""

import copy
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from conductor_dev import CONFIG as DEV_CONFIG
from conductor_test import CONFIG as TEST_CONFIG
from conductor_repeated_split import CONFIG as SPLIT_CONFIG, write_split_features
from conductor_class_balanced import class_metrics
from multinomial_logistic_regression import load_master_split_labels, extract_dataset_features_by_split
from apply_kmeans import evaluate_kmeans_on_test
from apply_mapper import evaluate_mapper_on_test, run_mapper_subsample_stability
from seed_summary import select_by_rank_sum
from runtime_log import RuntimeLog


CONFIG = {
    "seeds": SPLIT_CONFIG["seeds"],
    "splits_root": SPLIT_CONFIG["output_root"],            # source of the split CSVs and of the MoCo results
    "output_root": "./results_fft_clustering",
    "feature_prefix": "fft_features",                       # -> results_fft_clustering/seed_<s>/fft_features_{dev,test}_*.npy
    "labels_csv": DEV_CONFIG["paths"]["labels_csv"],
    "images_dir": DEV_CONFIG["paths"]["images_dir"],
    "columns": DEV_CONFIG["columns"],
    "use_1d_radial": DEV_CONFIG["fft"]["use_1d_radial"],
    "kmeans": TEST_CONFIG["kmeans"],
    "mapper_fixed": DEV_CONFIG["mapper"]["fixed"],
    "mapper_grid": DEV_CONFIG["mapper"]["grid_search"],
    "mapper_dev_resample": DEV_CONFIG["mapper"]["resample"],
    "mapper_test_resample": TEST_CONFIG["mapper"]["resample"],
    "mapper_selection": SPLIT_CONFIG["selection"]["mapper"],
    "classes": [0, 1, 2],
    "plot_style": {"marker": "o", "color": "#00539f"},
    "plots": {"show": False, "dpi": 300},
    # comparison figure: (column in test_summary_per_split, panel title); every metric is higher-is-better
    "compare_panels": [("balanced_accuracy", "balanced accuracy ↑"), ("macro_f1", "macro-F1 ↑"),
                       ("test_ari", "ARI ↑"), ("test_silhouette", "silhouette ↑")],
    "compare_colors": {"MoCo": "#bdbdbd", "FFT": "#00539f"},
}


def build_fft_cache(cfg):
    """log10 FFT radial profiles for every labelled image -> (X, y, names), same order as the image folder."""
    cols = cfg["columns"]
    label_map, meta = load_master_split_labels(csv_path=cfg["labels_csv"], name_col=cols["name"],
                                               label_col=cols["target"])
    X, feat_df = extract_dataset_features_by_split(images_dir=cfg["images_dir"], label_map=label_map,
                                                   df_metadata=meta, name_col=cols["name"],
                                                   use_1d_radial=cfg["use_1d_radial"])
    y = feat_df[cols["target"]].to_numpy(dtype=int)
    names = np.array(feat_df[cols["name"]].astype(str).tolist(), dtype=str)   # fixed-width str: loads without pickle
    print(f"FFT features: {X.shape[0]} images x {X.shape[1]} features")
    return X, y, names


def run_split(seed, cache, cfg, plot_kw):
    cols = cfg["columns"]
    seed_dir = Path(cfg["output_root"]) / f"seed_{seed}"
    (seed_dir / "dev").mkdir(parents=True, exist_ok=True)
    (seed_dir / "test").mkdir(parents=True, exist_ok=True)
    master_csv = str(Path(cfg["splits_root"]) / f"seed_{seed}" / "master_dataset_split.csv")
    prefix = str(seed_dir / cfg["feature_prefix"])
    write_split_features(cache, master_csv=master_csv, name_col=cols["name"], prefix=prefix)
    dev_prefix, test_prefix = f"{prefix}_dev", f"{prefix}_test"

    # dev: Mapper grid search (subsample stability), then the fixed selection rule
    keys, values = zip(*cfg["mapper_grid"].items())
    rows = []
    for combo in product(*values):
        grid = dict(zip(keys, combo))
        tag = "_".join(f"{k}-{v:g}" for k, v in grid.items())
        _, summary = run_mapper_subsample_stability(
            feature_prefix=dev_prefix, csv_path=master_csv, name_col=cols["name"], split_tag="dev",
            mapper_params={**cfg["mapper_fixed"], **grid}, random_state=seed, resample=cfg["mapper_dev_resample"],
            plot_style=cfg["plot_style"],
            plot_path=seed_dir / "dev" / f"mapper_subsamples_{tag}.png" if cfg.get("dev_subsample_plots", True) else None,
            **plot_kw)
        rows.append({**grid, **summary})
    grid_df = pd.DataFrame(rows)
    grid_df.to_csv(seed_dir / "dev" / "mapper_grid_search.csv", index=False)
    pick, ranked = select_by_rank_sum(grid_df, criteria=cfg["mapper_selection"])
    ranked.to_csv(seed_dir / "mapper_selection.csv", index=False)
    sel = {k: type(cfg["mapper_grid"][k][0])(pick[k]) for k in keys}
    print(f"\n[SELECTED] split {seed}: {sel}")

    # test: K-means and Mapper fitted on dev, scored once on test
    km = evaluate_kmeans_on_test(dev_prefix=dev_prefix, test_prefix=test_prefix, csv_path=master_csv,
                                 name_col=cols["name"], n_components=cfg["kmeans"]["pca_components"],
                                 n_clusters=cfg["kmeans"]["n_clusters"], n_init=cfg["kmeans"]["n_init"],
                                 random_state=seed)
    mp_params = {**cfg["mapper_fixed"], **sel}
    mp = evaluate_mapper_on_test(dev_prefix=dev_prefix, test_prefix=test_prefix, csv_path=master_csv,
                                 name_col=cols["name"], mapper_params=mp_params, random_state=seed, output_html=None)
    _, mp_sub = run_mapper_subsample_stability(
        feature_prefix=test_prefix, csv_path=master_csv, name_col=cols["name"], split_tag="test",
        mapper_params=mp_params, random_state=seed, resample=cfg["mapper_test_resample"],
        plot_style=cfg["plot_style"], plot_path=seed_dir / "test" / "mapper_test_subsamples.png", **plot_kw)
    mp.update({f"sub_{k}": v for k, v in mp_sub.items() if not k.startswith("ref_")})
    km["method"], mp["method"] = "FFT + K-means", "FFT + Mapper (majority vote)"

    per_sample = ("names", "y_true", "y_pred", "y_vote")
    summary = pd.DataFrame([{k: v for k, v in r.items() if k not in per_sample} for r in (km, mp)])
    summary.to_csv(seed_dir / "test" / "test_summary.csv", index=False)
    preds = pd.DataFrame({cols["name"]: km["names"], "true": km["y_true"], "kmeans_cluster": km["y_pred"],
                          "kmeans_vote": km["y_vote"]})
    preds = preds.merge(pd.DataFrame({cols["name"]: mp["names"], "mapper_vote": mp["y_pred"]}), on=cols["name"])
    preds.to_csv(seed_dir / "test" / "test_predictions.csv", index=False)
    return {"seed": seed, **sel}, summary.assign(seed=seed), preds


def head_table(root, seeds, backbone, classes, summary_frames=None):
    """One row per (split, head) with ARI / NMI / silhouette / stability + class-balanced metrics."""
    rows = []
    for s in seeds:
        d = Path(root) / f"seed_{s}" / "test"
        summ = summary_frames[s] if summary_frames else pd.read_csv(d / "test_summary.csv")
        preds = pd.read_csv(d / "test_predictions.csv")
        for head, col, key in (("K-means", "kmeans_vote", "K-means"), ("Mapper", "mapper_vote", "Mapper")):
            r = summ[summ["method"].str.contains(key)].iloc[0]
            rows.append({"seed": s, "backbone": backbone, "head": head,
                         **class_metrics(preds["true"].to_numpy(), preds[col].to_numpy(), classes),
                         "test_ari": r["test_ari"], "test_nmi": r["test_nmi"], "test_silhouette": r["test_silhouette"],
                         "n_unassigned": int((~preds[col].isin(classes)).sum()),
                         "test_stability": r.get("sub_mean_stability", np.nan)})
    return pd.DataFrame(rows)


def plot_comparison(per_split, cfg, path):
    heads, backbones = ["K-means", "Mapper"], ["MoCo", "FFT"]
    panels = cfg["compare_panels"]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.6))
    x, w = np.arange(len(heads)), 0.36
    for ax, (metric, title) in zip(axes, panels):
        for i, bb in enumerate(backbones):
            g = per_split[per_split["backbone"] == bb].groupby("head")[metric]
            m, s = g.mean().reindex(heads), g.std().reindex(heads)
            ax.bar(x + (i - 0.5) * w, m, w, yerr=s, capsize=3, color=cfg["compare_colors"][bb], edgecolor="black",
                   linewidth=0.8, label=f"{bb} features", error_kw={"elinewidth": 1.0})
        if metric in ("balanced_accuracy", "macro_f1"):
            base = {"balanced_accuracy": 1 / 3, "macro_f1": cfg["majority_macro_f1"]}[metric]
            ax.axhline(base, color="black", linestyle="--", linewidth=1.2)
            ax.text(x[0] - 0.4, base * 1.03, f"majority {base:.3f}", ha="left", va="bottom", fontsize=8)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(heads, fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("test score (mean ± std over 10 splits)", fontsize=10, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(path, dpi=cfg["plots"]["dpi"], bbox_inches="tight")
    if cfg["plots"]["show"]:
        plt.show()
    plt.close(fig)


def main(cfg=CONFIG):
    root = Path(cfg["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    plot_kw = {"show_plot": cfg["plots"]["show"], "dpi": cfg["plots"]["dpi"]}
    timer = RuntimeLog()

    with timer.stage("FFT feature extraction (all images)"):
        cache = build_fft_cache(cfg)

    selections, summaries = [], {}
    for seed in cfg["seeds"]:
        print(f"\n################ split {seed} (FFT features) ################")
        with timer.stage(f"split {seed}"):
            sel, summ, _ = run_split(seed, cache, cfg, plot_kw)
        selections.append(sel)
        summaries[seed] = summ
    pd.DataFrame(selections).to_csv(root / "selections.csv", index=False)

    fft_tab = head_table(root, cfg["seeds"], "FFT", cfg["classes"], summaries)
    moco_tab = head_table(cfg["splits_root"], cfg["seeds"], "MoCo", cfg["classes"])
    per_split = pd.concat([moco_tab, fft_tab], ignore_index=True)
    per_split.to_csv(root / "test_summary_per_split.csv", index=False)

    metrics = [c for c in per_split.columns if c not in ("seed", "backbone", "head")]
    comp = per_split.groupby(["head", "backbone"], sort=False)[metrics].agg(["mean", "std"])
    comp.columns = [f"{m}_{s}" for m, s in comp.columns]
    comp.reset_index().to_csv(root / "backbone_comparison.csv", index=False)

    # majority-baseline macro-F1 (constant single-phase predictor) for the dashed line
    y = pd.read_csv(Path(cfg["splits_root"]) / "seed_0" / "test" / "test_predictions.csv")["true"].to_numpy()
    cfg = {**cfg, "majority_macro_f1": class_metrics(y, np.ones_like(y), cfg["classes"])["macro_f1"]}
    plot_comparison(per_split, cfg, root / "backbone_comparison.png")

    show = ["balanced_accuracy", "macro_f1", "recall_0", "recall_2", "test_ari", "test_silhouette", "test_stability"]
    print("\n=== MoCo vs FFT features (mean over splits) ===")
    print(per_split.groupby(["head", "backbone"])[show + ["n_unassigned"]]
          .agg({**{m: "mean" for m in show}, "n_unassigned": "sum"}).round(3).to_string())
    print("\n=== Mapper selections (FFT features) ===")
    print(pd.DataFrame(selections).to_string(index=False))
    timer.save(root / "runtime.csv")


if __name__ == "__main__":
    main()
