#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Conductor: FOLLOW-UP. Mapper on FFT radial-profile features with an expanded DBSCAN eps grid.

Why: with the original grid (eps in {0.15, 0.4}), eps = 0.4, the upper edge, was selected in all 10 splits
(results_fft_clustering/selections.csv), so the dev optimum may lie above the searched range. That reason comes
from dev results only.

Fixed BEFORE running (committed to git before the first run):
  - grid: num_cubes {12, 24} x perc_overlap {0.35, 0.50} (unchanged) x dbscan_eps {0.4, 0.6, 0.8, 1.0}
  - selection rule: unchanged (best summed rank of dev mean stability and dev mean connectedness)
  - everything else as conductor_fft_clustering.py: same 10 splits, features, resampling, and seeds
The test set of a split is never used to choose anything. Report the result whatever it shows, next to the
original-grid result, and label it follow-up work. If the selected eps is again the grid maximum, report that
rather than expanding the grid again.

K-means has no eps; it runs again with unchanged settings, so its results repeat results_fft_clustering.

Outputs (results_fft_clustering_expanded/):
  seed_<s>/...                       as in results_fft_clustering
  selections.csv                     Mapper setting selected per split (+ whether eps is the grid maximum)
  test_summary_per_split.csv         Mapper test metrics per split for MoCo / FFT original grid / FFT expanded grid
  grid_comparison.csv                mean / std over splits of the same
  grid_comparison.png                same, as bars (majority baseline dashed where it is defined)
  runtime.csv

Run:  python conductor_fft_clustering_expanded.py   (after conductor_repeated_split.py and
      conductor_fft_clustering.py; ~50 min)
"""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from conductor_fft_clustering import CONFIG as FFT_CONFIG, build_fft_cache, run_split, head_table
from conductor_class_balanced import class_metrics
from runtime_log import RuntimeLog


CONFIG = copy.deepcopy(FFT_CONFIG)
CONFIG.update({
    "output_root": "./results_fft_clustering_expanded",
    "original_root": FFT_CONFIG["output_root"],             # ./results_fft_clustering (original-grid FFT run)
})
CONFIG["mapper_grid"] = {
    "num_cubes": [12, 24],                                  # unchanged
    "perc_overlap": [0.35, 0.50],                           # unchanged
    "dbscan_eps": [0.4, 0.6, 0.8, 1.0],                     # EXPANDED (was [0.15, 0.4])
}
CONFIG["grid_panels"] = [("balanced_accuracy", "balanced accuracy ↑"), ("macro_f1", "macro-F1 ↑"),
                         ("test_ari", "ARI ↑"), ("test_stability", "test stability ↑")]
CONFIG["grid_runs"] = {                                     # bar label -> color
    "MoCo": "#bdbdbd",
    "FFT, original grid": "#7fa9cf",
    "FFT, expanded grid": "#00539f",
}


def plot_grid_comparison(per_split, cfg, path):
    runs, panels = list(cfg["grid_runs"]), cfg["grid_panels"]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.8))
    x = np.arange(len(runs))
    for ax, (metric, title) in zip(axes, panels):
        g = per_split.groupby("backbone")[metric]
        m, s = g.mean().reindex(runs), g.std().reindex(runs)
        ax.bar(x, m, 0.7, yerr=s, capsize=3, color=[cfg["grid_runs"][r] for r in runs], edgecolor="black",
               linewidth=0.8, error_kw={"elinewidth": 1.0})
        if metric in ("balanced_accuracy", "macro_f1"):
            base = {"balanced_accuracy": 1 / 3, "macro_f1": cfg["majority_macro_f1"]}[metric]
            ax.axhline(base, color="black", linestyle="--", linewidth=1.2)
            ax.text(x[0] - 0.35, base * 1.03, f"majority {base:.3f}", ha="left", va="bottom", fontsize=8)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([r.replace("FFT, ", "FFT\n").replace(" grid", "") for r in runs], fontsize=9,
                           fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mapper test score (mean ± std, 10 splits)", fontsize=10, fontweight="bold")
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
        print(f"\n################ split {seed} (FFT features, expanded eps grid) ################")
        with timer.stage(f"split {seed}"):
            sel, summ, _ = run_split(seed, cache, cfg, plot_kw)
        sel["eps_at_grid_max"] = bool(np.isclose(sel["dbscan_eps"], max(cfg["mapper_grid"]["dbscan_eps"])))
        selections.append(sel)
        summaries[seed] = summ
    sel_df = pd.DataFrame(selections)
    sel_df.to_csv(root / "selections.csv", index=False)

    tabs = [head_table(cfg["splits_root"], cfg["seeds"], "MoCo", cfg["classes"]),
            head_table(cfg["original_root"], cfg["seeds"], "FFT, original grid", cfg["classes"]),
            head_table(root, cfg["seeds"], "FFT, expanded grid", cfg["classes"], summaries)]
    per_split = pd.concat(tabs, ignore_index=True)
    per_split = per_split[per_split["head"] == "Mapper"].reset_index(drop=True)
    per_split.to_csv(root / "test_summary_per_split.csv", index=False)

    metrics = [c for c in per_split.columns if c not in ("seed", "backbone", "head")]
    comp = per_split.groupby("backbone", sort=False)[metrics].agg(["mean", "std"])
    comp.columns = [f"{m}_{s}" for m, s in comp.columns]
    comp.reset_index().to_csv(root / "grid_comparison.csv", index=False)

    y = pd.read_csv(Path(cfg["splits_root"]) / "seed_0" / "test" / "test_predictions.csv")["true"].to_numpy()
    cfg = {**cfg, "majority_macro_f1": class_metrics(y, np.ones_like(y), cfg["classes"])["macro_f1"]}
    plot_grid_comparison(per_split, cfg, root / "grid_comparison.png")

    show = ["balanced_accuracy", "macro_f1", "recall_0", "recall_2", "test_ari", "test_silhouette", "test_stability"]
    print("\n=== Mapper: MoCo vs FFT original grid vs FFT expanded grid (mean over splits) ===")
    print(per_split.groupby("backbone", sort=False)[show + ["n_unassigned"]]
          .agg({**{m: "mean" for m in show}, "n_unassigned": "sum"}).round(3).to_string())
    print("\n=== Mapper selections (FFT features, expanded grid) ===")
    print(sel_df.to_string(index=False))
    n_edge = int(sel_df["eps_at_grid_max"].sum())
    if n_edge:
        print(f"\n[NOTE] eps = {max(cfg['mapper_grid']['dbscan_eps'])} (grid maximum) selected in {n_edge} of "
              f"{len(sel_df)} splits; report this rather than expanding again.")
    timer.save(root / "runtime.csv")


if __name__ == "__main__":
    main()
