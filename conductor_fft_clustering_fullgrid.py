#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Conductor: FOLLOW-UP. Mapper on FFT radial-profile features over a full 4 x 4 x 4 grid, to map the dev landscape.

Why: the original grid (2 x 2 x 2) and the eps-expanded grid (2 x 2 x 4) only varied eps beyond its first range;
num_cubes = 12 and perc_overlap = 0.50 were selected in every split, and both are grid edges. This run describes
how dev stability / connectedness change over all three parameters. Reason from dev results only.

Fixed BEFORE running (committed to git before the first run):
  - grid: num_cubes {6, 12, 24, 48} x perc_overlap {0.35, 0.50, 0.65, 0.80} x dbscan_eps {0.4, 0.6, 0.8, 1.0}
  - selection rule: unchanged (best summed rank of dev mean stability and dev mean connectedness)
  - everything else as conductor_fft_clustering.py: same 10 splits, features, resampling, and seeds
The test set of a split is never used to choose anything; it is scored once, for the setting selected on dev.
The rule rewards stability and connectedness, so it can favor near-trivial graphs (few nodes, one component);
ref_n_nodes is recorded so that shows. Smoke test (split 0, before this run): eta = 6, p = 0.8 gave a one-component
graph (36 heavily overlapping nodes) with dev stability 0.997 that labels every test image as the majority class.
With 64 settings per split the selection is noisier than with 8 or 16; report the result whatever it shows,
next to the earlier grids, label it follow-up work, and do not expand again if a grid edge is selected.

Outputs (results_fft_clustering_fullgrid/):
  seed_<s>/...                       as in results_fft_clustering (no per-setting dev subsample figures)
  dev_grid_all_splits.csv            dev grid search of every split (one row per split x setting)
  dev_grid_mean.csv                  mean over splits per setting + how often the setting was selected
  dev_grid_heatmap.png               dev stability / connectedness (mean over splits): cubes x overlap, one panel per eps
  selections.csv                     setting selected per split (+ which parameters sit at a grid edge)
  test_summary_per_split.csv         Mapper test metrics per split: MoCo / FFT original / eps-expanded / full grid
  grid_comparison.csv / .png         mean / std over splits of the same
  runtime.csv

Run:  python conductor_fft_clustering_fullgrid.py   (after conductor_repeated_split.py, conductor_fft_clustering.py
      and conductor_fft_clustering_expanded.py; ~3-5 h)
"""

import copy
from pathlib import Path

import numpy as np
import pandas as pd

from conductor_fft_clustering import build_fft_cache, run_split, head_table
from conductor_fft_clustering_expanded import CONFIG as EXP_CONFIG, plot_grid_comparison
from conductor_class_balanced import class_metrics
from apply_mapper import plot_mapper_grid_heatmap
from runtime_log import RuntimeLog


CONFIG = copy.deepcopy(EXP_CONFIG)
CONFIG.update({
    "output_root": "./results_fft_clustering_fullgrid",
    "expanded_root": EXP_CONFIG["output_root"],             # ./results_fft_clustering_expanded
    "dev_subsample_plots": False,                           # 640 per-setting figures otherwise
})
CONFIG["mapper_grid"] = {
    "num_cubes": [6, 12, 24, 48],
    "perc_overlap": [0.35, 0.50, 0.65, 0.80],
    "dbscan_eps": [0.4, 0.6, 0.8, 1.0],
}
CONFIG["grid_runs"] = {                                     # bar label -> color
    "MoCo": "#bdbdbd",
    "FFT, original grid": "#a6c4e0",
    "FFT, expanded grid": "#5b8fc4",
    "FFT, full grid": "#00539f",
}
CONFIG["heatmap"] = {"row_param": "num_cubes", "col_param": "perc_overlap", "panel_param": "dbscan_eps",
                     "param_labels": {"num_cubes": "cubes (η)", "perc_overlap": "overlap (p)", "dbscan_eps": "eps (ε)"},
                     "cmap": "Blues"}


def dev_landscape(root, seeds, grid, sel_df):
    """Concatenate every split's dev grid search, average over splits, count selections per setting."""
    keys = list(grid)
    allg = pd.concat([pd.read_csv(Path(root) / f"seed_{s}" / "dev" / "mapper_grid_search.csv").assign(seed=s)
                      for s in seeds], ignore_index=True)
    allg.to_csv(Path(root) / "dev_grid_all_splits.csv", index=False)
    stats = [c for c in allg.columns if c.startswith(("mean_", "ref_"))]
    mean = allg.groupby(keys)[stats].mean()
    mean["std_over_splits_stability"] = allg.groupby(keys)["mean_stability"].std()
    mean["n_selected"] = sel_df.groupby(keys).size().reindex(mean.index).fillna(0).astype(int)
    mean = mean.reset_index().sort_values("mean_stability", ascending=False)
    mean.to_csv(Path(root) / "dev_grid_mean.csv", index=False)
    return mean


def main(cfg=CONFIG):
    root = Path(cfg["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    plot_kw = {"show_plot": cfg["plots"]["show"], "dpi": cfg["plots"]["dpi"]}
    timer = RuntimeLog()
    grid = cfg["mapper_grid"]

    with timer.stage("FFT feature extraction (all images)"):
        cache = build_fft_cache(cfg)

    selections, summaries = [], {}
    for seed in cfg["seeds"]:
        print(f"\n################ split {seed} (FFT features, full grid) ################")
        with timer.stage(f"split {seed}"):
            sel, summ, _ = run_split(seed, cache, cfg, plot_kw)
        for k, vals in grid.items():
            sel[f"{k}_at_edge"] = bool(np.isclose(sel[k], min(vals)) or np.isclose(sel[k], max(vals)))
        selections.append(sel)
        summaries[seed] = summ
        pd.DataFrame(selections).to_csv(root / "selections.csv", index=False)   # written as it goes
    sel_df = pd.DataFrame(selections)

    # dev landscape (mean over splits)
    mean = dev_landscape(root, cfg["seeds"], grid, sel_df)
    hm = cfg["heatmap"]
    plot_mapper_grid_heatmap(mean, row_param=hm["row_param"], col_param=hm["col_param"],
                             panel_param=hm["panel_param"], param_labels=hm["param_labels"], cmap=hm["cmap"],
                             plot_path=root / "dev_grid_heatmap.png", **plot_kw)

    # test: Mapper at the dev-selected setting, next to the earlier runs
    tabs = [head_table(cfg["splits_root"], cfg["seeds"], "MoCo", cfg["classes"]),
            head_table(cfg["original_root"], cfg["seeds"], "FFT, original grid", cfg["classes"]),
            head_table(cfg["expanded_root"], cfg["seeds"], "FFT, expanded grid", cfg["classes"]),
            head_table(root, cfg["seeds"], "FFT, full grid", cfg["classes"], summaries)]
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
    print("\n=== Mapper test: MoCo vs FFT original / expanded / full grid (mean over splits) ===")
    print(per_split.groupby("backbone", sort=False)[show + ["n_unassigned"]]
          .agg({**{m: "mean" for m in show}, "n_unassigned": "sum"}).round(3).to_string())
    print("\n=== Mapper selections (FFT features, full grid) ===")
    print(sel_df.to_string(index=False))
    print("\n=== Top 10 dev settings (mean over splits) ===")
    print(mean[list(grid) + ["mean_stability", "mean_connectedness", "mean_b0", "ref_n_nodes", "n_selected"]]
          .head(10).round(3).to_string(index=False))
    timer.save(root / "runtime.csv")


if __name__ == "__main__":
    main()
