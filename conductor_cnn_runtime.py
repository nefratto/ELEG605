#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Conductor: wall time of MoCo-v2 ResNet-50 (CNN) feature extraction over the 10 repeated splits.

Why: every earlier run reused cached MoCo features, so no runtime log contains the extraction step.
This run times it with the same function and settings that conductor_dev / conductor_test call
(extract_features.extract_features_for_split, conductor_dev CONFIG["moco"]), on each split's dev and test set
(results_repeated_split/seed_<s>/master_dataset_split.csv). Each timed stage includes what the conductors
would do: load the checkpoint, load + standardize the images of that split, forward pass, save .npy.

One untimed warm-up extraction runs first per device (CUDA context start-up, first disk read of the images).
The extracted features are compared with the cached ones from results_repeated_split as a check that
the pipeline is unchanged. No model is fitted and nothing downstream is re-run.

Outputs (results_cnn_runtime/):
  <device>/seed_<s>/moco_features_{dev,test}_*.npy   re-extracted features
  runtime_per_split.csv      one row per (device, split, set): seconds, n images, max |difference| vs cache
  runtime_summary.csv        mean / std over the 10 splits per (device, set)

Run:  python conductor_cnn_runtime.py   (after conductor_repeated_split.py)
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from conductor_dev import CONFIG as DEV_CONFIG
from conductor_repeated_split import CONFIG as SPLIT_CONFIG
from extract_features import extract_features_for_split


CONFIG = {
    "seeds": SPLIT_CONFIG["seeds"],
    "splits_root": SPLIT_CONFIG["output_root"],              # ./results_repeated_split
    "output_root": "./results_cnn_runtime",
    "paths": DEV_CONFIG["paths"],
    "columns": DEV_CONFIG["columns"],
    "moco": DEV_CONFIG["moco"],                               # in_channels, batch_size, num_workers
    "devices": ["cuda", "cpu"],                               # conductor default is "auto" (= cuda when available)
    "sets": ["dev", "test"],
}


def extract(seed, tag, device, out_dir, cfg):
    split_dir = Path(cfg["splits_root"]) / f"seed_{seed}"
    m = cfg["moco"]
    prefix = str(out_dir / f"moco_features_{tag}")
    extract_features_for_split(split_tag=tag, images_dir=cfg["paths"]["images_dir"],
                               master_csv=str(split_dir / "master_dataset_split.csv"),
                               weights_path=cfg["paths"]["moco_weights"], output_prefix=prefix,
                               name_col=cfg["columns"]["name"], label_col=cfg["columns"]["target"],
                               in_channels=m["in_channels"], batch_size=m["batch_size"],
                               num_workers=m["num_workers"], device=device)
    return prefix, split_dir / f"moco_features_{tag}"


def compare_to_cache(new_prefix, cached_prefix):
    X_new, X_old = np.load(f"{new_prefix}_X.npy"), np.load(f"{cached_prefix}_X.npy")
    n_new, n_old = np.load(f"{new_prefix}_names.npy"), np.load(f"{cached_prefix}_names.npy")
    same_order = X_new.shape == X_old.shape and bool(np.array_equal(n_new.astype(str), n_old.astype(str)))
    return len(X_new), same_order, float(np.abs(X_new - X_old).max()) if same_order else np.nan


def main(cfg=CONFIG):
    root = Path(cfg["output_root"])
    devices = [d for d in cfg["devices"] if d != "cuda" or torch.cuda.is_available()]
    print(f"devices: {devices}" + (f" ({torch.cuda.get_device_name(0)})" if "cuda" in devices else ""))

    rows = []
    for device in devices:
        warm = root / device / "warmup"
        warm.mkdir(parents=True, exist_ok=True)
        print(f"\n######## warm-up on {device} (not timed) ########")
        extract(cfg["seeds"][0], "test", device, warm, cfg)

        for seed in cfg["seeds"]:
            out_dir = root / device / f"seed_{seed}"
            out_dir.mkdir(parents=True, exist_ok=True)
            for tag in cfg["sets"]:
                print(f"\n######## {device} | split {seed} | {tag} ########")
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                new_prefix, cached_prefix = extract(seed, tag, device, out_dir, cfg)
                if device == "cuda":
                    torch.cuda.synchronize()
                seconds = time.perf_counter() - t0
                n, same_order, max_diff = compare_to_cache(new_prefix, cached_prefix)
                print(f"[runtime] {device} split {seed} {tag}: {seconds:.2f} s | n={n} | max |diff| vs cache {max_diff:.2e}")
                rows.append({"device": device, "seed": seed, "set": tag, "seconds": seconds, "n_images": n,
                             "same_images_as_cache": same_order, "max_abs_diff_vs_cache": max_diff})
                pd.DataFrame(rows).to_csv(root / "runtime_per_split.csv", index=False)   # written as it goes

    per = pd.DataFrame(rows)
    both = (per.groupby(["device", "seed"], as_index=False)
               .agg(seconds=("seconds", "sum"), n_images=("n_images", "sum"))
               .assign(set="dev + test"))
    summary = (pd.concat([per, both], ignore_index=True)
                 .groupby(["device", "set"], sort=False)
                 .agg(n_splits=("seed", "nunique"), n_images=("n_images", "mean"),
                      mean_s=("seconds", "mean"), std_s=("seconds", "std"))
                 .reset_index())
    summary.to_csv(root / "runtime_summary.csv", index=False)
    print("\n=== CNN feature extraction runtime over splits (s) ===")
    print(summary.round(3).to_string(index=False))
    print(f"\nall images match cache order: {bool(per['same_images_as_cache'].all())} | "
          f"max |diff| vs cached features: {per['max_abs_diff_vs_cache'].max():.2e}")


if __name__ == "__main__":
    main()
