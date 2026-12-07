# ELEG605 class project: morphology clustering of phase-separated ternary polymer blends

Compares a physics-informed supervised baseline (FFT radial profiles + L2 multinomial logistic regression) with
two unsupervised clustering heads (K-means, Mapper) on MoCo-v2 ResNet-50 features, for classifying phase
continuity (0 = zero-phase, 1 = single-phase, 2 = multi-phase). Gemini and Claude were used to generate and
debug the scripts.

## Inputs (not tracked in git)

| File | Source |
|---|---|
| `Images_set/` | 629 labeled snapshots (3 channels each), from the dataset below |
| `labels.csv` | manual phase-continuity labels (tracked) |
| `moco_v2_800ep_pretrain.pth.tar` | MoCo-v2 800-epoch ResNet-50 checkpoint, from the MoCo repository below |

## Code

Analysis modules (imported by the conductors; not run on their own):

| Script | Purpose |
|---|---|
| `master_train_test_split.py` | stratified 80/20 dev/test split + 5 stratified CV folds -> `master_dataset_split.csv` |
| `structure_factor.py` | loads channel-separated images, 2-D FFT, radial profiles |
| `multinomial_logistic_regression.py` | FFT features + ridge (L2) multinomial logistic regression, CV and test |
| `extract_features.py` | MoCo-v2 ResNet-50 feature extraction -> `moco_features_<split>_{X,y,names}.npy` |
| `apply_kmeans.py` | PCA + K-means (K = 3), majority-vote labels, ARI / NMI / silhouette |
| `apply_mapper.py` | Mapper (PCA lens, DBSCAN), subsample topological stability, test evaluation |
| `seed_summary.py` | cross-split aggregation, rank-sum selection, summary plots and Excel sheets |
| `runtime_log.py` | wall-time logging -> `runtime.csv` |

Conductors (each has a `CONFIG` dict at the top and writes to its own `results_*` folder):

| Script | Output | What it does |
|---|---|---|
| `conductor_dev.py` | `results_dev/` | one split (seed 42): hyperparameter grid search on the dev set |
| `conductor_test.py` | `results_test/` | one split: final hyperparameters on the test set |
| `conductor_dev_seeds.py` | `results_dev_seed/` | `conductor_dev` repeated over model seeds 0-9 (fixed split) |
| `conductor_test_seeds.py` | `results_test_seed/` | `conductor_test` repeated over model seeds 0-9 (fixed split) |
| `conductor_size_matched.py` | `results_size_matched/` | Mapper stability on dev subsets the size of the test set (N = 126) |
| `conductor_repeated_split.py` | `results_repeated_split/` | **main result**: 10 dev/test splits, automatic selection on dev, test |
| `conductor_class_balanced.py` | `results_class_balanced/` | balanced accuracy, macro-F1, per-class recall vs majority baseline |
| `conductor_fft_clustering.py` | `results_fft_clustering/` | K-means and Mapper on FFT radial profiles instead of MoCo (same splits, grid, rule) |
| `conductor_fft_clustering_expanded.py` | `results_fft_clustering_expanded/` | **follow-up**: same as above with eps grid {0.4, 0.6, 0.8, 1.0} |
| `conductor_cnn_runtime.py` | `results_cnn_runtime/` | MoCo-v2 feature-extraction wall time on each split's dev and test set (GPU and CPU) |
| `conductor_fft_clustering_fullgrid.py` | `results_fft_clustering_fullgrid/` | **follow-up**: full 4 x 4 x 4 Mapper grid (cubes x overlap x eps), dev landscape heatmaps |

## Run instructions

Requires Python 3.12 with `numpy pandas scikit-learn matplotlib networkx kmapper opencv-python torch torchvision
openpyxl`. Run every script from this folder (paths are relative to it).

```
python conductor_dev.py              # 1. split + grid search on the original split
python conductor_test.py             # 2. test with the hyperparameters set in its CONFIG
python conductor_dev_seeds.py        # 3. model-seed variability (dev)
python conductor_test_seeds.py       # 4. model-seed variability (test)
python conductor_size_matched.py     # 5. needs outputs of 3 and 4
python conductor_repeated_split.py   # 6. needs moco_features_{dev,test}_*.npy from 1-2
python conductor_class_balanced.py   # 7. needs outputs of 6 (no re-fitting; seconds)
python conductor_fft_clustering.py   # 8. needs outputs of 6 (reuses its splits; ~25 min)
python conductor_fft_clustering_expanded.py   # 9. follow-up; needs outputs of 6 and 8 (~50 min)
python conductor_fft_clustering_fullgrid.py   # 10. follow-up; needs outputs of 6, 8 and 9 (several hours)
```

Steps 6 and 7 produce the results reported from Checkpoint 2 onward. Step 6 takes roughly 25 min (about 145 s
per split).

## References

- Dataset: ImperialCollegeLondon/polymer_blend_morphology, https://github.com/ImperialCollegeLondon/polymer_blend_morphology
- MoCo-v2 weights: facebookresearch/moco, https://github.com/facebookresearch/moco
- He, Fan, Wu, Xie, Girshick, "Momentum Contrast for Unsupervised Visual Representation Learning," CVPR 2020;
  Chen, Fan, Girshick, He, "Improved Baselines with Momentum Contrastive Learning," arXiv:2003.04297, 2020.
- Singh, Mémoli, Carlsson, "Topological Methods for the Analysis of High Dimensional Data Sets and 3D Object
  Recognition" (Mapper), Eurographics SPBG 2007.
- van Veen, Saul, Eargle, Mangham, "Kepler Mapper: A flexible Python implementation of the Mapper algorithm,"
  JOSS 4(42), 1315, 2019.
- Pedregosa et al., "Scikit-learn: Machine Learning in Python," JMLR 12, 2825-2830, 2011.
- Hubert, Arabie, "Comparing partitions" (ARI), J. Classification 2, 193-218, 1985.
