# Harder Corruption Test: Nearby Non-Edge Swaps (Ranks 16–60)

## Setup

`hard.py` extends `experiment.py` via direct imports (`build_views`, `build_knn_graph`, `filter_graph_local_consistency`, `spectral_embedding`, `evaluate_procrustes_retrieval`) with identical hyperparameters and data splits:

- **Dataset**: `sklearn.datasets.load_digits` (`N = 1,797`, `898` anchors, `899` held-out test per seed)
- **Views**: View 1 = standardized pixel intensities; View 2 = standardized spatial gradients (`gx`, `gy`, magnitude)
- **Graph & Embedding**: `k = 15` symmetric Gaussian kNN graph (`18,801` undirected edges in View 2), `embed_dim = 16`, Procrustes alignment on anchors, exact held-out top-1 retrieval
- **Seeds**: `0, 1, 2, 3, 4` (matching `results.json` splits via `default_rng(10_000 + seed)`)
- **Harder corruption (`50%`)**: `9,400` of `18,801` undirected View 2 edges are dropped and replaced (preserving edge weights and total edge count) with non-edges whose endpoint lies at Euclidean neighbor rank `16–60` (1-indexed, excluding self) in View 2's feature space.
- **Filter**: Same label-free, pair-free `filter_graph_local_consistency(..., power=2.0)` from `experiment.py`.

## Measured Results

### Summary (50% Corruption, Mean ± Std Across 5 Seeds)

| Corruption Type | Clean | Raw | Filtered | Filter Gain (`filt - raw`) |
| --- | ---: | ---: | ---: | ---: |
| Random swaps (`results.json`) | `0.3241 ± 0.0143` | `0.0581 ± 0.0101` | `0.1373 ± 0.0177` | `+0.0792` |
| Nearby non-edges, ranks 16–60 (`hard.json`) | `0.3241 ± 0.0143` | `0.1270 ± 0.0109` | `0.1731 ± 0.0173` | `+0.0461` |

Controls from `results.json` (clean embeddings): chance top-1 = `0.00111`, random orthogonal = `0.00111 ± 0.00079`, shuffled anchors = `0.00089 ± 0.00093`.

### Per-Seed Breakdown (50% Corruption)

| Seed | Clean | Random Raw | Random Filtered | Nearby Raw | Nearby Filtered | Nearby Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.3181 | 0.0712 | 0.1524 | 0.1368 | 0.1502 | +0.0133 |
| 1 | 0.3037 | 0.0523 | 0.1146 | 0.1390 | 0.1746 | +0.0356 |
| 2 | 0.3259 | 0.0656 | 0.1313 | 0.1257 | 0.1758 | +0.0501 |
| 3 | 0.3315 | 0.0467 | 0.1580 | 0.1135 | 0.1980 | +0.0845 |
| 4 | 0.3415 | 0.0545 | 0.1301 | 0.1201 | 0.1669 | +0.0467 |

### Distance Diagnostics

In View 2's Euclidean space, kept clean edges have mean distance `10.089` while added rank 16–60 non-edges have mean distance `12.023`.

- **Why raw is higher under nearby corruption (`0.1270` vs `0.0581`)**: Rank 16–60 neighbors still lie in the local manifold neighborhood, so rewiring to them preserves coarse spectral structure much better than uniform random swaps.
- **Why the filter gain shrinks (`+0.0461` vs `+0.0792`)**: The distance gap between true edges (`10.089`) and nearby corrupted edges (`12.023`) is narrow, reducing the local consistency filter's ability to downweight false edges. It still improves retrieval on all 5 seeds, recovering roughly `23%` of the gap from raw to clean (`0.1270 -> 0.1731` vs `0.3241`).

## Caveats

1. **Rebuilding the clean graph is possible here**: `filter_graph_local_consistency` accesses View 2's clean feature matrix `x_grad`. In this benchmark, one could ignore the corrupted graph entirely and rebuild `build_knn_graph(x_grad, k=15)` to recover the full `0.3241` clean score. The filter is therefore only a test-bed proxy for real settings where positive pairs come from an external noisy source (e.g., weak augmentations, temporal/co-occurrence links, or pre-existing graphs) and cannot be trivially regenerated from a clean kNN metric.
2. **Same-feature leakage**: Both the corruption (ranks 16–60 in `x_grad`) and the filter (distances in `x_grad`) operate in the exact same Euclidean space. If false edges were adversarial in another representation or had distances overlapping ranks 1–15, this filter would not separate them.
3. **Scope**: Evaluated on a single small dataset (`load_digits`, `N = 1,797`), one noise rate (`50%`), one rank band (`16–60`), and fixed `filter_power = 2.0` without retuning.
