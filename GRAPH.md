# Topology-Only Graph Filtering (`W_ij * (1 + common_neighbor_count)`)

## Setup

`graph_only.py` imports directly from `experiment.py` and `hard.py` and uses the exact same 5 seeds (`0, 1, 2, 3, 4`), anchor/test splits (`default_rng(10_000 + seed)`), random edge-swap noise RNG (`default_rng(30_000 + seed * 100 + round(noise * 100))`), and nearby non-edge 50% noise RNG (`default_rng(40_000 + seed * 100 + 50)`).

- **Topology-only filter**:
  `W_filt(i, j) = W_raw(i, j) * (1 + common_neighbor_count(i, j))`
  where `common_neighbor_count(i, j) = (A @ A)[i, j]` and `A` is the symmetric binary support of `W_raw` with zero diagonal. Uses no clean features, no labels, and no cross-view pairs.
- **Baselines**: `clean` (uncorrupted View 2 kNN graph), `raw` (corrupted graph), and `feature_filtered` (`filter_graph_local_consistency` from `experiment.py`, `power=2.0`).

## Exact Match Verification

All recomputed baseline rows match the stored reference artifacts with zero discrepancy:

- `results.json`: `75` rows checked (`5` seeds × `5` noise levels × `3` methods), `max_abs_diff = 0.000e+00`, `exact = True`.
- `hard.json`: `15` rows checked (`5` seeds × `3` methods at 50% nearby corruption), `max_abs_diff = 0.000e+00`, `exact = True`.

## Measured Results

### Random Edge-Swap Sweep (Mean ± Std Across 5 Seeds)

| Noise | Clean | Raw | Feature Filtered | Topology Filtered | `topo - raw` | `topo - feat` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | `0.3241 ± 0.0143` | `0.3241 ± 0.0143` | `0.2999 ± 0.0128` | `0.1720 ± 0.0049` | `-0.1522` | `-0.1279` |
| 0.10 | `0.3241 ± 0.0143` | `0.2187 ± 0.0141` | `0.2890 ± 0.0209` | `0.1620 ± 0.0078` | `-0.0567` | `-0.1270` |
| 0.25 | `0.3241 ± 0.0143` | `0.1204 ± 0.0099` | `0.2394 ± 0.0153` | `0.1159 ± 0.0094` | `-0.0044` | `-0.1235` |
| 0.50 | `0.3241 ± 0.0143` | `0.0581 ± 0.0101` | `0.1373 ± 0.0177` | `0.0598 ± 0.0072` | `+0.0018` | `-0.0774` |
| 0.75 | `0.3241 ± 0.0143` | `0.0067 ± 0.0016` | `0.0385 ± 0.0090` | `0.0116 ± 0.0036` | `+0.0049` | `-0.0269` |

### Nearby Non-Edge 50% Corruption (Ranks 16–60, Mean ± Std Across 5 Seeds)

| Corruption | Clean | Raw | Feature Filtered | Topology Filtered | `topo - raw` | `topo - feat` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nearby 50% (ranks 16–60) | `0.3241 ± 0.0143` | `0.1270 ± 0.0109` | `0.1731 ± 0.0173` | `0.0986 ± 0.0121` | `-0.0285` | `-0.0745` |

### Per-Seed Breakdown at 50% Corruption

| Seed | Clean | Rand Raw | Rand Feat | Rand Topo | Nearby Raw | Nearby Feat | Nearby Topo |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.3181 | 0.0712 | 0.1524 | 0.0656 | 0.1368 | 0.1502 | 0.1112 |
| 1 | 0.3037 | 0.0523 | 0.1146 | 0.0478 | 0.1390 | 0.1746 | 0.1023 |
| 2 | 0.3259 | 0.0656 | 0.1313 | 0.0645 | 0.1257 | 0.1758 | 0.1034 |
| 3 | 0.3315 | 0.0467 | 0.1580 | 0.0590 | 0.1135 | 0.1980 | 0.0968 |
| 4 | 0.3415 | 0.0545 | 0.1301 | 0.0623 | 0.1201 | 0.1669 | 0.0790 |

## Findings

1. **Severe spectral distortion on clean/low-noise graphs**: Weighting edges by `(1 + common_neighbor_count)` drops clean retrieval from `0.3241` to `0.1720` (`-0.1522`) and degrades `10%` and `25%` random corruption relative to `raw`. Multiplicative triangle weighting over-concentrates affinity inside dense cluster cores and weakens between-cluster/boundary kNN geometry needed for exact instance retrieval.
2. **Marginal gain only at heavy random corruption (`50%`, `75%`)**: At `50%` (`+0.0018`, only 2/5 seeds improve) and `75%` (`+0.0049`), random rewired edges rarely form triangles while surviving true edges retain common neighbors. The gain is still far below the feature-consistency filter (`0.0598` vs `0.1373` at 50%; `0.0116` vs `0.0385` at 75%).
3. **Hurts under nearby 50% corruption**: Rank 16–60 non-edges lie in the same local manifold neighborhood and share common neighbors with true edges, so topology-only weighting degrades all 5 seeds relative to `raw` (`0.1270 -> 0.0986`, `-0.0285`).
