# Inductive Neural Test: 50% Nearby Non-Edge Replacements

## Setup

`nearby.py` reuses `neural.py` directly (`split`, `views`, `topology`, `learn`, `score`, `EPOCHS = 80`) across seeds `0..4` (`1,100` train, `297` paired anchors, `400` unseen test) and replaces `50%` of View 2's training kNN edges with nearby non-edges (Euclidean neighbor ranks `16–60` in standardized View 2 training space) via `hard.corrupt_graph_nearby_nonedges`, using the same corruption RNG (`default_rng(900 + seed)`). It compares `raw` vs `topology` (`w * (1 + shared_neighbors)`) against `neural.json`.

Reproduce and verify:

```bash
python3 nearby.py
```

## Summary (Mean ± Std Across 5 Seeds)

| Condition | Source | Raw Top-1 | Topology Top-1 | Δ Top-1 | Raw Top-5 | Topology Top-5 | Δ Top-5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean (`0%` noise) | `neural.json` | `0.3790 ± 0.0235` | `0.4085 ± 0.0283` | `+0.0295` | `0.7590 ± 0.0430` | `0.7835 ± 0.0299` | `+0.0245` |
| `50%` random swaps | `neural.json` | `0.0665 ± 0.0318` | `0.2270 ± 0.0386` | `+0.1605` | `0.2455 ± 0.0921` | `0.5825 ± 0.0522` | `+0.3370` |
| `50%` nearby (`16–60`) | `nearby.json` | `0.2645 ± 0.0119` | `0.2925 ± 0.0178` | `+0.0280` | `0.5750 ± 0.0167` | `0.6255 ± 0.0169` | `+0.0505` |

Shuffled-anchor null control on `nearby.json`: `0.0030 ± 0.0021` for both `raw` and `topology` (chance = `1/400 = 0.0025`).

## Per-Seed Breakdown (`50%` Corruption)

### Top-1

| Seed | Nearby Raw | Nearby Topology | Nearby Δ | Random Raw (`neural.json`) | Random Topology (`neural.json`) | Random Δ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `0.2750` | `0.2800` | `+0.0050` | `0.0225` | `0.2650` | `+0.2425` |
| 1 | `0.2675` | `0.3175` | `+0.0500` | `0.1000` | `0.2100` | `+0.1100` |
| 2 | `0.2625` | `0.2825` | `+0.0200` | `0.0575` | `0.1725` | `+0.1150` |
| 3 | `0.2725` | `0.3050` | `+0.0325` | `0.0950` | `0.2250` | `+0.1300` |
| 4 | `0.2450` | `0.2775` | `+0.0325` | `0.0575` | `0.2625` | `+0.2050` |

### Top-5

| Seed | Nearby Raw | Nearby Topology | Nearby Δ | Random Raw (`neural.json`) | Random Topology (`neural.json`) | Random Δ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `0.5925` | `0.6500` | `+0.0575` | `0.1025` | `0.6300` | `+0.5275` |
| 1 | `0.5800` | `0.6025` | `+0.0225` | `0.3350` | `0.5825` | `+0.2475` |
| 2 | `0.5500` | `0.6225` | `+0.0725` | `0.2150` | `0.4950` | `+0.2800` |
| 3 | `0.5850` | `0.6275` | `+0.0425` | `0.3100` | `0.5925` | `+0.2825` |
| 4 | `0.5675` | `0.6250` | `+0.0575` | `0.2650` | `0.6125` | `+0.3475` |

## Interpretation

- **Topology still beats raw on 5/5 seeds** for both top-1 (`+0.0280` mean) and top-5 (`+0.0505` mean), as well as MRR (`0.4487` vs `0.4159`).
- **Smaller relative gain than under random swaps**: Under nearby replacements, `raw` degrades far less (`0.3790 -> 0.2645` vs `0.0665` for random swaps) because rank `16–60` neighbors remain locally close (mean View 2 train Euclidean distance `12.986` vs `10.852` for kept edges) and share triangles with true neighbors. The `+0.0280` top-1 gain is comparable to the clean-graph (`0%` noise) topology lift (`+0.0295`).
- **Scope**: Single dataset (`load_digits`), one noise rate (`50%`), one rank band (`16–60`). Repeated splits overlap and are not independent population samples.
