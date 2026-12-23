# Spectral Positive-Graph Alignment on Digits

Minimal experiment inspired by *Proving and Improving the Platonic Representation Hypothesis with JEPAs* ([PDF](docs/paper.pdf)), testing how positive-pair graph corruption degrades cross-view spectral alignment and whether label-free, pair-free local feature consistency reweighting recovers alignment.

## Setup

- **Dataset**: `sklearn.datasets.load_digits` ($N = 1797$ images, $8 \times 8$).
- **Two separately constructed views (no labels)**:
  - **View 1 (pixels)**: standardized 64-dim pixel intensities.
  - **View 2 (gradients)**: standardized finite-difference spatial gradients $(g_x, g_y)$ and gradient magnitude $\sqrt{g_x^2 + g_y^2}$ (192 dims).
- **Positive-pair graphs**: symmetric self-tuning Gaussian $k$-NN graphs ($k = 15$) per view.
- **Corruption (`raw`)**: random edge swaps on View 2's undirected graph at `noise` $\in \{0.0, 0.1, 0.25, 0.5, 0.75\}$, replacing that fraction of undirected edges with random non-edges while preserving edge count and weight distribution.
- **Local feature consistency reweighting (`filtered`)**: using only View 2's features and the corrupted graph (no labels, no cross-view pairs), each incident node scale $\tau_i$ is estimated as the 25th percentile of View 2 Euclidean distances over node $i$'s incident edges in $W_2^{\text{raw}}$, and edges are reweighted by
  $$w_{ij}^{\text{filtered}} = w_{ij}^{\text{raw}} \cdot \exp\!\left(-\frac{\|x_{2,i} - x_{2,j}\|_2^2}{2 \tau_i \tau_j}\right)^2.$$
- **Embeddings & Evaluation**: top-$16$ non-trivial eigenvectors of $D^{-1/2} W D^{-1/2}$ (row-normalized), aligned via orthogonal Procrustes on 50% random anchors ($n = 898$) and evaluated by exact top-1 held-out instance retrieval ($n = 899$) across 5 seeds (`0..4`).

## Measured Results (`results.json`)

Held-out exact top-1 retrieval (mean $\pm$ std across 5 seeds):

| Noise | `clean` | `raw` | `filtered` | `filtered - raw` |
|------:|--------:|------:|-----------:|-----------------:|
| 0.00 | 0.3241 ± 0.0143 | 0.3241 ± 0.0143 | 0.2999 ± 0.0128 | -0.0242 |
| 0.10 | 0.3241 ± 0.0143 | 0.2187 ± 0.0141 | 0.2890 ± 0.0209 | +0.0704 |
| 0.25 | 0.3241 ± 0.0143 | 0.1204 ± 0.0099 | 0.2394 ± 0.0153 | +0.1190 |
| 0.50 | 0.3241 ± 0.0143 | 0.0581 ± 0.0101 | 0.1373 ± 0.0177 | +0.0792 |
| 0.75 | 0.3241 ± 0.0143 | 0.0067 ± 0.0016 | 0.0385 ± 0.0090 | +0.0318 |

**Controls (clean embeddings, 5 seeds)**:
- Theoretical chance ($1 / 899$): `0.00111`
- Random orthogonal rotation: `0.00111 ± 0.00079`
- Shuffled-anchor Procrustes: `0.00089 ± 0.00093`

## Findings & Limitations

- **Graph corruption sharply degrades Platonic alignment**: swapping 10% of View 2's positive-pair edges drops exact top-1 retrieval from 32.4% to 21.9%, and 50% swaps drop it to 5.8%.
- **Local feature consistency reweighting recovers substantial alignment**: without labels or cross-view pairs, `filtered` outperforms `raw` at every nonzero noise level (e.g., +11.9 pp at 0.25 noise, +7.9 pp at 0.50 noise).
- **Cost on clean graphs**: at `noise = 0.0`, reweighting slightly reduces top-1 retrieval (0.2999 vs 0.3241) because squaring the Gaussian consistency kernel over-sharpens already-clean edge weights.
- **Cannot restore deleted true edges**: at high swap rates (0.75), most true local neighbors have been removed from the graph; edge reweighting suppresses spurious edges but cannot recreate missing positive pairs, so performance remains far below `clean`.
- **Scope**: this is a small-scale, fixed-feature spectral proxy on 8×8 digits rather than end-to-end neural JEPA training, and assumes the corrupted view's raw feature space still preserves local neighborhood geometry.

## Reproducing

```bash
python3 experiment.py
```

Run `python3 hard.py` for nearby replacements (see HARD.md), `python3 verify.py` for main checks and `python3 build_report.py` to embed results.json. The nearby comparison in the introduction is a static summary of hard.json.

See [NEURAL.md](NEURAL.md) for the follow-up study and its controls.
