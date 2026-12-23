# Retrieval on unseen digits

Open neural.html offline. The interactive gallery includes every test query from seed 0 at 50% random rewiring. Query numbers refer to the order in that split. An exact match requires the same image, even if the wrong answer depicts the same numeral.

## Reproduce

Use Python 3.12 with requirements.txt. Run in order from the extracted directory.

    python3 neural.py
    python3 controls.py
    python3 test_neural.py
    python3 report.py

The chart reads neural.json during the build. The gallery uses gallery.json and checks both prediction totals before rendering. The PCA and untrained figures in the prose summarize controls.json and are static. For the earlier spectral comparison run experiment.py, hard.py, graph_only.py, verify.py and build_report.py in order. See GRAPH.md and HARD.md.

## Study design

Each seed independently splits 1,797 digits into training (1,100), paired alignment (297) and unseen retrieval (400). Pixel and gradient standardization use training statistics. Training uses separate 128-hidden-unit networks with 32 outputs, a weighted positive-pair squared-distance loss and variance and covariance penalties. The graph filter multiplies each edge weight by one plus its count of shared neighbors. Only gradient graph links are corrupted. Methods share initializations and splits. Orthogonal Procrustes uses paired anchors only. No digit labels enter fitting.

## Interpretation

At 50% random replacement, original, scrambled-multiplier and shared-neighbor top-1 means were 6.65%, 4.90% and 22.70%. The last beat the first in five of five splits. At 75% the difference shrank to 0.15 percentage points. The earlier spectral test showed little benefit at 50% and losses for nearby replacements. Its split and gallery size differ, so absolute scores across experiments cannot isolate a training effect.

PCA (98.85%) and random networks (33.15%) bypass the graph. The original input remains available and gradients are deterministic functions of pixels. The results indicate partial recovery from damaging training pairs on this dataset. They do not show superiority over direct alignment, genuine image-text transfer, or replication of the paper's neural JEPA results. Repeated splits overlap and are not independent population samples.
