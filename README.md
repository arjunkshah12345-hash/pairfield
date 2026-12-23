# Pairfield

[Try the live experiment](https://arjunkshah12345-hash.github.io/pairfield/) · [Original paper](docs/paper.pdf) · [Neural protocol](NEURAL.md) · [Harder benchmark](NEARBY.md)

Draw a digit or shuffle through 400 held-out images. Two neural encoders turn its gradients into a search query for a gallery of pixel embeddings. Everything runs locally in the browser, including both forward passes and the search. The opening example is a selected correction from seed 0. Shuffle explores the entire test split.

## What helped?

Each training link gets a multiplier of one plus the number of shared neighbors. The filter reads only the damaged graph. The networks still see intact input features. An orthogonal alignment uses 297 separate paired anchors.

| Links replaced in gradient graph | Original top 1 | Reweighted top 1 |
|---|---:|---:|
| None | 37.90% | 40.85% |
| 25% random | 22.70% | 38.05% |
| 50% random | 6.65% | 22.70% |
| 50% nearby | 26.45% | 29.25% |
| 75% random | 1.00% | 1.15% |

Means across five overlapping splits. Nearby replacements use neighbor ranks 16–60. PCA scored **98.85%** and untrained networks scored 33.15%. Both bypass the graph. Gradients are derived from the same pixels, so this is a controlled study of noisy supervision. It does not demonstrate image–text transfer or outperform direct alignment.

Earlier studies cover [spectral embeddings](SPECTRAL.md), [nearby replacements](HARD.md) and [graph-only filtering](GRAPH.md).

## Run locally

Serve the included files with `python3 -m http.server 8000 --directory docs` and open http://localhost:8000. No build or API key is required.

Run `node test_live.cjs` to compare all 800 JavaScript top predictions against the Python gallery. To regenerate the neural experiments with Python 3.12 in an isolated environment, run the following.

```sh
python3 -m pip install -r requirements.txt
python3 neural.py
python3 controls.py
python3 nearby.py
python3 test_neural.py
python3 export_live.py
cp neural.json docs/neural.json
node test_live.cjs
```

The site uses the committed results and weights. Update the narrative numbers manually if changing the experiment. GitHub Pages serves main from /docs.

## Credits

Independent experiment inspired by Randall Balestriero and Yann LeCun, [Proving and Improving the Platonic Representation Hypothesis with JEPAs](https://arxiv.org/abs/2610.39302), arXiv:2610.39302v1 (2026). The [original PDF](docs/paper.pdf) is reproduced unchanged under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The authors have no affiliation with this project.

[Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49) by E. Alpaydin and C. Kaynak, UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), accessed through scikit-learn. This project uses subsets, gradient transformations, and derived embeddings.
