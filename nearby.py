#!/usr/bin/env python3
"""Inductive neural test under 50% nearby non-edge replacements (ranks 16-60).

Uses the exact same splits, views, training setup, seeds, and scoring as neural.py,
replacing 50% of View 2's training kNN edges via hard.corrupt_graph_nearby_nonedges,
and compares raw vs topology (shared-neighbor) weighting against neural.json.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.linalg import orthogonal_procrustes

from experiment import build_knn_graph
from hard import corrupt_graph_nearby_nonedges
import neural

NOISE = 0.5
RANK_MIN = 16
RANK_MAX = 60
SEEDS = list(range(5))
ROOT = Path(__file__).resolve().parent


def summarize_rows(rows: List[Dict], methods=("raw", "topology")) -> Dict[str, Dict[str, Dict[str, float]]]:
    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for method in methods:
        m_rows = [r for r in rows if r["method"] == method]
        summary[method] = {}
        for metric in ("top1", "top5", "mrr", "shuffled"):
            vals = [float(r[metric]) for r in m_rows]
            summary[method][metric] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            }
    return summary


def run() -> Dict:
    neural_data = json.loads((ROOT / "neural.json").read_text())
    rows: List[Dict] = []
    edge_stats: List[Dict] = []

    for seed in SEEDS:
        train, anchors, test = neural.split(seed)
        x, g = neural.views(train)
        a = neural.learn(x, train, build_knn_graph(x[train].numpy()), 100 + seed)
        g_train = g[train].numpy()
        clean = build_knn_graph(g_train)

        w, stats = corrupt_graph_nearby_nonedges(
            clean,
            g_train,
            noise=NOISE,
            rng=np.random.default_rng(900 + seed),
            rank_min=RANK_MIN,
            rank_max=RANK_MAX,
        )
        edge_stats.append({"seed": seed, **stats})

        for method, graph in (("raw", w), ("topology", neural.topology(w))):
            b = neural.learn(g, train, graph, 200 + seed)
            m = neural.score(a, b, anchors, test)
            shuffled = orthogonal_procrustes(
                b[anchors], a[np.random.default_rng(seed).permutation(anchors)]
            )[0]
            null = float(((b[test] @ shuffled @ a[test].T).argmax(1) == np.arange(len(test))).mean())
            rows.append(
                {
                    "seed": seed,
                    "noise": NOISE,
                    "method": method,
                    "shuffled": null,
                    **m,
                }
            )
        print(
            f"seed={seed} raw_top1={rows[-2]['top1']:.4f} raw_top5={rows[-2]['top5']:.4f} "
            f"topo_top1={rows[-1]['top1']:.4f} topo_top5={rows[-1]['top5']:.4f}",
            flush=True,
        )

    nearby_summary = summarize_rows(rows)
    random_50_rows = [r for r in neural_data["rows"] if abs(float(r["noise"]) - NOISE) < 1e-9]
    clean_0_rows = [r for r in neural_data["rows"] if abs(float(r["noise"]) - 0.0) < 1e-9]

    result = {
        "config": {
            "seeds": SEEDS,
            "epochs": neural.EPOCHS,
            "noise": NOISE,
            "rank_min": RANK_MIN,
            "rank_max": RANK_MAX,
            "n_train": 1100,
            "n_anchors": 297,
            "n_test": 400,
            "corruption": "hard.corrupt_graph_nearby_nonedges",
        },
        "rows": rows,
        "summary": nearby_summary,
        "edge_stats": edge_stats,
        "neural_json_comparison": {
            "source": "neural.json",
            "random_50_summary": summarize_rows(random_50_rows),
            "random_50_rows": random_50_rows,
            "clean_0_summary": summarize_rows(clean_0_rows),
        },
    }

    (ROOT / "nearby.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def verify() -> None:
    data = json.loads((ROOT / "nearby.json").read_text())
    rows = data["rows"]
    assert data["config"]["epochs"] == neural.EPOCHS == 80
    assert len(rows) == len(SEEDS) * 2 == 10
    assert len(data["edge_stats"]) == len(SEEDS) == 5

    seen = set()
    for r in rows:
        key = (r["seed"], r["method"])
        assert key not in seen, f"Duplicate row {key}"
        seen.add(key)
        assert abs(float(r["noise"]) - NOISE) < 1e-9
        for field in ("top1", "top5", "mrr", "shuffled"):
            v = r[field]
            assert isinstance(v, (int, float)) and math.isfinite(v) and 0.0 <= v <= 1.0
        assert r["top1"] <= r["top5"] + 1e-12
        assert r["top1"] <= r["mrr"] + 1e-12

    chance = 1.0 / 400
    shuf_mean = float(np.mean([r["shuffled"] for r in rows]))
    assert shuf_mean < 3.0 * chance, f"Shuffled null mean {shuf_mean:.5f} exceeds 3x chance"

    # Re-run seed 0 end-to-end and verify exact reproduction against nearby.json
    seed = 0
    train, anchors, test = neural.split(seed)
    x, g = neural.views(train)
    a = neural.learn(x, train, build_knn_graph(x[train].numpy()), 100 + seed)
    g_train = g[train].numpy()
    clean = build_knn_graph(g_train)
    w, stats = corrupt_graph_nearby_nonedges(
        clean, g_train, noise=NOISE, rng=np.random.default_rng(900 + seed),
        rank_min=RANK_MIN, rank_max=RANK_MAX,
    )
    assert stats["n_corrupt"] == int(round(NOISE * stats["n_edges"]))
    assert stats["added_nearby_mean_dist"] > stats["kept_mean_dist"]

    for method, graph in (("raw", w), ("topology", neural.topology(w))):
        b = neural.learn(g, train, graph, 200 + seed)
        m = neural.score(a, b, anchors, test)
        rep = next(r for r in rows if r["seed"] == seed and r["method"] == method)
        for k in ("top1", "top5", "mrr"):
            assert abs(m[k] - rep[k]) < 1e-5, f"Seed 0 mismatch {method} {k}: {m[k]} vs {rep[k]}"

    # Verify neural_json_comparison matches neural.json
    neural_data = json.loads((ROOT / "neural.json").read_text())
    expected_50 = [r for r in neural_data["rows"] if abs(float(r["noise"]) - NOISE) < 1e-9]
    assert data["neural_json_comparison"]["random_50_rows"] == expected_50
    print("ALL NEARBY VERIFICATION CHECKS PASSED")


if __name__ == "__main__":
    if "--verify" in sys.argv:
        verify()
    else:
        run()
        verify()
