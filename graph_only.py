#!/usr/bin/env python3
"""
Topology-only positive-graph filtering experiment extending experiment.py and
hard.py via direct imports.

Compares a topology-only filter:
    W_filt(i, j) = W_raw(i, j) * (1 + common_neighbor_count(i, j))
computed purely from the binary support of W_raw (no clean features, no labels,
no cross-view pairs), against:
  - raw (unfiltered corrupted graph)
  - feature_filtered (experiment.py's local feature consistency filter)
  - clean (uncorrupted View 2 kNN graph)

Evaluated on:
  1. All 5 random edge-swap noise levels from experiment.py (0.0, 0.1, 0.25, 0.5, 0.75)
  2. Nearby non-edge 50% corruption (ranks 16-60) from hard.py

Verifies exact matching of clean, raw, and feature_filtered top-1 retrieval
against results.json and hard.json across all 5 seeds.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy import sparse

from experiment import (
    build_knn_graph,
    build_views,
    corrupt_graph_edge_swaps,
    evaluate_procrustes_retrieval,
    filter_graph_local_consistency,
    spectral_embedding,
)
from hard import corrupt_graph_nearby_nonedges


def filter_graph_topology_common_neighbors(w_raw: sparse.csr_matrix) -> sparse.csr_matrix:
    """
    Reweight edges of a corrupted graph using ONLY its own binary topology
    (no clean features, no labels, no cross-view pairs):
        w_filt(i, j) = w_raw(i, j) * (1 + common_neighbor_count(i, j))
    where common_neighbor_count(i, j) = (A @ A)[i, j] and A is the symmetric
    binary support of w_raw with zero diagonal.
    """
    coo = w_raw.tocoo()
    if coo.nnz == 0:
        return w_raw.copy()

    # Binary support matrix A (symmetric, zero diagonal)
    a = w_raw.copy().tocsr()
    a.setdiag(0.0)
    a.eliminate_zeros()
    a.data = np.ones_like(a.data, dtype=np.float64)
    a = ((a + a.T) > 0).astype(np.float64).tocsr()

    # Common neighbor counts on existing edges
    cn_mat = (a @ a).tocsr()
    cn_counts = np.asarray(cn_mat[coo.row, coo.col]).ravel()

    new_data = coo.data * (1.0 + cn_counts)
    w_filt = sparse.csr_matrix((new_data, (coo.row, coo.col)), shape=w_raw.shape)
    w_filt = 0.5 * (w_filt + w_filt.T)
    w_filt.setdiag(0.0)
    w_filt.eliminate_zeros()
    return w_filt.tocsr()


def _summarize_rows(rows: List[Dict], methods: tuple[str, ...]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for method in methods:
        vals = [r["top1"] for r in rows if r["method"] == method]
        out[method] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        }
    return out


def run_graph_only_experiment() -> Dict:
    baseline_results = json.loads(Path("results.json").read_text())
    hard_results = json.loads(Path("hard.json").read_text())

    cfg = baseline_results["config"]
    hard_cfg = hard_results["config"]

    k_neighbors = int(cfg["k_neighbors"])
    embed_dim = int(cfg["embed_dim"])
    filter_power = float(cfg["filter_power"])
    seeds = list(cfg["seeds"])
    noise_levels = [float(x) for x in cfg["noise_levels"]]
    n_anchors = int(cfg["n_anchors"])

    nearby_noise = float(hard_cfg["noise"])
    rank_min = int(hard_cfg["rank_min"])
    rank_max = int(hard_cfg["rank_max"])

    x_pixels, x_grad = build_views()
    n = x_pixels.shape[0]

    w1 = build_knn_graph(x_pixels, k=k_neighbors)
    w2_clean = build_knn_graph(x_grad, k=k_neighbors)
    z1 = spectral_embedding(w1, dim=embed_dim)
    z2_clean = spectral_embedding(w2_clean, dim=embed_dim)

    methods = ("clean", "raw", "feature_filtered", "topology_filtered")

    random_rows: List[Dict] = []
    nearby_rows: List[Dict] = []

    for seed in seeds:
        rng_split = np.random.default_rng(10_000 + seed)
        perm = rng_split.permutation(n)
        anchor_idx = perm[:n_anchors]
        test_idx = perm[n_anchors:]

        clean_top1 = evaluate_procrustes_retrieval(z1, z2_clean, anchor_idx, test_idx)

        # 1. Random edge-swap sweep (matching experiment.py RNG)
        for noise in noise_levels:
            rng_noise = np.random.default_rng(30_000 + seed * 100 + int(round(noise * 100)))
            w2_raw = corrupt_graph_edge_swaps(w2_clean, noise=noise, rng=rng_noise)
            w2_feat = filter_graph_local_consistency(w2_raw, x_grad, power=filter_power)
            w2_topo = filter_graph_topology_common_neighbors(w2_raw)

            z2_raw = z2_clean if noise == 0.0 else spectral_embedding(w2_raw, dim=embed_dim)
            z2_feat = spectral_embedding(w2_feat, dim=embed_dim)
            z2_topo = spectral_embedding(w2_topo, dim=embed_dim)

            raw_top1 = evaluate_procrustes_retrieval(z1, z2_raw, anchor_idx, test_idx)
            feat_top1 = evaluate_procrustes_retrieval(z1, z2_feat, anchor_idx, test_idx)
            topo_top1 = evaluate_procrustes_retrieval(z1, z2_topo, anchor_idx, test_idx)

            random_rows.append({"seed": seed, "noise": noise, "method": "clean", "top1": clean_top1})
            random_rows.append({"seed": seed, "noise": noise, "method": "raw", "top1": raw_top1})
            random_rows.append(
                {"seed": seed, "noise": noise, "method": "feature_filtered", "top1": feat_top1}
            )
            random_rows.append(
                {"seed": seed, "noise": noise, "method": "topology_filtered", "top1": topo_top1}
            )

        # 2. Nearby non-edge 50% corruption (matching hard.py RNG)
        rng_nearby = np.random.default_rng(40_000 + seed * 100 + int(round(nearby_noise * 100)))
        w2_nearby_raw, _ = corrupt_graph_nearby_nonedges(
            w2_clean,
            x_grad,
            noise=nearby_noise,
            rng=rng_nearby,
            rank_min=rank_min,
            rank_max=rank_max,
        )
        w2_nearby_feat = filter_graph_local_consistency(w2_nearby_raw, x_grad, power=filter_power)
        w2_nearby_topo = filter_graph_topology_common_neighbors(w2_nearby_raw)

        z2_nearby_raw = spectral_embedding(w2_nearby_raw, dim=embed_dim)
        z2_nearby_feat = spectral_embedding(w2_nearby_feat, dim=embed_dim)
        z2_nearby_topo = spectral_embedding(w2_nearby_topo, dim=embed_dim)

        nearby_raw_top1 = evaluate_procrustes_retrieval(z1, z2_nearby_raw, anchor_idx, test_idx)
        nearby_feat_top1 = evaluate_procrustes_retrieval(z1, z2_nearby_feat, anchor_idx, test_idx)
        nearby_topo_top1 = evaluate_procrustes_retrieval(z1, z2_nearby_topo, anchor_idx, test_idx)

        nearby_rows.append(
            {"seed": seed, "noise": nearby_noise, "method": "clean", "top1": clean_top1}
        )
        nearby_rows.append(
            {"seed": seed, "noise": nearby_noise, "method": "raw", "top1": nearby_raw_top1}
        )
        nearby_rows.append(
            {
                "seed": seed,
                "noise": nearby_noise,
                "method": "feature_filtered",
                "top1": nearby_feat_top1,
            }
        )
        nearby_rows.append(
            {
                "seed": seed,
                "noise": nearby_noise,
                "method": "topology_filtered",
                "top1": nearby_topo_top1,
            }
        )

    # Summaries
    random_summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for noise in noise_levels:
        key = f"{noise:.2f}"
        subset = [r for r in random_rows if abs(r["noise"] - noise) < 1e-12]
        random_summary[key] = _summarize_rows(subset, methods)

    nearby_summary = _summarize_rows(nearby_rows, methods)

    # Verify exact matching against results.json and hard.json
    method_map = {
        "clean": "clean",
        "raw": "raw",
        "filtered": "feature_filtered",
    }

    random_lookup = {
        (r["seed"], f"{r['noise']:.2f}", r["method"]): r["top1"] for r in random_rows
    }
    random_diffs: List[float] = []
    for ref in baseline_results["rows"]:
        mapped = method_map[ref["method"]]
        got = random_lookup[(ref["seed"], f"{ref['noise']:.2f}", mapped)]
        random_diffs.append(abs(got - ref["top1"]))

    nearby_lookup = {(r["seed"], r["method"]): r["top1"] for r in nearby_rows}
    nearby_diffs: List[float] = []
    for ref in hard_results["nearby_rows"]:
        mapped = method_map[ref["method"]]
        got = nearby_lookup[(ref["seed"], mapped)]
        nearby_diffs.append(abs(got - ref["top1"]))

    max_random_diff = float(max(random_diffs)) if random_diffs else 0.0
    max_nearby_diff = float(max(nearby_diffs)) if nearby_diffs else 0.0
    tol = 1e-12
    exact_match_random = max_random_diff <= tol
    exact_match_nearby = max_nearby_diff <= tol

    if not (exact_match_random and exact_match_nearby):
        raise AssertionError(
            f"Exact match verification failed: "
            f"max_random_diff={max_random_diff:.3e}, max_nearby_diff={max_nearby_diff:.3e}"
        )

    return {
        "config": {
            "dataset": cfg["dataset"],
            "n_samples": n,
            "n_anchors": n_anchors,
            "n_test": n - n_anchors,
            "k_neighbors": k_neighbors,
            "embed_dim": embed_dim,
            "filter_power": filter_power,
            "seeds": seeds,
            "noise_levels": noise_levels,
            "nearby_noise": nearby_noise,
            "rank_min": rank_min,
            "rank_max": rank_max,
            "topology_filter": "W_ij * (1 + common_neighbor_count_ij) using binary support",
        },
        "random_rows": random_rows,
        "random_summary": random_summary,
        "nearby_rows": nearby_rows,
        "nearby_summary": nearby_summary,
        "verification": {
            "results_json_rows_checked": len(random_diffs),
            "results_json_max_abs_diff": max_random_diff,
            "results_json_exact_match": exact_match_random,
            "hard_json_rows_checked": len(nearby_diffs),
            "hard_json_max_abs_diff": max_nearby_diff,
            "hard_json_exact_match": exact_match_nearby,
        },
        "controls": baseline_results["controls"],
    }


def main() -> None:
    results = run_graph_only_experiment()
    out_path = Path("graph_only.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n")

    print("Random edge-swap sweep (held-out exact top-1 retrieval, mean +/- std across 5 seeds):")
    print(
        f"{'noise':>6} | {'clean':>15} | {'raw':>15} | {'feat_filt':>15} | {'topo_filt':>15} | {'topo-raw':>9}"
    )
    print("-" * 88)
    for noise_str, m in results["random_summary"].items():
        delta = m["topology_filtered"]["mean"] - m["raw"]["mean"]
        print(
            f"{noise_str:>6} | "
            f"{m['clean']['mean']:.4f} +/- {m['clean']['std']:.4f} | "
            f"{m['raw']['mean']:.4f} +/- {m['raw']['std']:.4f} | "
            f"{m['feature_filtered']['mean']:.4f} +/- {m['feature_filtered']['std']:.4f} | "
            f"{m['topology_filtered']['mean']:.4f} +/- {m['topology_filtered']['std']:.4f} | "
            f"{delta:+.4f}"
        )

    ns = results["nearby_summary"]
    ns_delta = ns["topology_filtered"]["mean"] - ns["raw"]["mean"]
    print("\nNearby non-edge 50% corruption (ranks 16-60):")
    print(
        f"  clean={ns['clean']['mean']:.4f} +/- {ns['clean']['std']:.4f} | "
        f"raw={ns['raw']['mean']:.4f} +/- {ns['raw']['std']:.4f} | "
        f"feat_filt={ns['feature_filtered']['mean']:.4f} +/- {ns['feature_filtered']['std']:.4f} | "
        f"topo_filt={ns['topology_filtered']['mean']:.4f} +/- {ns['topology_filtered']['std']:.4f} | "
        f"topo-raw={ns_delta:+.4f}"
    )

    v = results["verification"]
    print("\nExact match verification:")
    print(
        f"  results.json: {v['results_json_rows_checked']} rows, "
        f"max_abs_diff={v['results_json_max_abs_diff']:.3e}, exact={v['results_json_exact_match']}"
    )
    print(
        f"  hard.json:    {v['hard_json_rows_checked']} rows, "
        f"max_abs_diff={v['hard_json_max_abs_diff']:.3e}, exact={v['hard_json_exact_match']}"
    )


if __name__ == "__main__":
    main()
