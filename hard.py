#!/usr/bin/env python3
"""
Harder positive-graph corruption test extending experiment.py via imports.

Replaces 50% of View 2's (gradient) kNN edges with nearby non-edges drawn from
Euclidean neighbor ranks 16-60 in View 2's feature space, then compares raw vs
the same local feature consistency filter across the 5 matching seeds and
compares against 50% random edge-swap corruption from results.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import sparse
from sklearn.neighbors import NearestNeighbors

from experiment import (
    build_knn_graph,
    build_views,
    evaluate_procrustes_retrieval,
    filter_graph_local_consistency,
    spectral_embedding,
)


def corrupt_graph_nearby_nonedges(
    w: sparse.csr_matrix,
    x_view: np.ndarray,
    noise: float,
    rng: np.random.Generator,
    rank_min: int = 16,
    rank_max: int = 60,
) -> Tuple[sparse.csr_matrix, Dict[str, float]]:
    """
    Replace a fraction `noise` of undirected edges in `w` with nearby non-edges
    whose endpoint is at Euclidean neighbor rank in [rank_min, rank_max] (1-indexed,
    excluding self) in `x_view`, preserving edge weights and total edge count.
    """
    if noise <= 0.0:
        return w.copy(), {"n_edges": int(sparse.triu(w, k=1).nnz), "n_corrupt": 0}

    n = w.shape[0]
    upper = sparse.triu(w, k=1).tocoo()
    m = upper.nnz
    n_corrupt = int(round(noise * m))
    if n_corrupt == 0:
        return w.copy(), {"n_edges": m, "n_corrupt": 0}

    # Precompute neighbor ranks 1..rank_max (index 0 is self)
    nn = NearestNeighbors(n_neighbors=rank_max + 1, metric="euclidean").fit(x_view)
    _, indices = nn.kneighbors(x_view)
    nearby_nbrs = indices[:, rank_min : rank_max + 1]  # shape (n, rank_max - rank_min + 1)

    existing = set(zip(upper.row.tolist(), upper.col.tolist()))
    perm = rng.permutation(m)
    keep_idx = perm[n_corrupt:]
    drop_idx = perm[:n_corrupt]

    rows = upper.row[keep_idx].tolist()
    cols = upper.col[keep_idx].tolist()
    vals = upper.data[keep_idx].tolist()

    # Global fallback pool of all nearby non-edges if an endpoint's local pool is exhausted
    global_pool: List[tuple[int, int]] | None = None
    global_ptr = 0

    dropped_u = upper.row[drop_idx]
    dropped_v = upper.col[drop_idx]
    dropped_w = upper.data[drop_idx]

    added_dists: List[float] = []
    kept_diff = x_view[upper.row[keep_idx]] - x_view[upper.col[keep_idx]]
    kept_mean_dist = float(np.mean(np.linalg.norm(kept_diff, axis=1)))

    for u_orig, v_orig, weight in zip(dropped_u, dropped_v, dropped_w):
        placed = False
        endpoints = (int(u_orig), int(v_orig)) if rng.random() < 0.5 else (int(v_orig), int(u_orig))
        for anchor in endpoints:
            cands = nearby_nbrs[anchor]
            order = rng.permutation(len(cands))
            for idx in order:
                nbr = int(cands[idx])
                if nbr == anchor:
                    continue
                a, b = (anchor, nbr) if anchor < nbr else (nbr, anchor)
                if (a, b) not in existing:
                    existing.add((a, b))
                    rows.append(a)
                    cols.append(b)
                    vals.append(float(weight))
                    added_dists.append(float(np.linalg.norm(x_view[a] - x_view[b])))
                    placed = True
                    break
            if placed:
                break

        if not placed:
            if global_pool is None:
                pool_set = set()
                for i in range(n):
                    for nbr in nearby_nbrs[i]:
                        j = int(nbr)
                        if i == j:
                            continue
                        a, b = (i, j) if i < j else (j, i)
                        if (a, b) not in existing:
                            pool_set.add((a, b))
                global_pool = list(pool_set)
                rng.shuffle(global_pool)
            while global_ptr < len(global_pool):
                a, b = global_pool[global_ptr]
                global_ptr += 1
                if (a, b) not in existing:
                    existing.add((a, b))
                    rows.append(a)
                    cols.append(b)
                    vals.append(float(weight))
                    added_dists.append(float(np.linalg.norm(x_view[a] - x_view[b])))
                    placed = True
                    break
            if not placed:
                raise RuntimeError("Exhausted nearby non-edge candidates.")

    w_upper = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))
    w_corrupt = (w_upper + w_upper.T).tocsr()
    stats = {
        "n_edges": m,
        "n_corrupt": n_corrupt,
        "kept_mean_dist": kept_mean_dist,
        "added_nearby_mean_dist": float(np.mean(added_dists)),
    }
    return w_corrupt, stats


def run_hard_experiment() -> Dict:
    results_path = Path("results.json")
    baseline_results = json.loads(results_path.read_text())
    cfg = baseline_results["config"]

    k_neighbors = int(cfg["k_neighbors"])
    embed_dim = int(cfg["embed_dim"])
    filter_power = float(cfg["filter_power"])
    seeds = list(cfg["seeds"])
    noise = 0.5
    rank_min = 16
    rank_max = 60

    x_pixels, x_grad = build_views()
    n = x_pixels.shape[0]
    n_anchors = int(cfg["n_anchors"])

    w1 = build_knn_graph(x_pixels, k=k_neighbors)
    w2_clean = build_knn_graph(x_grad, k=k_neighbors)
    z1 = spectral_embedding(w1, dim=embed_dim)
    z2_clean = spectral_embedding(w2_clean, dim=embed_dim)

    rows: List[Dict] = []
    edge_stats: List[Dict] = []

    for seed in seeds:
        rng_split = np.random.default_rng(10_000 + seed)
        perm = rng_split.permutation(n)
        anchor_idx = perm[:n_anchors]
        test_idx = perm[n_anchors:]

        clean_top1 = evaluate_procrustes_retrieval(z1, z2_clean, anchor_idx, test_idx)

        rng_noise = np.random.default_rng(40_000 + seed * 100 + int(round(noise * 100)))
        w2_raw, stats = corrupt_graph_nearby_nonedges(
            w2_clean, x_grad, noise=noise, rng=rng_noise, rank_min=rank_min, rank_max=rank_max
        )
        w2_filt = filter_graph_local_consistency(w2_raw, x_grad, power=filter_power)

        z2_raw = spectral_embedding(w2_raw, dim=embed_dim)
        z2_filt = spectral_embedding(w2_filt, dim=embed_dim)

        raw_top1 = evaluate_procrustes_retrieval(z1, z2_raw, anchor_idx, test_idx)
        filt_top1 = evaluate_procrustes_retrieval(z1, z2_filt, anchor_idx, test_idx)

        rows.append({"seed": seed, "noise": noise, "method": "clean", "top1": clean_top1})
        rows.append({"seed": seed, "noise": noise, "method": "raw", "top1": raw_top1})
        rows.append({"seed": seed, "noise": noise, "method": "filtered", "top1": filt_top1})
        edge_stats.append({"seed": seed, **stats})

    summary_nearby: Dict[str, Dict[str, float]] = {}
    for method in ("clean", "raw", "filtered"):
        vals = [r["top1"] for r in rows if r["method"] == method]
        summary_nearby[method] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        }

    # Extract 50% random corruption comparison from results.json
    random_50_rows = [r for r in baseline_results["rows"] if abs(r["noise"] - noise) < 1e-9]
    random_50_summary = baseline_results["summary"]["0.50"]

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
            "noise": noise,
            "rank_min": rank_min,
            "rank_max": rank_max,
        },
        "nearby_rows": rows,
        "nearby_summary": summary_nearby,
        "nearby_edge_stats": edge_stats,
        "random_50_comparison": {
            "source": "results.json",
            "summary": random_50_summary,
            "rows": random_50_rows,
        },
        "controls": baseline_results["controls"],
    }


def main() -> None:
    results = run_hard_experiment()
    out_path = Path("hard.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n")

    ns = results["nearby_summary"]
    rs = results["random_50_comparison"]["summary"]
    print("50% corruption comparison (held-out exact top-1 retrieval, mean +/- std across 5 seeds):")
    print(f"{'corruption':>18} | {'clean':>15} | {'raw':>15} | {'filtered':>15} | {'delta (filt-raw)':>16}")
    print("-" * 88)
    for label, s in (("random (results.json)", rs), ("nearby (ranks 16-60)", ns)):
        delta = s["filtered"]["mean"] - s["raw"]["mean"]
        print(
            f"{label:>21} | "
            f"{s['clean']['mean']:.4f} +/- {s['clean']['std']:.4f} | "
            f"{s['raw']['mean']:.4f} +/- {s['raw']['std']:.4f} | "
            f"{s['filtered']['mean']:.4f} +/- {s['filtered']['std']:.4f} | "
            f"{delta:+.4f}"
        )

    kept_d = np.mean([e["kept_mean_dist"] for e in results["nearby_edge_stats"]])
    add_d = np.mean([e["added_nearby_mean_dist"] for e in results["nearby_edge_stats"]])
    print(f"\nEdge distance diagnostics (View 2 Euclidean): kept={kept_d:.3f}, added_nearby={add_d:.3f}")


if __name__ == "__main__":
    main()
