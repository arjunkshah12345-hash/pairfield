#!/usr/bin/env python3
"""
Spectral positive-graph alignment experiment inspired by Balestriero & LeCun
("Proving and Improving the Platonic Representation Hypothesis with JEPAs").

Two separately constructed views of sklearn digits:
  - View 1: pixel intensities
  - View 2: spatial gradient features (gx, gy, gradient magnitude)

View 2's positive-pair kNN graph is corrupted by random edge swaps at several
noise levels. We evaluate a label-free, pair-free local feature consistency
reweighting filter on View 2's corrupted graph, then compare spectral
embeddings (clean, raw, filtered) against View 1's spectral embedding via
orthogonal Procrustes fit on anchors and exact top-1 held-out retrieval.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import eigsh
from sklearn.datasets import load_digits
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def build_views() -> Tuple[np.ndarray, np.ndarray]:
    """Construct two separate feature views of sklearn digits without labels."""
    digits = load_digits()
    images = digits.images.astype(np.float64)  # (N, 8, 8)
    n = images.shape[0]

    # View 1: standardized pixel intensities
    x_pixels = StandardScaler().fit_transform(images.reshape(n, -1))

    # View 2: spatial gradient features (finite differences + magnitude)
    gy, gx = np.gradient(images, axis=(1, 2))
    gmag = np.sqrt(gx**2 + gy**2)
    grad_feats = np.concatenate(
        [gx.reshape(n, -1), gy.reshape(n, -1), gmag.reshape(n, -1)], axis=1
    )
    x_grad = StandardScaler().fit_transform(grad_feats)

    return x_pixels, x_grad


def build_knn_graph(x: np.ndarray, k: int = 15) -> sparse.csr_matrix:
    """Build a symmetric Gaussian-weighted kNN positive-pair graph."""
    n = x.shape[0]
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(x)
    dists, indices = nn.kneighbors(x)

    # Drop self-neighbor (index 0)
    dists = dists[:, 1:]
    indices = indices[:, 1:]

    # Local self-tuning bandwidth (median kNN distance per node)
    sigma = np.median(dists, axis=1)
    sigma = np.maximum(sigma, 1e-8)

    rows = np.repeat(np.arange(n), k)
    cols = indices.ravel()
    sigma_i = sigma[rows]
    sigma_j = sigma[cols]
    weights = np.exp(-(dists.ravel() ** 2) / (2.0 * sigma_i * sigma_j))

    w = sparse.csr_matrix((weights, (rows, cols)), shape=(n, n))
    # Symmetrize
    w = 0.5 * (w + w.T)
    w.setdiag(0.0)
    w.eliminate_zeros()
    return w.tocsr()


def corrupt_graph_edge_swaps(
    w: sparse.csr_matrix, noise: float, rng: np.random.Generator
) -> sparse.csr_matrix:
    """
    Corrupt a symmetric positive-pair graph by randomly rewiring a fraction
    `noise` of its undirected edges to random non-edge node pairs while
    preserving edge weights and total edge count.
    """
    if noise <= 0.0:
        return w.copy()

    n = w.shape[0]
    upper = sparse.triu(w, k=1).tocoo()
    m = upper.nnz
    n_corrupt = int(round(noise * m))
    if n_corrupt == 0:
        return w.copy()

    existing = set(zip(upper.row.tolist(), upper.col.tolist()))
    perm = rng.permutation(m)
    keep_idx = perm[n_corrupt:]
    drop_idx = perm[:n_corrupt]

    rows = upper.row[keep_idx].tolist()
    cols = upper.col[keep_idx].tolist()
    vals = upper.data[keep_idx].tolist()

    # Replace dropped edges with random non-edges carrying the same weights
    dropped_weights = upper.data[drop_idx]
    for weight in dropped_weights:
        while True:
            u = int(rng.integers(0, n))
            v = int(rng.integers(0, n))
            if u == v:
                continue
            if u > v:
                u, v = v, u
            if (u, v) not in existing:
                existing.add((u, v))
                rows.append(u)
                cols.append(v)
                vals.append(float(weight))
                break

    w_upper = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))
    w_corrupt = (w_upper + w_upper.T).tocsr()
    return w_corrupt


def filter_graph_local_consistency(
    w_raw: sparse.csr_matrix, x_view: np.ndarray, power: float = 2.0
) -> sparse.csr_matrix:
    """
    Reweight edges of a corrupted graph using ONLY View 2's own features
    (no labels, no cross-view pairs).

    For each edge (i, j) in w_raw, compute squared Euclidean distance in x_view.
    Estimate each node's local scale tau_i as the 25th percentile of incident
    edge distances (robust to up to >50% corrupted incident edges), then
    reweight:
        w_filtered(i, j) = w_raw(i, j) * exp(-d(i, j)^2 / (2 * tau_i * tau_j))^power
    """
    n = w_raw.shape[0]
    coo = w_raw.tocoo()
    if coo.nnz == 0:
        return w_raw.copy()

    diff = x_view[coo.row] - x_view[coo.col]
    dist_sq = np.einsum("ij,ij->i", diff, diff)
    dists = np.sqrt(np.maximum(dist_sq, 0.0))

    # Estimate per-node local scale from incident edges in w_raw
    # Group incident distances by row index
    order = np.argsort(coo.row)
    sorted_rows = coo.row[order]
    sorted_dists = dists[order]
    split_pts = np.flatnonzero(np.diff(sorted_rows)) + 1
    groups = np.split(sorted_dists, split_pts)
    unique_rows = sorted_rows[np.concatenate(([0], split_pts))]

    tau = np.full(n, float(np.median(dists)), dtype=np.float64)
    for node, grp in zip(unique_rows, groups):
        tau[node] = float(np.percentile(grp, 25))
    tau = np.maximum(tau, 1e-8)

    consistency = np.exp(-dist_sq / (2.0 * tau[coo.row] * tau[coo.col]))
    new_data = coo.data * (consistency**power)

    w_filt = sparse.csr_matrix((new_data, (coo.row, coo.col)), shape=(n, n))
    w_filt = 0.5 * (w_filt + w_filt.T)
    w_filt.setdiag(0.0)
    w_filt.eliminate_zeros()
    return w_filt.tocsr()


def spectral_embedding(w: sparse.csr_matrix, dim: int = 16) -> np.ndarray:
    """
    Compute top-`dim` non-trivial eigenvectors of the normalized positive-pair
    affinity matrix S = D^{-1/2} W D^{-1/2}, then row-normalize.
    """
    deg = np.asarray(w.sum(axis=1)).ravel()
    inv_sqrt_deg = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    d_inv_sqrt = sparse.diags(inv_sqrt_deg)
    s_mat = (d_inv_sqrt @ w @ d_inv_sqrt).tocsr()

    # Request dim + 1 largest algebraic eigenvalues and drop the trivial top-1
    evals, evecs = eigsh(s_mat, k=dim + 1, which="LA", tol=1e-6)
    order = np.argsort(evals)[::-1]
    evecs = evecs[:, order[1 : dim + 1]]

    norms = np.linalg.norm(evecs, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return evecs / norms


def evaluate_procrustes_retrieval(
    z1: np.ndarray,
    z2: np.ndarray,
    anchor_idx: np.ndarray,
    test_idx: np.ndarray,
    rng: np.random.Generator | None = None,
    mode: str = "procrustes",
) -> float:
    """
    Fit orthogonal Procrustes R on anchor pairs (z2[anc] @ R ~= z1[anc]) and
    measure exact top-1 held-out instance retrieval fraction.
    """
    if mode == "procrustes":
        r_mat, _ = linalg.orthogonal_procrustes(z2[anchor_idx], z1[anchor_idx])
    elif mode == "shuffled_anchors":
        assert rng is not None
        perm = rng.permutation(anchor_idx)
        r_mat, _ = linalg.orthogonal_procrustes(z2[anchor_idx], z1[perm])
    elif mode == "random_orthogonal":
        assert rng is not None
        q, _ = np.linalg.qr(rng.standard_normal((z2.shape[1], z1.shape[1])))
        r_mat = q
    else:
        raise ValueError(f"Unknown mode: {mode}")

    z2_aligned = z2[test_idx] @ r_mat
    z1_test = z1[test_idx]

    # Exact top-1 retrieval by cosine similarity (rows are unit-normalized)
    sims = z2_aligned @ z1_test.T
    pred = np.argmax(sims, axis=1)
    top1 = float(np.mean(pred == np.arange(len(test_idx))))
    return top1


def run_experiment() -> Dict:
    k_neighbors = 15
    embed_dim = 16
    anchor_frac = 0.5
    filter_power = 2.0
    seeds = [0, 1, 2, 3, 4]
    noise_levels = [0.0, 0.1, 0.25, 0.5, 0.75]

    x_pixels, x_grad = build_views()
    n = x_pixels.shape[0]
    n_anchors = int(round(anchor_frac * n))

    # Build clean graphs and clean embeddings once (deterministic)
    w1 = build_knn_graph(x_pixels, k=k_neighbors)
    w2_clean = build_knn_graph(x_grad, k=k_neighbors)
    z1 = spectral_embedding(w1, dim=embed_dim)
    z2_clean = spectral_embedding(w2_clean, dim=embed_dim)

    rows: List[Dict] = []
    controls_random_orth: List[float] = []
    controls_shuffled_anc: List[float] = []

    for seed in seeds:
        rng_split = np.random.default_rng(10_000 + seed)
        perm = rng_split.permutation(n)
        anchor_idx = perm[:n_anchors]
        test_idx = perm[n_anchors:]

        clean_top1 = evaluate_procrustes_retrieval(z1, z2_clean, anchor_idx, test_idx)

        # Controls on clean embeddings for this split
        rng_ctrl = np.random.default_rng(20_000 + seed)
        controls_random_orth.append(
            evaluate_procrustes_retrieval(
                z1, z2_clean, anchor_idx, test_idx, rng=rng_ctrl, mode="random_orthogonal"
            )
        )
        controls_shuffled_anc.append(
            evaluate_procrustes_retrieval(
                z1, z2_clean, anchor_idx, test_idx, rng=rng_ctrl, mode="shuffled_anchors"
            )
        )

        for noise in noise_levels:
            rng_noise = np.random.default_rng(30_000 + seed * 100 + int(round(noise * 100)))
            w2_raw = corrupt_graph_edge_swaps(w2_clean, noise=noise, rng=rng_noise)
            w2_filt = filter_graph_local_consistency(w2_raw, x_grad, power=filter_power)

            z2_raw = z2_clean if noise == 0.0 else spectral_embedding(w2_raw, dim=embed_dim)
            z2_filt = spectral_embedding(w2_filt, dim=embed_dim)

            raw_top1 = evaluate_procrustes_retrieval(z1, z2_raw, anchor_idx, test_idx)
            filt_top1 = evaluate_procrustes_retrieval(z1, z2_filt, anchor_idx, test_idx)

            rows.append({"seed": seed, "noise": noise, "method": "clean", "top1": clean_top1})
            rows.append({"seed": seed, "noise": noise, "method": "raw", "top1": raw_top1})
            rows.append({"seed": seed, "noise": noise, "method": "filtered", "top1": filt_top1})

    # Summarize mean and std per (noise, method)
    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for noise in noise_levels:
        key = f"{noise:.2f}"
        summary[key] = {}
        for method in ("clean", "raw", "filtered"):
            vals = [r["top1"] for r in rows if r["noise"] == noise and r["method"] == method]
            summary[key][method] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            }

    results = {
        "config": {
            "dataset": "sklearn.datasets.load_digits",
            "n_samples": n,
            "n_anchors": n_anchors,
            "n_test": n - n_anchors,
            "k_neighbors": k_neighbors,
            "embed_dim": embed_dim,
            "filter_power": filter_power,
            "seeds": seeds,
            "noise_levels": noise_levels,
        },
        "rows": rows,
        "summary": summary,
        "controls": {
            "chance_top1": 1.0 / (n - n_anchors),
            "random_orthogonal_mean": float(np.mean(controls_random_orth)),
            "random_orthogonal_std": float(np.std(controls_random_orth, ddof=1)),
            "shuffled_anchors_mean": float(np.mean(controls_shuffled_anc)),
            "shuffled_anchors_std": float(np.std(controls_shuffled_anc, ddof=1)),
        },
    }
    return results


def main() -> None:
    results = run_experiment()
    out_path = Path("results.json")
    out_path.write_text(json.dumps(results, indent=2) + "\n")

    print("Summary (held-out exact top-1 retrieval, mean +/- std across 5 seeds):")
    print(f"{'noise':>6} | {'clean':>15} | {'raw':>15} | {'filtered':>15}")
    print("-" * 60)
    for noise_str, methods in results["summary"].items():
        c = methods["clean"]
        r = methods["raw"]
        f = methods["filtered"]
        print(
            f"{noise_str:>6} | "
            f"{c['mean']:.4f} +/- {c['std']:.4f} | "
            f"{r['mean']:.4f} +/- {r['std']:.4f} | "
            f"{f['mean']:.4f} +/- {f['std']:.4f}"
        )

    ctrl = results["controls"]
    print("\nControls (clean embeddings):")
    print(f"  chance top-1:        {ctrl['chance_top1']:.5f}")
    print(
        f"  random orthogonal:   {ctrl['random_orthogonal_mean']:.5f} +/- {ctrl['random_orthogonal_std']:.5f}"
    )
    print(
        f"  shuffled anchors:    {ctrl['shuffled_anchors_mean']:.5f} +/- {ctrl['shuffled_anchors_std']:.5f}"
    )


if __name__ == "__main__":
    main()
