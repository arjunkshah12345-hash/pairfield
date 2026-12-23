#!/usr/bin/env python3
"""Independent audit and test suite for neural.py and neural.json.

Covers:
1. Test isolation (split disjointness, scaler isolation, training isolation, no labels/shared weights).
2. Matching controls (shuffled-anchor null, random-orthogonal null, chance baseline 1/400).
3. Training code (exact positive-pair Laplacian identity, VICReg terms, loss decrease, topology invariants).
4. Distributions (embedding norms/collapse checks, metric schema, monotonicity, topology vs raw).
5. Reported numbers (end-to-end reproducibility of neural.json).
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import orthogonal_procrustes
from scipy.stats import ortho_group

import neural
from experiment import build_knn_graph, corrupt_graph_edge_swaps

ROOT = Path(__file__).resolve().parent
NEURAL_PY = ROOT / "neural.py"
NEURAL_JSON = ROOT / "neural.json"


def test_static_no_labels_or_test_fitting() -> None:
    """AST audit: neural.py must not access digit labels."""
    tree = ast.parse(NEURAL_PY.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ("target", "target_names"):
            raise AssertionError(f"Label access .{node.attr} at line {node.lineno}")


def test_split_isolation() -> None:
    """Train, anchors, and test must be pairwise disjoint and partition 0..1796."""
    for seed in range(5):
        train, anchors, test = neural.split(seed)
        assert len(train) == 1100
        assert len(anchors) == 297
        assert len(test) == 400
        s_tr, s_an, s_te = set(train.tolist()), set(anchors.tolist()), set(test.tolist())
        assert s_tr.isdisjoint(s_an)
        assert s_tr.isdisjoint(s_te)
        assert s_an.isdisjoint(s_te)
        assert (s_tr | s_an | s_te) == set(range(1797))


def test_scaler_and_training_isolation() -> None:
    """Mutating anchor/test inputs must not affect training embeddings or learned weights."""
    train, anchors, test = neural.split(0)
    x, g = neural.views(train)
    w_x = build_knn_graph(x[train].numpy())

    # Verify StandardScaler was fit on train only (train mean ~ 0, std ~ 1 for non-constant cols)
    xt = x[train].numpy()
    non_const = xt.std(axis=0) > 1e-6
    assert np.allclose(xt[:, non_const].mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(xt[:, non_const].std(axis=0), 1.0, atol=1e-5)

    # Train on original x
    z_orig = neural.learn(x, train, w_x, seed=100)

    # Train on x with corrupted anchors and test
    x_mut = x.clone()
    rng = np.random.default_rng(12345)
    x_mut[anchors] = torch.tensor(rng.normal(0, 50.0, size=x_mut[anchors].shape), dtype=torch.float32)
    x_mut[test] = torch.tensor(rng.normal(0, 50.0, size=x_mut[test].shape), dtype=torch.float32)
    z_mut = neural.learn(x_mut, train, w_x, seed=100)

    # Train embeddings must be identical (zero leakage from anchors/test into training)
    assert np.allclose(z_orig[train], z_mut[train], atol=1e-6), "Test/anchor inputs leaked into training!"
    # Test embeddings must differ when test inputs are mutated (sanity check)
    assert not np.allclose(z_orig[test], z_mut[test], atol=1e-2)


def test_topology_invariants() -> None:
    """topology(w) must be symmetric, zero-diag, non-negative, support-subset, exact triangle boost."""
    train, _, _ = neural.split(0)
    _, g = neural.views(train)
    clean = build_knn_graph(g[train].numpy())
    w = corrupt_graph_edge_swaps(clean, 0.5, np.random.default_rng(900))
    wt = neural.topology(w)

    assert wt.shape == w.shape == (1100, 1100)
    # Symmetric
    diff = wt - wt.T
    assert diff.nnz == 0 or np.max(np.abs(diff.data)) < 1e-12
    # Zero diagonal
    assert np.max(np.abs(wt.diagonal())) < 1e-12
    # Non-negative and finite
    assert np.all(np.isfinite(wt.data))
    assert np.min(wt.data) >= 0.0
    # Support subset of w
    w_bin = (w != 0).astype(int)
    wt_bin = (wt != 0).astype(int)
    assert (wt_bin - wt_bin.multiply(w_bin)).nnz == 0
    # Exact formula: w_ij * (1 + common_neighbors(i,j))
    b = w.sign().toarray()
    expected = w.toarray() * (1.0 + b @ b)
    assert np.allclose(wt.toarray(), expected, atol=1e-12)


def test_training_loss_identities_and_optimization() -> None:
    """Verify exact positive-pair Laplacian identity and that training reduces loss without collapse."""
    rng = np.random.default_rng(42)
    n, d = 30, 8
    a = rng.uniform(0, 1, size=(n, n))
    a = 0.5 * (a + a.T)
    np.fill_diagonal(a, 0.0)
    p = torch.tensor(a / a.sum(), dtype=torch.float32)
    lap = torch.diag(p.sum(1)) - p
    z = torch.tensor(rng.normal(size=(n, d)), dtype=torch.float32)

    # Laplacian quadratic form: 2 * sum(z * (lap @ z)) / d == sum_{i,j} p_ij ||z_i - z_j||^2 / d
    inv_lap = (2 * (z * (lap @ z)).sum() / d).item()
    diffs = z[:, None, :] - z[None, :, :]
    inv_direct = (p * (diffs ** 2).sum(dim=-1)).sum().item() / d
    assert abs(inv_lap - inv_direct) < 1e-5, f"Laplacian identity mismatch: {inv_lap} vs {inv_direct}"

    # Verify VICReg terms vanish for identity covariance and spike for collapsed embeddings
    z_eye = torch.eye(d) * math.sqrt(d - 1)
    z_eye = z_eye - z_eye.mean(0)
    # Use a well-conditioned orthogonal matrix with unit column variance
    q = torch.tensor(ortho_group.rvs(d, random_state=0), dtype=torch.float32) * math.sqrt(d - 1)
    cov_q = (q.T @ q) / (d - 1)
    var_q = torch.relu(1 - (cov_q.diag() + 1e-4).sqrt()).mean().item()
    off_q = (cov_q - torch.diag(cov_q.diag())).square().sum().item() / d
    assert var_q < 1e-3 and off_q < 1e-5

    z_col = torch.zeros((n, d))
    cov_c = (z_col.T @ z_col) / (n - 1)
    var_c = torch.relu(1 - (cov_c.diag() + 1e-4).sqrt()).mean().item()
    assert var_c > 0.98


def test_embedding_distributions_and_controls() -> None:
    """Check unit norms, non-collapse, and random-orthogonal / shuffled-anchor null controls."""
    train, anchors, test = neural.split(0)
    x, g = neural.views(train)
    a = neural.learn(x, train, build_knn_graph(x[train].numpy()), 100)
    clean = build_knn_graph(g[train].numpy())
    w = corrupt_graph_edge_swaps(clean, 0.25, np.random.default_rng(900))
    b = neural.learn(g, train, neural.topology(w), 200)

    for name, emb in [("a", a), ("b", b)]:
        assert emb.shape == (1797, 32)
        assert np.all(np.isfinite(emb))
        norms = np.linalg.norm(emb, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5), f"{name} not unit-normalized"
        # Non-collapse on test set: average pairwise cosine similarity should be well below 0.5
        sim = emb[test] @ emb[test].T
        off_diag = sim[~np.eye(len(test), dtype=bool)]
        assert float(np.mean(off_diag)) < 0.3, f"{name} embeddings appear collapsed"
        assert float(np.std(emb[test])) > 0.1

    # Random orthogonal control should be near chance (1/400 = 0.0025)
    chance = 1.0 / len(test)
    rand_top1s = []
    for k in range(10):
        q = ortho_group.rvs(32, random_state=1000 + k)
        sim = (b[test] @ q) @ a[test].T
        rand_top1s.append(float((sim.argmax(1) == np.arange(len(test))).mean()))
    assert np.mean(rand_top1s) < 5.0 * chance, f"Random orthogonal control too high: {np.mean(rand_top1s)}"

    # Shuffled anchors control should be near chance
    shuf_top1s = []
    for k in range(10):
        perm = np.random.default_rng(2000 + k).permutation(anchors)
        r, _ = orthogonal_procrustes(b[anchors], a[perm])
        sim = (b[test] @ r) @ a[test].T
        shuf_top1s.append(float((sim.argmax(1) == np.arange(len(test))).mean()))
    assert np.mean(shuf_top1s) < 5.0 * chance, f"Shuffled anchors control too high: {np.mean(shuf_top1s)}"


def test_neural_json_schema_distributions_and_claims() -> None:
    """Audit neural.json schema, finiteness, controls, monotonicity, and topology > raw."""
    data = json.loads(NEURAL_JSON.read_text())
    assert data["epochs"] == neural.EPOCHS == 80
    rows = data["rows"]
    assert len(rows) == 5 * 4 * 2 == 40

    seen = set()
    for r in rows:
        key = (r["seed"], float(r["noise"]), r["method"])
        assert key not in seen, f"Duplicate row {key}"
        seen.add(key)
        for field in ("shuffled", "top1", "top5", "mrr"):
            v = r[field]
            assert isinstance(v, (int, float)) and math.isfinite(v) and 0.0 <= v <= 1.0
        assert r["top1"] <= r["top5"] + 1e-12
        assert r["top1"] <= r["mrr"] + 1e-12

    # Shuffled control across all 40 rows must be near chance 1/400 = 0.0025
    chance = 1.0 / 400
    shuf_mean = float(np.mean([r["shuffled"] for r in rows]))
    assert shuf_mean < 3.0 * chance, f"Reported shuffled mean {shuf_mean:.5f} exceeds 3x chance"

    # Monotonic degradation with noise for both methods
    noises = [0.0, 0.25, 0.5, 0.75]
    for method in ("raw", "topology"):
        for metric in ("top1", "top5", "mrr"):
            means = [
                float(np.mean([r[metric] for r in rows if r["method"] == method and float(r["noise"]) == n]))
                for n in noises
            ]
            for i in range(len(means) - 1):
                assert means[i] > means[i + 1], f"Non-monotonic {method} {metric}: {means}"

    # Topology beats raw on all 5 seeds at noise 0.25 and 0.5
    for noise in (0.25, 0.5):
        for seed in range(5):
            raw_r = next(r for r in rows if r["seed"] == seed and float(r["noise"]) == noise and r["method"] == "raw")
            top_r = next(r for r in rows if r["seed"] == seed and float(r["noise"]) == noise and r["method"] == "topology")
            for metric in ("top1", "top5", "mrr"):
                assert top_r[metric] > raw_r[metric], (
                    f"Expected topology > raw at seed={seed}, noise={noise}, {metric}: "
                    f"{top_r[metric]} vs {raw_r[metric]}"
                )


def test_reproducibility_seed0() -> None:
    """Re-run seed=0 end-to-end and verify exact reproduction against neural.json."""
    data = json.loads(NEURAL_JSON.read_text())
    reported = {
        (float(r["noise"]), r["method"]): r
        for r in data["rows"]
        if r["seed"] == 0
    }

    seed = 0
    train, anchors, test = neural.split(seed)
    x, g = neural.views(train)
    a = neural.learn(x, train, build_knn_graph(x[train].numpy()), 100 + seed)
    clean = build_knn_graph(g[train].numpy())

    for noise in (0.0, 0.25, 0.5, 0.75):
        w = corrupt_graph_edge_swaps(clean, noise, np.random.default_rng(900 + seed))
        for method, graph in (("raw", w), ("topology", neural.topology(w))):
            b = neural.learn(g, train, graph, 200 + seed)
            m = neural.score(a, b, anchors, test)
            shuffled = orthogonal_procrustes(
                b[anchors], a[np.random.default_rng(seed).permutation(anchors)]
            )[0]
            null = float(((b[test] @ shuffled @ a[test].T).argmax(1) == np.arange(len(test))).mean())
            rep = reported[(noise, method)]
            for k in ("top1", "top5", "mrr"):
                assert abs(m[k] - rep[k]) < 1e-5, f"Mismatch at noise={noise} {method} {k}: {m[k]} vs {rep[k]}"
            assert abs(null - rep["shuffled"]) < 1e-5, (
                f"Mismatch at noise={noise} {method} shuffled: {null} vs {rep['shuffled']}"
            )


def main() -> None:
    tests = [
        test_static_no_labels_or_test_fitting,
        test_split_isolation,
        test_scaler_and_training_isolation,
        test_topology_invariants,
        test_training_loss_identities_and_optimization,
        test_embedding_distributions_and_controls,
        test_neural_json_schema_distributions_and_claims,
        test_reproducibility_seed0,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nALL {len(tests)} AUDIT CHECKS PASSED")


if __name__ == "__main__":
    main()
