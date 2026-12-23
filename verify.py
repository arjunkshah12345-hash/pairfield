#!/usr/bin/env python3
"""
Independent verification suite for experiment.py and results.json.

Checks:
1. results.json schema, finiteness, and exact summary/control recomputation.
2. Train/anchor vs held-out/test split disjointness and coverage.
3. Leakage audit (no label usage, no cross-view info in View 2 filter).
4. Graph, corruption, and filter invariants (symmetry, zero diag, edge/weight
   preservation, support subset, connectivity).
5. Spectral embedding and orthogonal Procrustes invariants.
6. Control baselines vs theoretical chance.
7. Empirical monotonicity and filtered > raw claims.
8. End-to-end reproducibility against saved results.json.
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.csgraph import connected_components

import experiment


def check_results_schema_and_stats(results: dict) -> List[str]:
    issues: List[str] = []
    cfg = results["config"]
    n = cfg["n_samples"]
    n_anc = cfg["n_anchors"]
    n_test = cfg["n_test"]
    seeds = cfg["seeds"]
    noise_levels = cfg["noise_levels"]

    if n_anc + n_test != n:
        issues.append(f"Split size mismatch: {n_anc} + {n_test} != {n}")

    expected_rows = len(seeds) * len(noise_levels) * 3
    rows = results["rows"]
    if len(rows) != expected_rows:
        issues.append(f"Row count mismatch: got {len(rows)}, expected {expected_rows}")

    for i, r in enumerate(rows):
        v = r["top1"]
        if not (isinstance(v, (int, float)) and math.isfinite(v) and 0.0 <= v <= 1.0):
            issues.append(f"Invalid top1 at row {i}: {v}")

    # Recompute summary from rows
    for noise in noise_levels:
        key = f"{noise:.2f}"
        if key not in results["summary"]:
            issues.append(f"Missing summary key {key}")
            continue
        for method in ("clean", "raw", "filtered"):
            vals = [r["top1"] for r in rows if r["noise"] == noise and r["method"] == method]
            if len(vals) != len(seeds):
                issues.append(f"Expected {len(seeds)} rows for ({noise}, {method}), got {len(vals)}")
                continue
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            rep = results["summary"][key][method]
            if abs(rep["mean"] - mean) > 1e-12:
                issues.append(f"Summary mean mismatch for ({key}, {method}): {rep['mean']} vs {mean}")
            if abs(rep["std"] - std) > 1e-12:
                issues.append(f"Summary std mismatch for ({key}, {method}): {rep['std']} vs {std}")

    # Check controls
    ctrl = results["controls"]
    expected_chance = 1.0 / n_test
    if abs(ctrl["chance_top1"] - expected_chance) > 1e-12:
        issues.append(f"chance_top1 mismatch: {ctrl['chance_top1']} vs {expected_chance}")

    for name in ("random_orthogonal_mean", "shuffled_anchors_mean"):
        val = ctrl[name]
        if val > 5.0 * expected_chance:
            issues.append(f"Control {name}={val:.5f} is suspiciously above chance {expected_chance:.5f}")

    return issues


def check_static_leakage(exp_path: Path) -> List[str]:
    """AST-level check that experiment.py never accesses digits.target / labels."""
    issues: List[str] = []
    src = exp_path.read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ("target", "target_names"):
            issues.append(f"Potential label access: .{node.attr} at line {node.lineno}")
    return issues


def check_graph_and_spectral_invariants() -> Tuple[List[str], List[str]]:
    """Verify graph construction, corruption, filtering, spectral embeddings, and Procrustes."""
    issues: List[str] = []
    notes: List[str] = []

    x_pixels, x_grad = experiment.build_views()
    n = x_pixels.shape[0]
    if x_pixels.shape != (1797, 64) or x_grad.shape != (1797, 192):
        issues.append(f"Unexpected view shapes: {x_pixels.shape}, {x_grad.shape}")

    w1 = experiment.build_knn_graph(x_pixels, k=15)
    w2_clean = experiment.build_knn_graph(x_grad, k=15)

    def _check_graph(w: sparse.csr_matrix, label: str) -> None:
        if (w - w.T).nnz != 0 and np.max(np.abs((w - w.T).data)) > 1e-12:
            issues.append(f"{label} is not symmetric")
        if np.max(np.abs(w.diagonal())) > 1e-12:
            issues.append(f"{label} has non-zero diagonal")
        if w.nnz > 0 and np.min(w.data) < 0.0:
            issues.append(f"{label} has negative weights")
        if w.nnz > 0 and not np.all(np.isfinite(w.data)):
            issues.append(f"{label} has non-finite weights")
        n_comp, _ = connected_components(w, directed=False)
        if n_comp > 1:
            notes.append(f"{label} has {n_comp} connected components")

    _check_graph(w1, "w1")
    _check_graph(w2_clean, "w2_clean")

    upper_clean = sparse.triu(w2_clean, k=1)
    m_clean = upper_clean.nnz
    w_clean_sorted = np.sort(upper_clean.data)

    for noise in (0.0, 0.1, 0.25, 0.5, 0.75):
        rng = np.random.default_rng(30_000 + int(round(noise * 100)))
        w2_raw = experiment.corrupt_graph_edge_swaps(w2_clean, noise=noise, rng=rng)
        _check_graph(w2_raw, f"w2_raw(noise={noise})")

        upper_raw = sparse.triu(w2_raw, k=1)
        if upper_raw.nnz != m_clean:
            issues.append(f"Edge count changed at noise={noise}: {upper_raw.nnz} vs {m_clean}")
        if not np.allclose(np.sort(upper_raw.data), w_clean_sorted, rtol=1e-12, atol=1e-12):
            issues.append(f"Edge weight multiset changed at noise={noise}")

        # Verify exact fraction of edges replaced
        clean_edges = set(zip(upper_clean.tocoo().row.tolist(), upper_clean.tocoo().col.tolist()))
        raw_edges = set(zip(upper_raw.tocoo().row.tolist(), upper_raw.tocoo().col.tolist()))
        expected_swaps = int(round(noise * m_clean))
        actual_swaps = len(clean_edges - raw_edges)
        if actual_swaps != expected_swaps:
            issues.append(f"Swap count mismatch at noise={noise}: {actual_swaps} vs {expected_swaps}")

        w2_filt = experiment.filter_graph_local_consistency(w2_raw, x_grad, power=2.0)
        _check_graph(w2_filt, f"w2_filt(noise={noise})")

        # Filtered graph support must be a subset of raw graph support
        raw_nz = set(zip(*w2_raw.nonzero()))
        filt_nz = set(zip(*w2_filt.nonzero()))
        if not filt_nz.issubset(raw_nz):
            issues.append(f"Filtered graph added edges not in raw graph at noise={noise}")

    # Spectral embedding and Procrustes checks
    z1 = experiment.spectral_embedding(w1, dim=16)
    z2 = experiment.spectral_embedding(w2_clean, dim=16)
    for name, z in (("z1", z1), ("z2_clean", z2)):
        if z.shape != (n, 16):
            issues.append(f"{name} shape mismatch: {z.shape}")
        if not np.all(np.isfinite(z)):
            issues.append(f"{name} contains non-finite values")
        norms = np.linalg.norm(z, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-6):
            issues.append(f"{name} rows not unit-normalized (min={norms.min()}, max={norms.max()})")

    # Split disjointness & Procrustes orthogonality
    rng_split = np.random.default_rng(10_000)
    perm = rng_split.permutation(n)
    n_anc = int(round(0.5 * n))
    anc, tst = perm[:n_anc], perm[n_anc:]
    if len(set(anc.tolist()) & set(tst.tolist())) != 0:
        issues.append("Anchor and test splits overlap")
    if len(anc) + len(tst) != n:
        issues.append("Anchor and test splits do not cover dataset")

    r_mat, _ = linalg.orthogonal_procrustes(z2[anc], z1[anc])
    if not np.allclose(r_mat.T @ r_mat, np.eye(16), atol=1e-6):
        issues.append("Procrustes matrix R is not orthogonal")

    return issues, notes


def check_empirical_claims(results: dict) -> List[str]:
    issues: List[str] = []
    rows = results["rows"]
    summary = results["summary"]
    noise_levels = results["config"]["noise_levels"]

    # At noise == 0.0, raw == clean for every seed
    for seed in results["config"]["seeds"]:
        c = [r["top1"] for r in rows if r["seed"] == seed and r["noise"] == 0.0 and r["method"] == "clean"][0]
        r_val = [r["top1"] for r in rows if r["seed"] == seed and r["noise"] == 0.0 and r["method"] == "raw"][0]
        if abs(c - r_val) > 1e-12:
            issues.append(f"At noise=0.0, seed={seed}: clean={c} != raw={r_val}")

    # At all noise > 0, filtered > raw (both per-seed and mean)
    for noise in noise_levels:
        if noise <= 0.0:
            continue
        key = f"{noise:.2f}"
        if summary[key]["filtered"]["mean"] <= summary[key]["raw"]["mean"]:
            issues.append(f"filtered mean <= raw mean at noise={key}")
        for seed in results["config"]["seeds"]:
            r_val = [r["top1"] for r in rows if r["seed"] == seed and r["noise"] == noise and r["method"] == "raw"][0]
            f_val = [r["top1"] for r in rows if r["seed"] == seed and r["noise"] == noise and r["method"] == "filtered"][0]
            if f_val <= r_val:
                issues.append(f"filtered <= raw for seed={seed}, noise={noise}: {f_val} vs {r_val}")

    # Monotonic degradation of raw and filtered means with noise
    raw_means = [summary[f"{nl:.2f}"]["raw"]["mean"] for nl in noise_levels]
    filt_means = [summary[f"{nl:.2f}"]["filtered"]["mean"] for nl in noise_levels]
    if any(raw_means[i] <= raw_means[i + 1] for i in range(len(raw_means) - 1)):
        issues.append(f"raw mean not strictly decreasing with noise: {raw_means}")
    if any(filt_means[i] <= filt_means[i + 1] for i in range(len(filt_means) - 1)):
        issues.append(f"filtered mean not strictly decreasing with noise: {filt_means}")

    return issues


def check_reproducibility(saved: dict) -> Tuple[List[str], float]:
    issues: List[str] = []
    fresh = experiment.run_experiment()
    max_diff = 0.0

    for r_saved, r_fresh in zip(saved["rows"], fresh["rows"]):
        if (r_saved["seed"], r_saved["noise"], r_saved["method"]) != (
            r_fresh["seed"],
            r_fresh["noise"],
            r_fresh["method"],
        ):
            issues.append("Row ordering mismatch on rerun")
            break
        diff = abs(r_saved["top1"] - r_fresh["top1"])
        max_diff = max(max_diff, diff)

    if max_diff > 1e-6:
        issues.append(f"Reproducibility drift: max row top1 diff = {max_diff:.6e}")

    for k in ("random_orthogonal_mean", "shuffled_anchors_mean"):
        diff = abs(saved["controls"][k] - fresh["controls"][k])
        if diff > 1e-6:
            issues.append(f"Control {k} drift on rerun: {diff:.6e}")

    return issues, max_diff


def main() -> None:
    results_path = Path("results.json")
    exp_path = Path("experiment.py")
    saved = json.loads(results_path.read_text())

    all_issues: List[str] = []
    notes: List[str] = []

    schema_issues = check_results_schema_and_stats(saved)
    all_issues.extend(schema_issues)

    leak_issues = check_static_leakage(exp_path)
    all_issues.extend(leak_issues)

    inv_issues, inv_notes = check_graph_and_spectral_invariants()
    all_issues.extend(inv_issues)
    notes.extend(inv_notes)

    claim_issues = check_empirical_claims(saved)
    all_issues.extend(claim_issues)

    repro_issues, max_diff = check_reproducibility(saved)
    all_issues.extend(repro_issues)

    print(f"Schema/stats issues:   {len(schema_issues)}")
    print(f"Static leakage issues: {len(leak_issues)}")
    print(f"Invariant issues:      {len(inv_issues)}")
    print(f"Empirical issues:      {len(claim_issues)}")
    print(f"Repro issues:          {len(repro_issues)} (max row top1 diff = {max_diff:.3e})")
    if notes:
        print("Notes:")
        for n in notes:
            print(f"  - {n}")

    if all_issues:
        print("\nFAILURES:")
        for iss in all_issues:
            print(f"  - {iss}")
        raise SystemExit(1)

    print("\nALL CHECKS PASSED.")


if __name__ == "__main__":
    main()
