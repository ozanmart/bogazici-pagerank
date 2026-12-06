"""From-scratch numerical linear algebra implementations of PageRank.

Follows Cleve Moler's Chapter 7 notation:
    G[i, j] = 1 if page j links to page i, else 0
    c_j = sum_i G[i, j]  (out-degree of page j)
    r_i = sum_j G[i, j]  (in-degree of page i)
    D[j, j] = 1 / c_j if c_j > 0 else 0
    A[i, j] = p * G[i, j] / c_j + (1 - p) / n   if c_j > 0
              1 / n                              if c_j == 0
    A x = x,  x >= 0,  sum(x) = 1.
"""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import LinearOperator, eigs, spsolve


@dataclass
class PageRankResult:
    """Structured result returned by every PageRank solver."""

    method: str
    scores: np.ndarray
    damping: float
    tolerance: float
    iterations: int
    converged: bool
    runtime_seconds: float
    residual_l1: float
    peak_memory_bytes: int = 0
    step_diff_history: list[float] = field(default_factory=list)
    residual_history: list[float] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


def compute_degrees_and_dangling(G: sparse.spmatrix) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (out_degrees c, in_degrees r, dangling_mask d as float64)."""
    G_csc = G.tocsc()
    c = np.asarray(G_csc.sum(axis=0)).ravel().astype(np.float64)
    r = np.asarray(G_csc.sum(axis=1)).ravel().astype(np.float64)
    d = (c == 0.0).astype(np.float64)
    return c, r, d


def build_diagonal_inv_outdegree(c: np.ndarray) -> sparse.csc_matrix:
    """Construct diagonal sparse matrix D where D[j, j] = 1/c_j if c_j > 0 else 0."""
    n = c.shape[0]
    inv_c = np.zeros(n, dtype=np.float64)
    nonzero = c > 0.0
    inv_c[nonzero] = 1.0 / c[nonzero]
    return sparse.diags(inv_c, format="csc")


def build_scaled_sparse_matrix(G: sparse.spmatrix, p: float = 0.85) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    """Return (M = p * G * D in CSR, out_degrees c, dangling indicator d)."""
    c, _, d = compute_degrees_and_dangling(G)
    D = build_diagonal_inv_outdegree(c)
    M = (p * (G.tocsc() @ D)).tocsr()
    return M, c, d


def build_dense_transition_matrix(G: sparse.spmatrix, p: float = 0.85) -> np.ndarray:
    """Explicitly construct the dense n x n column-stochastic Markov matrix A.

    Warning: O(n^2) memory — only suitable for small to moderate graphs.
    """
    n = G.shape[0]
    c, _, d = compute_degrees_and_dangling(G)
    D = build_diagonal_inv_outdegree(c)
    # z_j = (1 - p)/n if c_j > 0 else 1/n
    z = np.where(c > 0.0, (1.0 - p) / n, 1.0 / n)
    A = (p * (G.tocsc() @ D)).toarray() + np.broadcast_to(z, (n, n))
    return np.ascontiguousarray(A, dtype=np.float64)


def verify_column_stochastic(G: sparse.spmatrix, p: float = 0.85, dense_check: bool = False) -> dict[str, Any]:
    """Numerically verify that the Markov transition matrix A is column-stochastic."""
    n = G.shape[0]
    c, _, d = compute_degrees_and_dangling(G)
    D = build_diagonal_inv_outdegree(c)
    z = np.where(c > 0.0, (1.0 - p) / n, 1.0 / n)

    # Exact column sums of A = p*G*D + 1*z^T without materializing dense A
    GD_col_sums = np.asarray((G.tocsc() @ D).sum(axis=0)).ravel()
    col_sums = p * GD_col_sums + n * z
    max_dev = float(np.max(np.abs(col_sums - 1.0))) if n > 0 else 0.0
    min_entry = float(min((1.0 - p) / n, 1.0 / n)) if n > 0 else 0.0

    result: dict[str, Any] = {
        "n": n,
        "p": p,
        "max_col_sum_deviation": max_dev,
        "min_col_sum": float(np.min(col_sums)) if n > 0 else 0.0,
        "max_col_sum": float(np.max(col_sums)) if n > 0 else 0.0,
        "is_column_stochastic": bool(max_dev < 1e-12),
        "strictly_positive": bool(min_entry > 0.0) if p < 1.0 else False,
    }
    if dense_check:
        A = build_dense_transition_matrix(G, p=p)
        dense_col_sums = A.sum(axis=0)
        result["dense_max_col_sum_deviation"] = float(np.max(np.abs(dense_col_sums - 1.0)))
        result["dense_min_entry"] = float(np.min(A))
        result["dense_max_entry"] = float(np.max(A))
    return result


def apply_transition_matrix(
    M_csr: sparse.csr_matrix, d: np.ndarray, p: float, x: np.ndarray
) -> np.ndarray:
    """Compute y = A x without constructing the dense teleportation matrix.

    Uses the linear form A x = p G D x + (z^T x) 1 where
    z^T x = ((1 - p) * sum(x) + p * dot(d, x)) / n,
    valid for any vector x (including non-unit-sum vectors).
    """
    n = x.shape[0]
    teleport_scalar = ((1.0 - p) * np.sum(x) + p * np.dot(d, x)) / n
    return M_csr @ x + teleport_scalar


def compute_stationary_residual(G: sparse.spmatrix, x: np.ndarray, p: float = 0.85) -> float:
    """Compute ||A x - x||_1 using sparse arithmetic."""
    M_csr, _, d = build_scaled_sparse_matrix(G, p=p)
    ax = apply_transition_matrix(M_csr, d, p, x)
    return float(np.linalg.norm(ax - x, ord=1))


def pagerank_dense_power(
    G: sparse.spmatrix,
    p: float = 0.85,
    tol: float = 1e-10,
    max_iter: int = 5000,
    x0: np.ndarray | None = None,
    track_history: bool = True,
    measure_memory: bool = False,
) -> PageRankResult:
    """Method 1: Conventional Power Iteration using explicit dense transition matrix A."""
    n = G.shape[0]
    if measure_memory:
        tracemalloc.start()
    t0 = time.perf_counter()

    A = build_dense_transition_matrix(G, p=p)
    x = np.full(n, 1.0 / n, dtype=np.float64) if x0 is None else np.array(x0, dtype=np.float64, copy=True)
    x = x / np.sum(x)

    step_diffs: list[float] = []
    residuals: list[float] = []
    converged = False
    iters = 0

    for k in range(1, max_iter + 1):
        x_next = A @ x
        diff = float(np.linalg.norm(x_next - x, ord=1))
        iters = k
        if track_history:
            step_diffs.append(diff)
            # Stationary residual of current iterate x_next: ||A x_next - x_next||_1
            ax_next = A @ x_next
            residuals.append(float(np.linalg.norm(ax_next - x_next, ord=1)))
        x = x_next
        if diff < tol:
            converged = True
            break

    x = x / np.sum(x)
    final_res = float(np.linalg.norm(A @ x - x, ord=1))
    elapsed = time.perf_counter() - t0
    peak_mem = 0
    if measure_memory:
        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    return PageRankResult(
        method="dense_power_iteration",
        scores=x,
        damping=p,
        tolerance=tol,
        iterations=iters,
        converged=converged,
        runtime_seconds=elapsed,
        residual_l1=final_res,
        peak_memory_bytes=peak_mem,
        step_diff_history=step_diffs,
        residual_history=residuals,
        extra={"dense_matrix_bytes": int(A.nbytes)},
    )


def pagerank_sparse_power(
    G: sparse.spmatrix,
    p: float = 0.85,
    tol: float = 1e-10,
    max_iter: int = 5000,
    x0: np.ndarray | None = None,
    track_history: bool = True,
    measure_memory: bool = False,
) -> PageRankResult:
    """Method 2: Sparse Power Iteration preserving sparsity of G.

    Computes x^{(k+1)} = p G D x^{(k)} + ((1 - p) + p d^T x^{(k)}) / n * 1.
    """
    n = G.shape[0]
    if measure_memory:
        tracemalloc.start()
    t0 = time.perf_counter()

    M_csr, _, d = build_scaled_sparse_matrix(G, p=p)
    x = np.full(n, 1.0 / n, dtype=np.float64) if x0 is None else np.array(x0, dtype=np.float64, copy=True)
    x = x / np.sum(x)

    step_diffs: list[float] = []
    residuals: list[float] = []
    converged = False
    iters = 0

    for k in range(1, max_iter + 1):
        teleport = ((1.0 - p) + p * float(np.dot(d, x))) / n
        x_next = M_csr @ x + teleport
        diff = float(np.linalg.norm(x_next - x, ord=1))
        iters = k
        if track_history:
            step_diffs.append(diff)
            ax_next = apply_transition_matrix(M_csr, d, p, x_next)
            residuals.append(float(np.linalg.norm(ax_next - x_next, ord=1)))
        x = x_next
        if diff < tol:
            converged = True
            break

    x = x / np.sum(x)
    final_res = float(np.linalg.norm(apply_transition_matrix(M_csr, d, p, x) - x, ord=1))
    elapsed = time.perf_counter() - t0
    peak_mem = 0
    if measure_memory:
        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    sparse_bytes = int(M_csr.data.nbytes + M_csr.indices.nbytes + M_csr.indptr.nbytes)
    return PageRankResult(
        method="sparse_power_iteration",
        scores=x,
        damping=p,
        tolerance=tol,
        iterations=iters,
        converged=converged,
        runtime_seconds=elapsed,
        residual_l1=final_res,
        peak_memory_bytes=peak_mem,
        step_diff_history=step_diffs,
        residual_history=residuals,
        extra={"sparse_matrix_bytes": sparse_bytes},
    )


def pagerank_sparse_linear_system(
    G: sparse.spmatrix,
    p: float = 0.85,
    measure_memory: bool = False,
) -> PageRankResult:
    """Method 3: Cleve Moler's sparse linear system formulation (I - p G D) y = 1."""
    n = G.shape[0]
    if measure_memory:
        tracemalloc.start()
    t0 = time.perf_counter()

    c, _, d = compute_degrees_and_dangling(G)
    D = build_diagonal_inv_outdegree(c)
    I_mat = sparse.eye(n, format="csc", dtype=np.float64)
    system_matrix = (I_mat - p * (G.tocsc() @ D)).tocsc()
    rhs = np.ones(n, dtype=np.float64)

    y = spsolve(system_matrix, rhs)
    y = np.asarray(y, dtype=np.float64)
    x = y / np.sum(y)

    M_csr = (p * (G.tocsc() @ D)).tocsr()
    final_res = float(np.linalg.norm(apply_transition_matrix(M_csr, d, p, x) - x, ord=1))
    elapsed = time.perf_counter() - t0
    peak_mem = 0
    if measure_memory:
        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    sys_bytes = int(system_matrix.data.nbytes + system_matrix.indices.nbytes + system_matrix.indptr.nbytes)
    return PageRankResult(
        method="sparse_linear_system",
        scores=x,
        damping=p,
        tolerance=0.0,
        iterations=1,
        converged=True,
        runtime_seconds=elapsed,
        residual_l1=final_res,
        peak_memory_bytes=peak_mem,
        extra={"system_matrix_bytes": sys_bytes, "system_nnz": int(system_matrix.nnz)},
    )


def pagerank_eigenvalue(
    G: sparse.spmatrix,
    p: float = 0.85,
    tol: float = 1e-10,
    dense_threshold: int = 400,
    force_sparse: bool = False,
    measure_memory: bool = False,
) -> PageRankResult:
    """Method 4: Eigenvalue-based PageRank solver.

    - For small graphs (n <= dense_threshold and not force_sparse): dense scipy.linalg.eig(A).
    - For larger graphs: matrix-free LinearOperator with ARPACK sparse eigensolver (eigs).
    Also reports the dominant eigenvalue (lambda_1 = 1) and subdominant eigenvalue magnitude |lambda_2|.
    """
    n = G.shape[0]
    if measure_memory:
        tracemalloc.start()
    t0 = time.perf_counter()

    M_csr, _, d = build_scaled_sparse_matrix(G, p=p)
    use_dense = (n <= dense_threshold) and (not force_sparse)

    if use_dense:
        A = build_dense_transition_matrix(G, p=p)
        eigvals, eigvecs = linalg.eig(A)
        order = np.argsort(-np.abs(eigvals))
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]
        # Select eigenvector closest to eigenvalue 1
        dom_idx = int(np.argmin(np.abs(eigvals - 1.0)))
        v = np.real(eigvecs[:, dom_idx])
        if np.sum(v) < 0:
            v = -v
        v = np.maximum(v, 0.0)
        x = v / np.sum(v)
        lam1 = complex(eigvals[dom_idx])
        other_mags = [abs(eigvals[i]) for i in range(len(eigvals)) if i != dom_idx]
        subdom_mag = float(max(other_mags)) if other_mags else 0.0
        submethod = "dense_eig"
    else:
        def matvec(v: np.ndarray) -> np.ndarray:
            return apply_transition_matrix(M_csr, d, p, v)

        A_op = LinearOperator((n, n), matvec=matvec, dtype=np.float64)
        k_eigs = min(2, n - 2) if n > 3 else 1
        v0 = np.full(n, 1.0 / np.sqrt(n), dtype=np.float64)
        eigvals, eigvecs = eigs(A_op, k=k_eigs, which="LM", tol=tol, v0=v0, maxiter=max(2000, n * 10))
        order = np.argsort(-np.abs(eigvals))
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]
        dom_idx = int(np.argmin(np.abs(eigvals - 1.0)))
        v = np.real(eigvecs[:, dom_idx])
        if np.sum(v) < 0:
            v = -v
        v = np.maximum(v, 0.0)
        x = v / np.sum(v)
        lam1 = complex(eigvals[dom_idx])
        other_mags = [abs(eigvals[i]) for i in range(len(eigvals)) if i != dom_idx]
        subdom_mag = float(max(other_mags)) if other_mags else 0.0
        submethod = "sparse_arpack_eigs"

    final_res = float(np.linalg.norm(apply_transition_matrix(M_csr, d, p, x) - x, ord=1))
    elapsed = time.perf_counter() - t0
    peak_mem = 0
    if measure_memory:
        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    return PageRankResult(
        method="eigenvalue_solver",
        scores=x,
        damping=p,
        tolerance=tol,
        iterations=1,
        converged=True,
        runtime_seconds=elapsed,
        residual_l1=final_res,
        peak_memory_bytes=peak_mem,
        extra={
            "submethod": submethod,
            "lambda_1_real": float(np.real(lam1)),
            "lambda_1_imag": float(np.imag(lam1)),
            "subdominant_eigenvalue_abs": subdom_mag,
        },
    )


def pagerank_networkx(
    G: sparse.spmatrix,
    p: float = 0.85,
    tol: float = 1e-10,
    max_iter: int = 5000,
    measure_memory: bool = False,
) -> PageRankResult:
    """Method 5: Independent NetworkX PageRank reference implementation.

    Note: G[i, j] = 1 represents a directed link j -> i.
    NetworkX checks L1_diff < n * tol, so we pass tol / n to match ||dx||_1 < tol.
    """
    n = G.shape[0]
    if measure_memory:
        tracemalloc.start()
    t0 = time.perf_counter()

    G_coo = G.tocoo()
    nx_g = nx.DiGraph()
    nx_g.add_nodes_from(range(n))
    # Edge direction is source j (col) -> target i (row)
    nx_g.add_edges_from(zip(G_coo.col.tolist(), G_coo.row.tolist()))

    nx_tol = max(tol / max(n, 1), 1e-15)
    pr_dict = nx.pagerank(nx_g, alpha=p, tol=nx_tol, max_iter=max_iter)
    x = np.array([pr_dict[i] for i in range(n)], dtype=np.float64)
    x = x / np.sum(x)

    final_res = compute_stationary_residual(G, x, p=p)
    elapsed = time.perf_counter() - t0
    peak_mem = 0
    if measure_memory:
        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    return PageRankResult(
        method="networkx_reference",
        scores=x,
        damping=p,
        tolerance=tol,
        iterations=-1,
        converged=True,
        runtime_seconds=elapsed,
        residual_l1=final_res,
        peak_memory_bytes=peak_mem,
    )


def compare_methods(
    results: dict[str, PageRankResult],
    reference_key: str = "sparse_linear_system",
) -> list[dict[str, Any]]:
    """Compare all PageRank methods against a reference vector using L1, L-inf, and residual."""
    if reference_key not in results:
        reference_key = next(iter(results.keys()))
    ref_x = results[reference_key].scores

    rows: list[dict[str, Any]] = []
    for name, res in results.items():
        diff = res.scores - ref_x
        rows.append(
            {
                "method": name,
                "reference_method": reference_key,
                "iterations": res.iterations,
                "converged": res.converged,
                "runtime_seconds": res.runtime_seconds,
                "peak_memory_bytes": res.peak_memory_bytes,
                "min_score": float(np.min(res.scores)),
                "max_score": float(np.max(res.scores)),
                "sum_score": float(np.sum(res.scores)),
                "all_nonnegative": bool(np.all(res.scores >= -1e-15)),
                "residual_l1": res.residual_l1,
                "diff_l1_vs_ref": float(np.linalg.norm(diff, ord=1)),
                "diff_linf_vs_ref": float(np.linalg.norm(diff, ord=np.inf)),
                "extra": res.extra,
            }
        )
    return rows


def run_all_methods(
    G: sparse.spmatrix,
    p: float = 0.85,
    tol: float = 1e-10,
    max_iter: int = 5000,
    dense_max_n: int = 1500,
    measure_memory: bool = True,
) -> dict[str, PageRankResult]:
    """Run all applicable numerical PageRank methods on connectivity matrix G."""
    n = G.shape[0]
    results: dict[str, PageRankResult] = {}

    if n <= dense_max_n:
        results["dense_power_iteration"] = pagerank_dense_power(
            G, p=p, tol=tol, max_iter=max_iter, track_history=True, measure_memory=measure_memory
        )

    results["sparse_power_iteration"] = pagerank_sparse_power(
        G, p=p, tol=tol, max_iter=max_iter, track_history=True, measure_memory=measure_memory
    )

    results["sparse_linear_system"] = pagerank_sparse_linear_system(
        G, p=p, measure_memory=measure_memory
    )

    results["eigenvalue_solver"] = pagerank_eigenvalue(
        G, p=p, tol=tol, dense_threshold=min(400, dense_max_n), measure_memory=measure_memory
    )

    results["networkx_reference"] = pagerank_networkx(
        G, p=p, tol=tol, max_iter=max_iter, measure_memory=measure_memory
    )

    return results
