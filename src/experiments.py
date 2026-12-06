"""Extended numerical linear algebra and network analysis experiments (Experiments A–G)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse, stats

from src.graph_analysis import (
    aggregate_by_group,
    analyze_connectivity_and_components,
    compare_template_vs_content_graph,
    detect_communities,
    detect_diagonal_blocks,
)
from src.numerical_methods import (
    compare_methods,
    pagerank_dense_power,
    pagerank_eigenvalue,
    pagerank_networkx,
    pagerank_sparse_linear_system,
    pagerank_sparse_power,
)
from src.storage import load_dataset_artifacts

logger = logging.getLogger(__name__)


def _save_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)


def run_harvard_replication(
    processed_dir: Path,
    experiments_dir: Path,
    dataset_name: str = "bogazici500",
    p: float = 0.85,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Reproduce Cleve Moler's Harvard500 structural analysis on Boğaziçi dataset."""
    nodes_df, _, G, metadata, _ = load_dataset_artifacts(processed_dir, dataset_name)
    res = pagerank_sparse_power(G, p=p, tol=tol, track_history=False)
    scores = res.scores
    blocks = detect_diagonal_blocks(G, nodes_df)

    order = np.argsort(-scores)
    top30 = []
    for rank_idx, idx in enumerate(order[:30], start=1):
        row = nodes_df.iloc[idx]
        top30.append(
            {
                "rank": rank_idx,
                "page_id": int(row["page_id"]),
                "pagerank": float(scores[idx]),
                "pagerank_pct": float(100.0 * scores[idx]),
                "in_degree": int(row["in_degree"]),
                "out_degree": int(row["out_degree"]),
                "title": str(row["title"]),
                "url": str(row["url"]),
                "org_unit": str(row["org_unit"]),
                "org_category": str(row["org_category"]),
            }
        )

    homepage_id = 0
    homepage_rank = int(np.where(order == homepage_id)[0][0]) + 1
    out = {
        "dataset_name": dataset_name,
        "matrix_dimensions": [int(G.shape[0]), int(G.shape[1])],
        "nnz": int(G.nnz),
        "density": float(G.nnz / (G.shape[0] * G.shape[1])),
        "num_directed_hyperlinks": int(G.nnz),
        "num_dangling_nodes": int(metadata["num_dangling_nodes"]),
        "dangling_pct": float(100.0 * metadata["dangling_fraction"]),
        "seed_page_url": str(nodes_df.at[homepage_id, "url"]),
        "seed_page_rank": homepage_rank,
        "seed_page_pr": float(scores[homepage_id]),
        "seed_page_pr_pct": float(100.0 * scores[homepage_id]),
        "top_page_url": top30[0]["url"] if top30 else "",
        "top_page_pr_pct": top30[0]["pagerank_pct"] if top30 else 0.0,
        "top10_cumulative_pr_pct": float(100.0 * np.sum(scores[order[:10]])),
        "top30_cumulative_pr_pct": float(100.0 * np.sum(scores[order[:30]])),
        "diagonal_blocks": blocks,
        "top30": top30,
    }
    _save_json(out, experiments_dir / f"harvard_replication_{dataset_name}.json")
    return out


def experiment_a_pagerank_vs_indegree(
    processed_dir: Path,
    experiments_dir: Path,
    dataset_name: str,
    p: float = 0.85,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Experiment A: Compare PageRank scores with simple incoming-link counts."""
    nodes_df, _, G, _, _ = load_dataset_artifacts(processed_dir, dataset_name)
    res = pagerank_sparse_power(G, p=p, tol=tol, track_history=False)
    scores = res.scores
    in_deg = np.asarray(G.sum(axis=1)).ravel().astype(np.int64)
    out_deg = np.asarray(G.sum(axis=0)).ravel().astype(np.int64)

    pearson_r, pearson_p = stats.pearsonr(in_deg, scores)
    spearman_r, spearman_p = stats.spearmanr(in_deg, scores)

    pr_ranks = stats.rankdata(-scores, method="min")
    in_ranks = stats.rankdata(-in_deg, method="min")

    top_pr_idx = int(np.argmax(scores))
    top_in_idx = int(np.argmax(in_deg))

    # G_csr row i holds incoming linkers j (col indices where G[i, j] == 1)
    G_csr = G.tocsr()

    def _explain_node(idx: int) -> dict[str, Any]:
        in_neighbors = G_csr.getrow(idx).indices
        top_linkers = []
        if len(in_neighbors) > 0:
            linker_order = in_neighbors[np.argsort(-scores[in_neighbors])[:5]]
            for j in linker_order:
                c_j = int(out_deg[j])
                contrib = float(p * scores[j] / c_j) if c_j > 0 else 0.0
                top_linkers.append(
                    {
                        "page_id": int(j),
                        "url": str(nodes_df.at[j, "url"]),
                        "pagerank": float(scores[j]),
                        "out_degree": c_j,
                        "transferred_mass": contrib,
                    }
                )
        mean_linker_pr = float(np.mean(scores[in_neighbors])) if len(in_neighbors) > 0 else 0.0
        mean_linker_out = float(np.mean(out_deg[in_neighbors])) if len(in_neighbors) > 0 else 0.0
        return {
            "page_id": int(idx),
            "url": str(nodes_df.at[idx, "url"]),
            "title": str(nodes_df.at[idx, "title"]),
            "org_unit": str(nodes_df.at[idx, "org_unit"]),
            "pagerank": float(scores[idx]),
            "pagerank_pct": float(100.0 * scores[idx]),
            "in_degree": int(in_deg[idx]),
            "out_degree": int(out_deg[idx]),
            "pr_rank": int(pr_ranks[idx]),
            "in_degree_rank": int(in_ranks[idx]),
            "rank_diff_in_minus_pr": int(in_ranks[idx] - pr_ranks[idx]),
            "pr_per_inlink": float(scores[idx] / max(int(in_deg[idx]), 1)),
            "mean_linker_pr": mean_linker_pr,
            "mean_linker_out_degree": mean_linker_out,
            "top_linkers": top_linkers,
        }

    # Outlier Category 1: High PageRank despite modest in-degree (top 80 by PR, largest rank boost in_rank - pr_rank)
    top_pr_pool = np.argsort(-scores)[: min(80, len(scores))]
    high_pr_low_in_ids = sorted(
        [int(i) for i in top_pr_pool if in_deg[i] > 0],
        key=lambda i: (pr_ranks[i] - in_ranks[i]),
    )[:10]

    # Outlier Category 2: High in-degree but comparatively low PageRank (top 80 by in-degree, largest negative boost)
    top_in_pool = np.argsort(-in_deg)[: min(80, len(scores))]
    high_in_low_pr_ids = sorted(
        [int(i) for i in top_in_pool if in_deg[i] > 0],
        key=lambda i: (in_ranks[i] - pr_ranks[i]),
    )[:10]

    result = {
        "dataset_name": dataset_name,
        "num_pages": int(len(scores)),
        "pearson_r": float(pearson_r),
        "pearson_p": float(pearson_p),
        "spearman_rho": float(spearman_r),
        "spearman_p": float(spearman_p),
        "top_pagerank_equals_top_indegree": bool(top_pr_idx == top_in_idx),
        "top_pagerank_page": _explain_node(top_pr_idx),
        "top_indegree_page": _explain_node(top_in_idx),
        "high_pr_low_indegree_outliers": [_explain_node(i) for i in high_pr_low_in_ids],
        "high_indegree_low_pr_outliers": [_explain_node(i) for i in high_in_low_pr_ids],
    }
    _save_json(result, experiments_dir / f"experiment_a_pr_vs_indegree_{dataset_name}.json")
    return result


def experiment_b_damping_sensitivity(
    processed_dir: Path,
    experiments_dir: Path,
    dataset_name: str,
    damping_values: list[float],
    default_p: float = 0.85,
    tol: float = 1e-10,
    max_iter: int = 5000,
) -> dict[str, Any]:
    """Experiment B: Damping factor sensitivity, ranking stability, and subdominant eigenvalue."""
    nodes_df, _, G, _, _ = load_dataset_artifacts(processed_dir, dataset_name)
    n = len(nodes_df)

    scores_by_p: dict[float, np.ndarray] = {}
    ranks_by_p: dict[float, np.ndarray] = {}
    sweep_rows: list[dict[str, Any]] = []

    for p in damping_values:
        res_pow = pagerank_sparse_power(G, p=p, tol=tol, max_iter=max_iter, track_history=True)
        # Compute subdominant eigenvalue |lambda_2(p)|
        try:
            res_eig = pagerank_eigenvalue(G, p=p, tol=1e-8, dense_threshold=400)
            subdom_eig = float(res_eig.extra.get("subdominant_eigenvalue_abs", np.nan))
        except Exception:
            subdom_eig = float("nan")

        s = res_pow.scores
        scores_by_p[p] = s
        ranks_by_p[p] = stats.rankdata(-s, method="min")

        # Gini coefficient of PageRank distribution
        s_sorted = np.sort(s)
        idx = np.arange(1, n + 1)
        gini = float((2.0 * np.sum(idx * s_sorted) / (n * np.sum(s_sorted))) - (n + 1.0) / n)
        entropy = float(-np.sum(s * np.log2(np.maximum(s, 1e-30))))

        top15 = [
            {
                "rank": r + 1,
                "page_id": int(i),
                "url": str(nodes_df.at[i, "url"]),
                "title": str(nodes_df.at[i, "title"]),
                "pagerank": float(s[i]),
            }
            for r, i in enumerate(np.argsort(-s)[:15])
        ]
        sweep_rows.append(
            {
                "p": float(p),
                "iterations": int(res_pow.iterations),
                "converged": bool(res_pow.converged),
                "runtime_seconds": float(res_pow.runtime_seconds),
                "residual_l1": float(res_pow.residual_l1),
                "subdominant_eigenvalue_abs": None if np.isnan(subdom_eig) else subdom_eig,
                "max_pagerank": float(np.max(s)),
                "min_pagerank": float(np.min(s)),
                "std_pagerank": float(np.std(s)),
                "gini": gini,
                "shannon_entropy_bits": entropy,
                "top15": top15,
            }
        )

    # Compare each p against default_p = 0.85
    ref_p = default_p if default_p in scores_by_p else damping_values[len(damping_values) // 2]
    ref_scores = scores_by_p[ref_p]
    ref_ranks = ranks_by_p[ref_p]
    ref_top20 = set(np.argsort(-ref_scores)[:20].tolist())

    for row in sweep_rows:
        p = row["p"]
        s = scores_by_p[p]
        rho, _ = stats.spearmanr(ref_scores, s)
        r_pear, _ = stats.pearsonr(ref_scores, s)
        cur_top20 = set(np.argsort(-s)[:20].tolist())
        row["spearman_vs_default"] = float(rho)
        row["pearson_vs_default"] = float(r_pear)
        row["l1_diff_vs_default"] = float(np.linalg.norm(s - ref_scores, ord=1))
        row["top20_jaccard_vs_default"] = float(len(cur_top20 & ref_top20) / max(len(cur_top20 | ref_top20), 1))
        row["mean_abs_rank_shift_top50"] = float(
            np.mean(np.abs(ranks_by_p[p][np.argsort(-ref_scores)[:50]] - ref_ranks[np.argsort(-ref_scores)[:50]]))
        )

    # Track rank trajectories of the default_p top-15 pages across all damping values
    tracked_ids = np.argsort(-ref_scores)[:15].tolist()
    rank_trajectories = []
    for pid in tracked_ids:
        rank_trajectories.append(
            {
                "page_id": int(pid),
                "url": str(nodes_df.at[pid, "url"]),
                "title": str(nodes_df.at[pid, "title"]),
                "org_unit": str(nodes_df.at[pid, "org_unit"]),
                "ranks": {str(p): int(ranks_by_p[p][pid]) for p in damping_values},
                "scores": {str(p): float(scores_by_p[p][pid]) for p in damping_values},
            }
        )

    # Pairwise Spearman matrix
    pairwise_spearman = {
        str(p1): {
            str(p2): float(stats.spearmanr(scores_by_p[p1], scores_by_p[p2])[0])
            for p2 in damping_values
        }
        for p1 in damping_values
    }

    result = {
        "dataset_name": dataset_name,
        "default_p": ref_p,
        "tolerance": tol,
        "sweep": sweep_rows,
        "rank_trajectories_top15": rank_trajectories,
        "pairwise_spearman": pairwise_spearman,
    }
    _save_json(result, experiments_dir / f"experiment_b_damping_sensitivity_{dataset_name}.json")
    return result


def experiment_c_convergence_analysis(
    processed_dir: Path,
    experiments_dir: Path,
    primary_dataset: str,
    all_dataset_names: list[str],
    damping_values: list[float],
    default_p: float = 0.85,
    tol: float = 1e-10,
    max_iter: int = 5000,
) -> dict[str, Any]:
    """Experiment C: Convergence histories across damping factors, graph sizes, and initial vectors."""
    _, _, G_primary, _, _ = load_dataset_artifacts(processed_dir, primary_dataset)
    n = G_primary.shape[0]

    # 1. Across damping factors
    by_damping: dict[str, dict[str, Any]] = {}
    for p in damping_values:
        res = pagerank_sparse_power(G_primary, p=p, tol=tol, max_iter=max_iter, track_history=True)
        diffs = res.step_diff_history
        # Estimate asymptotic contraction factor from last 10 non-trivial steps
        tail = [diffs[k] / diffs[k - 1] for k in range(max(1, len(diffs) - 12), len(diffs)) if diffs[k - 1] > 1e-13]
        est_rate = float(np.median(tail)) if tail else float("nan")
        try:
            eig_res = pagerank_eigenvalue(G_primary, p=p, tol=1e-8, dense_threshold=400)
            lambda2 = float(eig_res.extra.get("subdominant_eigenvalue_abs", np.nan))
        except Exception:
            lambda2 = float("nan")

        by_damping[str(p)] = {
            "p": float(p),
            "iterations": int(res.iterations),
            "empirical_contraction_rate": None if np.isnan(est_rate) else est_rate,
            "subdominant_eigenvalue_abs": None if np.isnan(lambda2) else lambda2,
            "step_diff_l1": diffs,
            "residual_l1": res.residual_history,
        }

    # 2. Across graph sizes (at default_p)
    by_graph_size: dict[str, dict[str, Any]] = {}
    for ds_name in all_dataset_names:
        _, _, G_ds, meta_ds, _ = load_dataset_artifacts(processed_dir, ds_name)
        res = pagerank_sparse_power(G_ds, p=default_p, tol=tol, max_iter=max_iter, track_history=True)
        diffs = res.step_diff_history
        tail = [diffs[k] / diffs[k - 1] for k in range(max(1, len(diffs) - 12), len(diffs)) if diffs[k - 1] > 1e-13]
        est_rate = float(np.median(tail)) if tail else float("nan")
        by_graph_size[ds_name] = {
            "num_pages": int(meta_ds["num_pages"]),
            "num_edges": int(meta_ds["num_edges"]),
            "iterations": int(res.iterations),
            "empirical_contraction_rate": None if np.isnan(est_rate) else est_rate,
            "step_diff_l1": diffs,
            "residual_l1": res.residual_history,
        }

    # 3. Across initial probability distributions (on primary_dataset at default_p)
    rng = np.random.default_rng(42)
    in_deg = np.asarray(G_primary.sum(axis=1)).ravel()
    delta_home = np.zeros(n, dtype=np.float64)
    delta_home[0] = 1.0
    delta_last = np.zeros(n, dtype=np.float64)
    delta_last[-1] = 1.0
    rand_dir = rng.dirichlet(np.ones(n))
    inv_in = 1.0 / (in_deg + 1.0)
    inv_in /= np.sum(inv_in)

    initializations = {
        "uniform": np.full(n, 1.0 / n, dtype=np.float64),
        "point_mass_homepage": delta_home,
        "point_mass_last_page": delta_last,
        "random_dirichlet": rand_dir,
        "inverse_indegree": inv_in,
    }

    by_init: dict[str, dict[str, Any]] = {}
    ref_x = pagerank_sparse_linear_system(G_primary, p=default_p).scores
    for label, x0 in initializations.items():
        res = pagerank_sparse_power(
            G_primary, p=default_p, tol=tol, max_iter=max_iter, x0=x0, track_history=True
        )
        by_init[label] = {
            "iterations": int(res.iterations),
            "final_residual_l1": float(res.residual_l1),
            "diff_vs_linear_l1": float(np.linalg.norm(res.scores - ref_x, ord=1)),
            "step_diff_l1": res.step_diff_history,
            "residual_l1": res.residual_history,
        }

    result = {
        "primary_dataset": primary_dataset,
        "default_p": default_p,
        "tolerance": tol,
        "by_damping": by_damping,
        "by_graph_size": by_graph_size,
        "by_initialization": by_init,
    }
    _save_json(result, experiments_dir / "experiment_c_convergence_analysis.json")
    return result


def experiment_d_computational_scalability(
    processed_dir: Path,
    experiments_dir: Path,
    all_dataset_names: list[str],
    p: float = 0.85,
    tol: float = 1e-10,
    max_iter: int = 5000,
    dense_max_n: int = 1500,
) -> dict[str, Any]:
    """Experiment D: Benchmark runtime, peak memory, iterations, accuracy, and storage across sizes."""
    benchmark_rows: list[dict[str, Any]] = []
    storage_rows: list[dict[str, Any]] = []

    for ds_name in all_dataset_names:
        _, _, G, meta, _ = load_dataset_artifacts(processed_dir, ds_name)
        n = int(meta["num_pages"])
        e = int(meta["num_edges"])

        sparse_g_bytes = int(G.data.nbytes + G.indices.nbytes + G.indptr.nbytes)
        dense_a_bytes = int(8 * n * n)
        storage_rows.append(
            {
                "dataset_name": ds_name,
                "n": n,
                "edges": e,
                "sparse_G_bytes": sparse_g_bytes,
                "dense_A_bytes": dense_a_bytes,
                "compression_ratio": float(dense_a_bytes / max(sparse_g_bytes, 1)),
            }
        )

        # Run methods with memory measurement and clean timing (without extra history overhead for speed)
        methods_res = {}
        if n <= dense_max_n:
            methods_res["dense_power_iteration"] = pagerank_dense_power(
                G, p=p, tol=tol, max_iter=max_iter, track_history=False, measure_memory=True
            )
        methods_res["sparse_power_iteration"] = pagerank_sparse_power(
            G, p=p, tol=tol, max_iter=max_iter, track_history=False, measure_memory=True
        )
        methods_res["sparse_linear_system"] = pagerank_sparse_linear_system(
            G, p=p, measure_memory=True
        )
        methods_res["eigenvalue_solver"] = pagerank_eigenvalue(
            G, p=p, tol=tol, dense_threshold=400, measure_memory=True
        )
        methods_res["networkx_reference"] = pagerank_networkx(
            G, p=p, tol=tol, max_iter=max_iter, measure_memory=True
        )

        comps = compare_methods(methods_res, reference_key="sparse_linear_system")
        for row in comps:
            benchmark_rows.append(
                {
                    "dataset_name": ds_name,
                    "n": n,
                    "edges": e,
                    "method": row["method"],
                    "iterations": row["iterations"],
                    "runtime_seconds": row["runtime_seconds"],
                    "peak_memory_bytes": row["peak_memory_bytes"],
                    "peak_memory_mb": float(row["peak_memory_bytes"] / (1024.0 * 1024.0)),
                    "residual_l1": row["residual_l1"],
                    "diff_l1_vs_ref": row["diff_l1_vs_ref"],
                    "diff_linf_vs_ref": row["diff_linf_vs_ref"],
                    "submethod": row["extra"].get("submethod", ""),
                }
            )

    # Theoretical dense vs sparse projection for web-scale graphs (assuming avg degree 15)
    projections = []
    for n_proj in [500, 5_000, 100_000, 1_000_000, 4_000_000_000]:
        dense_gb = (8.0 * (n_proj ** 2)) / (1024.0 ** 3)
        # CSR with avg 15 edges/node: ~12 bytes per edge (8B float64 + 4B int32) + 4B per row
        sparse_gb = (12.0 * 15.0 * n_proj + 4.0 * n_proj) / (1024.0 ** 3)
        projections.append(
            {
                "n": n_proj,
                "dense_A_gb": dense_gb,
                "sparse_G_avg15_gb": sparse_gb,
            }
        )

    result = {
        "damping": p,
        "tolerance": tol,
        "dense_max_n": dense_max_n,
        "benchmarks": benchmark_rows,
        "storage": storage_rows,
        "web_scale_projections": projections,
    }
    _save_json(result, experiments_dir / "experiment_d_scalability.json")
    pd.DataFrame(benchmark_rows).to_csv(experiments_dir / "experiment_d_scalability.csv", index=False)
    return result


def experiment_e_organizational_structure(
    processed_dir: Path,
    experiments_dir: Path,
    tables_dir: Path,
    dataset_name: str,
    p: float = 0.85,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Experiment E: Organizational aggregation, community detection, components, and template bias."""
    nodes_df, _, G, _, content_g = load_dataset_artifacts(processed_dir, dataset_name)
    res = pagerank_sparse_power(G, p=p, tol=tol, track_history=False)
    scores = res.scores

    by_domain = aggregate_by_group(nodes_df, scores, "domain")
    by_category = aggregate_by_group(nodes_df, scores, "org_category")
    by_unit = aggregate_by_group(nodes_df, scores, "org_unit")

    tables_dir.mkdir(parents=True, exist_ok=True)
    by_domain.to_csv(tables_dir / f"{dataset_name}_org_by_domain.csv", index=False)
    by_category.to_csv(tables_dir / f"{dataset_name}_org_by_category.csv", index=False)
    by_unit.to_csv(tables_dir / f"{dataset_name}_org_by_unit.csv", index=False)

    connectivity = analyze_connectivity_and_components(G)
    comm_labels, comm_info = detect_communities(G, nodes_df, scores, seed=42)
    template_comparison = compare_template_vs_content_graph(G, content_g, nodes_df, p=p, tol=tol)

    # Save community assignments for visualization
    comm_df = nodes_df[["page_id", "url", "title", "domain", "org_unit", "org_category", "in_degree", "out_degree"]].copy()
    comm_df["pagerank"] = scores
    comm_df["community_id"] = comm_labels
    comm_df.to_parquet(experiments_dir / f"communities_{dataset_name}.parquet", index=False)

    result = {
        "dataset_name": dataset_name,
        "num_pages": int(len(nodes_df)),
        "connectivity": connectivity,
        "communities": comm_info,
        "by_category": by_category.to_dict(orient="records"),
        "top_25_domains": by_domain.head(25).to_dict(orient="records"),
        "top_25_org_units": by_unit.head(25).to_dict(orient="records"),
        "template_vs_content": template_comparison,
    }
    _save_json(result, experiments_dir / f"experiment_e_organizational_{dataset_name}.json")
    return result


def experiment_f_link_manipulation(
    processed_dir: Path,
    experiments_dir: Path,
    dataset_name: str,
    p: float = 0.85,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Experiment F: Offline link manipulation simulations on a copy of the real web graph."""
    nodes_df, _, G_orig, _, _ = load_dataset_artifacts(processed_dir, dataset_name)
    n = G_orig.shape[0]
    base_res = pagerank_sparse_power(G_orig, p=p, tol=tol, track_history=False)
    base_pr = base_res.scores
    base_ranks = stats.rankdata(-base_pr, method="min")
    out_deg = np.asarray(G_orig.sum(axis=0)).ravel().astype(int)
    in_deg = np.asarray(G_orig.sum(axis=1)).ravel().astype(int)

    order = np.argsort(-base_pr)
    # Pick #1 ranked page as top hub, a low-ranked page (around 85th percentile) as target,
    # and a low-ranked page with non-zero out-degree (similar out-degree if possible) as low-PR linker.
    top_hub = int(order[0])

    # Find a low-ranked target NOT currently linked by top_hub
    G_csc = G_orig.tocsc()
    top_hub_targets = set(G_csc.getcol(top_hub).indices.tolist())
    target = int(order[int(0.85 * n)])
    for cand in order[int(0.75 * n) : int(0.95 * n)]:
        if int(cand) not in top_hub_targets and int(cand) != top_hub:
            target = int(cand)
            break

    # Find a low-ranked source page (around 80th-95th percentile) with out_degree > 0 not linking to target
    low_source = int(order[int(0.80 * n)])
    for cand in order[int(0.75 * n) :]:
        c_idx = int(cand)
        if c_idx in (top_hub, target) or out_deg[c_idx] == 0:
            continue
        if target not in set(G_csc.getcol(c_idx).indices.tolist()):
            low_source = c_idx
            break

    # Also find a low-ranked source with small out-degree (1..5) for fair per-link comparison
    low_source_small_out = low_source
    for cand in order[int(0.75 * n) :]:
        c_idx = int(cand)
        if c_idx in (top_hub, target) or out_deg[c_idx] == 0 or out_deg[c_idx] > 5:
            continue
        if target not in set(G_csc.getcol(c_idx).indices.tolist()):
            low_source_small_out = c_idx
            break

    def _run_modified(G_mod: sparse.spmatrix, target_idx: int) -> dict[str, Any]:
        r = pagerank_sparse_power(G_mod, p=p, tol=tol, track_history=False)
        s = r.scores
        rk = stats.rankdata(-s, method="min")
        old_pr = float(base_pr[target_idx])
        new_pr = float(s[target_idx])
        return {
            "target_old_pr": old_pr,
            "target_new_pr": new_pr,
            "target_abs_gain": new_pr - old_pr,
            "target_rel_gain_pct": float(100.0 * (new_pr - old_pr) / max(old_pr, 1e-15)),
            "target_old_rank": int(base_ranks[target_idx]),
            "target_new_rank": int(rk[target_idx]),
            "target_rank_improvement": int(base_ranks[target_idx] - rk[target_idx]),
        }

    # Scenario 1A: Add 1 link from top_hub -> target
    G_1a = G_orig.tolil(copy=True)
    G_1a[target, top_hub] = 1.0
    scen_1a = _run_modified(G_1a.tocsc(), target)
    scen_1a.update(
        {
            "scenario": "add_link_from_top_hub",
            "source_id": top_hub,
            "source_url": str(nodes_df.at[top_hub, "url"]),
            "source_pr": float(base_pr[top_hub]),
            "source_out_degree_before": int(out_deg[top_hub]),
        }
    )

    # Scenario 1B: Add 1 link from low_source_small_out -> target
    G_1b = G_orig.tolil(copy=True)
    G_1b[target, low_source_small_out] = 1.0
    scen_1b = _run_modified(G_1b.tocsc(), target)
    scen_1b.update(
        {
            "scenario": "add_link_from_low_ranked_page",
            "source_id": low_source_small_out,
            "source_url": str(nodes_df.at[low_source_small_out, "url"]),
            "source_pr": float(base_pr[low_source_small_out]),
            "source_out_degree_before": int(out_deg[low_source_small_out]),
        }
    )

    # Scenario 2: Outgoing-link dilution on top_hub (after linking top_hub -> target, add k extra outgoing links)
    non_targets = [i for i in range(n) if i != top_hub and i != target and i not in top_hub_targets]
    dilution_curve = []
    for k_extra in [0, 5, 15, 30, 60, 120, 250]:
        if k_extra > len(non_targets):
            continue
        G_dil = G_orig.tolil(copy=True)
        G_dil[target, top_hub] = 1.0
        for extra_t in non_targets[:k_extra]:
            G_dil[extra_t, top_hub] = 1.0
        res_d = _run_modified(G_dil.tocsc(), target)
        res_d["extra_outlinks_added"] = int(k_extra)
        res_d["hub_total_out_degree"] = int(out_deg[top_hub] + 1 + k_extra)
        dilution_curve.append(res_d)

    # Scenario 3: Artificial interconnected clusters / link farms of size m -> target
    # Compare: (a) isolated clique pointing to target, (b) clique + target links back (ring/loop),
    #          (c) clique + 1 incoming link from top_hub into clique
    farm_results = []
    for m in [5, 10, 25, 50]:
        n_new = n + m
        # Build base expanded matrix
        G_coo = G_orig.tocoo()
        base_rows = G_coo.row.tolist()
        base_cols = G_coo.col.tolist()

        # Clique edges among nodes [n, ..., n + m - 1] + every clique node links to target
        clique_rows = []
        clique_cols = []
        for u in range(n, n_new):
            clique_rows.append(target)
            clique_cols.append(u)
            for v in range(n, n_new):
                if u != v:
                    clique_rows.append(v)
                    clique_cols.append(u)

        # (a) Isolated clique -> target
        G_iso = sparse.csc_matrix(
            (np.ones(len(base_rows) + len(clique_rows)), (base_rows + clique_rows, base_cols + clique_cols)),
            shape=(n_new, n_new),
        )
        pr_iso = pagerank_sparse_power(G_iso, p=p, tol=tol, track_history=False).scores
        # Rescale existing pages or measure raw score & rank among original pages
        rk_iso_orig = int(np.sum(pr_iso[:n] > pr_iso[target])) + 1

        # (b) Mutual loop: target also links back to all clique nodes
        loop_rows = base_rows + clique_rows + list(range(n, n_new))
        loop_cols = base_cols + clique_cols + [target] * m
        G_loop = sparse.csc_matrix(
            (np.ones(len(loop_rows)), (loop_rows, loop_cols)),
            shape=(n_new, n_new),
        )
        pr_loop = pagerank_sparse_power(G_loop, p=p, tol=tol, track_history=False).scores
        rk_loop_orig = int(np.sum(pr_loop[:n] > pr_loop[target])) + 1

        # (c) Clique endorsed by 1 link from top_hub -> clique[0]
        end_rows = base_rows + clique_rows + [n]
        end_cols = base_cols + clique_cols + [top_hub]
        G_end = sparse.csc_matrix(
            (np.ones(len(end_rows)), (end_rows, end_cols)),
            shape=(n_new, n_new),
        )
        pr_end = pagerank_sparse_power(G_end, p=p, tol=tol, track_history=False).scores
        rk_end_orig = int(np.sum(pr_end[:n] > pr_end[target])) + 1

        farm_results.append(
            {
                "cluster_size_m": m,
                "baseline_target_pr": float(base_pr[target]),
                "baseline_target_rank": int(base_ranks[target]),
                "isolated_clique_target_pr": float(pr_iso[target]),
                "isolated_clique_target_rank_in_orig": rk_iso_orig,
                "isolated_clique_rel_gain_pct": float(100.0 * (pr_iso[target] - base_pr[target]) / base_pr[target]),
                "mutual_loop_target_pr": float(pr_loop[target]),
                "mutual_loop_target_rank_in_orig": rk_loop_orig,
                "mutual_loop_rel_gain_pct": float(100.0 * (pr_loop[target] - base_pr[target]) / base_pr[target]),
                "hub_endorsed_clique_target_pr": float(pr_end[target]),
                "hub_endorsed_clique_target_rank_in_orig": rk_end_orig,
                "hub_endorsed_clique_rel_gain_pct": float(100.0 * (pr_end[target] - base_pr[target]) / base_pr[target]),
            }
        )

    # Scenario 4: Link removal — remove links from top 5 hubs to rank #2 (or rank #3) page
    mid_target = int(order[2]) if n > 5 else int(order[-1])
    G_csr = G_orig.tocsr()
    linkers_of_mid = G_csr.getrow(mid_target).indices
    top_linkers_mid = linkers_of_mid[np.argsort(-base_pr[linkers_of_mid])[:3]].tolist()
    G_rem = G_orig.tolil(copy=True)
    for src_j in top_linkers_mid:
        G_rem[mid_target, src_j] = 0.0
    scen_removal = _run_modified(G_rem.tocsc(), mid_target)
    scen_removal.update(
        {
            "scenario": "remove_top3_incoming_links_from_rank3_page",
            "target_id": mid_target,
            "target_url": str(nodes_df.at[mid_target, "url"]),
            "removed_source_urls": [str(nodes_df.at[j, "url"]) for j in top_linkers_mid],
        }
    )

    result = {
        "dataset_name": dataset_name,
        "target_page": {
            "page_id": target,
            "url": str(nodes_df.at[target, "url"]),
            "title": str(nodes_df.at[target, "title"]),
            "org_unit": str(nodes_df.at[target, "org_unit"]),
            "baseline_pr": float(base_pr[target]),
            "baseline_rank": int(base_ranks[target]),
            "in_degree": int(in_deg[target]),
            "out_degree": int(out_deg[target]),
        },
        "single_link_comparison": {
            "from_top_hub": scen_1a,
            "from_low_ranked": scen_1b,
            "gain_ratio_top_vs_low": float(
                scen_1a["target_abs_gain"] / max(scen_1b["target_abs_gain"], 1e-15)
            ),
        },
        "outlink_dilution_curve": dilution_curve,
        "artificial_cluster_simulations": farm_results,
        "link_removal_simulation": scen_removal,
    }
    _save_json(result, experiments_dir / f"experiment_f_link_manipulation_{dataset_name}.json")
    return result


def experiment_g_dataset_size_sensitivity(
    processed_dir: Path,
    experiments_dir: Path,
    all_dataset_names: list[str],
    p: float = 0.85,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Experiment G: Track ranking stability and PageRank shifts across nested dataset sizes."""
    datasets_info: dict[str, dict[str, Any]] = {}
    for ds_name in all_dataset_names:
        nodes_df, _, G, meta, _ = load_dataset_artifacts(processed_dir, ds_name)
        res = pagerank_sparse_power(G, p=p, tol=tol, track_history=False)
        scores = res.scores
        ranks = stats.rankdata(-scores, method="min")
        url_to_pr = dict(zip(nodes_df["url"].tolist(), scores.tolist()))
        url_to_rank = dict(zip(nodes_df["url"].tolist(), ranks.astype(int).tolist()))
        order = np.argsort(-scores)
        datasets_info[ds_name] = {
            "n": int(meta["num_pages"]),
            "edges": int(meta["num_edges"]),
            "density": float(meta["density"]),
            "dangling_pct": float(100.0 * meta["dangling_fraction"]),
            "unique_domains": int(meta["unique_domains"]),
            "seed_url": str(nodes_df.at[0, "url"]),
            "seed_pr": float(scores[0]),
            "seed_rank": int(url_to_rank[str(nodes_df.at[0, "url"])]),
            "top_url": str(nodes_df.at[order[0], "url"]),
            "top_pr": float(scores[order[0]]),
            "top10_urls": [str(nodes_df.at[i, "url"]) for i in order[:10]],
            "top20_urls": [str(nodes_df.at[i, "url"]) for i in order[:20]],
            "url_to_pr": url_to_pr,
            "url_to_rank": url_to_rank,
            "url_to_title": dict(zip(nodes_df["url"].tolist(), nodes_df["title"].tolist())),
            "url_to_unit": dict(zip(nodes_df["url"].tolist(), nodes_df["org_unit"].tolist())),
        }

    # Sort dataset names by n ascending
    ordered_names = sorted(all_dataset_names, key=lambda name: datasets_info[name]["n"])
    smallest = ordered_names[0]
    largest = ordered_names[-1]

    # Pairwise Spearman correlation on shared URLs + Top-10/Top-20 Jaccard overlaps
    pairwise_comparisons = []
    for i in range(len(ordered_names)):
        for j in range(i + 1, len(ordered_names)):
            d1, d2 = ordered_names[i], ordered_names[j]
            info1, info2 = datasets_info[d1], datasets_info[d2]
            shared = sorted(set(info1["url_to_pr"].keys()) & set(info2["url_to_pr"].keys()))
            v1 = np.array([info1["url_to_pr"][u] for u in shared])
            v2 = np.array([info2["url_to_pr"][u] for u in shared])
            rho, _ = stats.spearmanr(v1, v2)
            r_p, _ = stats.pearsonr(v1, v2)
            j10 = len(set(info1["top10_urls"]) & set(info2["top10_urls"])) / max(
                len(set(info1["top10_urls"]) | set(info2["top10_urls"])), 1
            )
            j20 = len(set(info1["top20_urls"]) & set(info2["top20_urls"])) / max(
                len(set(info1["top20_urls"]) | set(info2["top20_urls"])), 1
            )
            pairwise_comparisons.append(
                {
                    "dataset_a": d1,
                    "dataset_b": d2,
                    "shared_urls": len(shared),
                    "spearman_rho_shared": float(rho),
                    "pearson_r_shared": float(r_p),
                    "top10_overlap": len(set(info1["top10_urls"]) & set(info2["top10_urls"])),
                    "top10_jaccard": float(j10),
                    "top20_overlap": len(set(info1["top20_urls"]) & set(info2["top20_urls"])),
                    "top20_jaccard": float(j20),
                }
            )

    # Track top-15 URLs from the smallest dataset that appear in ALL datasets,
    # plus top-15 URLs from bogazici500 (if present) or largest dataset
    anchor_name = "bogazici500" if "bogazici500" in datasets_info else largest
    shared_all = set(datasets_info[smallest]["url_to_pr"].keys())
    for name in ordered_names[1:]:
        shared_all &= set(datasets_info[name]["url_to_pr"].keys())

    anchor_ranked_shared = sorted(
        list(shared_all),
        key=lambda u: datasets_info[anchor_name]["url_to_rank"][u],
    )[:15]

    trajectories = []
    for u in anchor_ranked_shared:
        trajectories.append(
            {
                "url": u,
                "title": datasets_info[largest]["url_to_title"].get(u, ""),
                "org_unit": datasets_info[largest]["url_to_unit"].get(u, ""),
                "ranks_by_dataset": {name: int(datasets_info[name]["url_to_rank"][u]) for name in ordered_names},
                "pr_by_dataset": {name: float(datasets_info[name]["url_to_pr"][u]) for name in ordered_names},
            }
        )

    dataset_summaries = [
        {
            "dataset_name": name,
            "n": datasets_info[name]["n"],
            "edges": datasets_info[name]["edges"],
            "density": datasets_info[name]["density"],
            "dangling_pct": datasets_info[name]["dangling_pct"],
            "unique_domains": datasets_info[name]["unique_domains"],
            "seed_url": datasets_info[name]["seed_url"],
            "seed_pr": datasets_info[name]["seed_pr"],
            "seed_rank": datasets_info[name]["seed_rank"],
            "top_url": datasets_info[name]["top_url"],
            "top_pr": datasets_info[name]["top_pr"],
        }
        for name in ordered_names
    ]

    result = {
        "ordered_datasets": ordered_names,
        "dataset_summaries": dataset_summaries,
        "pairwise_comparisons": pairwise_comparisons,
        "shared_url_trajectories": trajectories,
    }
    _save_json(result, experiments_dir / "experiment_g_dataset_size_sensitivity.json")
    return result
