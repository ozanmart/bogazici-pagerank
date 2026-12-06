"""High-level PageRank orchestration, Moler tiny-web validation, and ranked table export."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from src.graph_builder import build_connectivity_matrix
from src.numerical_methods import (
    compare_methods,
    pagerank_sparse_power,
    run_all_methods,
    verify_column_stochastic,
)
from src.storage import load_dataset_artifacts

logger = logging.getLogger(__name__)

# Cleve Moler, Experiments with MATLAB, Ch. 7, Figure 7.1 (6-page tiny Web)
MOLER_TINY_URLS = [
    "http://www.alpha.com",
    "http://www.beta.com",
    "http://www.gamma.com",
    "http://www.delta.com",
    "http://www.rho.com",
    "http://www.sigma.com",
]
# 1-based MATLAB indices from page 5 of pagerank.pdf:
# i = [2 6 3 4 4 5 6 1 1] (destination / row)
# j = [1 1 2 2 3 3 3 4 6] (source / col)
MOLER_TINY_TARGETS_0 = np.array([1, 5, 2, 3, 3, 4, 5, 0, 0], dtype=np.int64)
MOLER_TINY_SOURCES_0 = np.array([0, 0, 1, 1, 2, 2, 2, 3, 5], dtype=np.int64)
MOLER_TINY_EXPECTED = np.array([0.3210, 0.1705, 0.1066, 0.1368, 0.0643, 0.2007], dtype=np.float64)


def build_moler_tiny_web() -> tuple[list[str], sparse.csc_matrix]:
    """Return (urls, G) for the 6-node example in Figure 7.1 of Moler's Chapter 7."""
    G = build_connectivity_matrix(6, MOLER_TINY_SOURCES_0, MOLER_TINY_TARGETS_0, remove_self_loops=True)
    return list(MOLER_TINY_URLS), G


def build_moler_disconnected_web() -> tuple[list[str], sparse.csc_matrix]:
    """Return (urls, G) for Exercise 7.6 / Figure 7.5 (two disjoint components)."""
    # Component 1: alpha(0)->beta(1), alpha(0)->gamma(2), beta(1)->gamma(2), beta(1)->delta(3),
    #              gamma(2)->delta(3), delta(3)->alpha(0)
    # Component 2: rho(4)->sigma(5), sigma(5)->rho(4)
    src = np.array([0, 0, 1, 1, 2, 3, 4, 5], dtype=np.int64)
    tgt = np.array([1, 2, 2, 3, 3, 0, 5, 4], dtype=np.int64)
    G = build_connectivity_matrix(6, src, tgt, remove_self_loops=True)
    return list(MOLER_TINY_URLS), G


def validate_moler_tiny_web(output_path: str | Path | None = None) -> dict[str, Any]:
    """Validate all 5 numerical methods against Moler's 6-page example (Figure 7.1)."""
    urls, G = build_moler_tiny_web()
    stoch_check = verify_column_stochastic(G, p=0.85, dense_check=True)
    results = run_all_methods(G, p=0.85, tol=1e-12, dense_max_n=100, measure_memory=False)
    comparisons = compare_methods(results, reference_key="sparse_linear_system")

    ref_scores = results["sparse_linear_system"].scores
    max_err_vs_pdf = max(float(np.max(np.abs(np.round(result.scores, 4) - MOLER_TINY_EXPECTED))) for result in results.values())

    in_deg = np.asarray(G.sum(axis=1)).ravel().astype(int)
    out_deg = np.asarray(G.sum(axis=0)).ravel().astype(int)

    order = np.argsort(-ref_scores)
    ranked_table = [
        {
            "rank": rank_idx + 1,
            "page_id_1based": int(i + 1),
            "url": urls[i],
            "pagerank": float(ref_scores[i]),
            "pdf_expected": float(MOLER_TINY_EXPECTED[i]),
            "in_degree": int(in_deg[i]),
            "out_degree": int(out_deg[i]),
        }
        for rank_idx, i in enumerate(order)
    ]

    payload = {
        "name": "Moler Chapter 7 Figure 7.1 (6-page Tiny Web)",
        "column_stochastic_check": stoch_check,
        "max_abs_diff_vs_pdf_4dp": max_err_vs_pdf,
        "matches_pdf_to_4dp": bool(max_err_vs_pdf == 0.0),
        "method_comparisons": comparisons,
        "scores_discovery_order": [float(s) for s in ref_scores],
        "urls": urls,
        "ranked_table": ranked_table,
    }
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
    return payload


def compute_and_save_dataset_pagerank(
    processed_dir: str | Path,
    tables_dir: str | Path,
    dataset_name: str,
    p: float = 0.85,
    tol: float = 1e-10,
    max_iter: int = 5000,
    dense_max_n: int = 1500,
) -> dict[str, Any]:
    """Compute PageRank via all methods on a dataset, validate, and export ranked tables."""
    nodes_df, edges_df, G, metadata, content_g = load_dataset_artifacts(processed_dir, dataset_name)
    n = len(nodes_df)

    stoch_check = verify_column_stochastic(G, p=p, dense_check=(n <= dense_max_n))
    results = run_all_methods(
        G, p=p, tol=tol, max_iter=max_iter, dense_max_n=dense_max_n, measure_memory=True
    )
    comparisons = compare_methods(results, reference_key="networkx_reference")

    # Use sparse_power_iteration as primary PageRank vector
    primary_scores = results["sparse_power_iteration"].scores
    nodes_df = nodes_df.copy()
    nodes_df["pagerank"] = primary_scores
    nodes_df["pagerank_pct"] = 100.0 * primary_scores

    # Also compute content-only PageRank if content_g is available
    if content_g is not None and content_g.shape == G.shape:
        content_res = pagerank_sparse_power(content_g, p=p, tol=tol, max_iter=max_iter, track_history=False)
        nodes_df["content_pagerank"] = content_res.scores
        nodes_df["content_pagerank_pct"] = 100.0 * content_res.scores

    # Persist updated nodes with PageRank back into processed dataset directory
    ds_dir = Path(processed_dir) / dataset_name
    nodes_df.to_parquet(ds_dir / "nodes.parquet", index=False)
    nodes_df.to_csv(ds_dir / "nodes.csv", index=False)
    nodes_df.to_json(ds_dir / "nodes.json", orient="records", indent=2, force_ascii=False)

    # Export full ranking and top-30 Harvard-style table
    ranked_df = nodes_df.sort_values("pagerank", ascending=False).reset_index(drop=True)
    ranked_df.insert(0, "rank", np.arange(1, len(ranked_df) + 1))

    harvard_cols = [
        "rank",
        "page_id",
        "pagerank",
        "pagerank_pct",
        "in_degree",
        "out_degree",
        "title",
        "url",
        "org_unit",
        "org_category",
        "domain",
        "crawl_depth",
    ]
    export_cols = [c for c in harvard_cols if c in ranked_df.columns]
    tables_out = Path(tables_dir)
    tables_out.mkdir(parents=True, exist_ok=True)

    ranked_df[export_cols].to_csv(tables_out / f"{dataset_name}_full_ranking.csv", index=False)
    ranked_df[export_cols].to_parquet(tables_out / f"{dataset_name}_full_ranking.parquet", index=False)
    ranked_df[export_cols].head(30).to_csv(tables_out / f"{dataset_name}_top30.csv", index=False)

    # Method validation table
    comp_df = pd.DataFrame([{k: v for k, v in row.items() if k != "extra"} for row in comparisons])
    comp_df.to_csv(tables_out / f"{dataset_name}_method_comparison.csv", index=False)

    summary = {
        "dataset_name": dataset_name,
        "num_pages": n,
        "num_edges": int(G.nnz),
        "damping": p,
        "tolerance": tol,
        "column_stochastic_check": stoch_check,
        "method_comparisons": comparisons,
        "top_10": ranked_df[export_cols].head(10).to_dict(orient="records"),
    }
    with (tables_out / f"{dataset_name}_pagerank_validation.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    logger.info(
        "Validated %s PageRank: top page=%s (PR=%.5f), max L1 diff vs NetworkX=%.2e",
        dataset_name,
        ranked_df.at[0, "url"],
        float(ranked_df.at[0, "pagerank"]),
        max(r["diff_l1_vs_ref"] for r in comparisons),
    )
    return summary
