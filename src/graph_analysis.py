"""Graph connectivity, diagonal block detection, community detection, and organizational analysis."""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse, stats

from src.numerical_methods import pagerank_sparse_power


def build_nx_digraph(G: sparse.spmatrix) -> nx.DiGraph:
    """Build a NetworkX DiGraph where edge (j -> i) corresponds to G[i, j] = 1."""
    n = G.shape[0]
    G_coo = G.tocoo()
    dg = nx.DiGraph()
    dg.add_nodes_from(range(n))
    dg.add_edges_from(zip(G_coo.col.tolist(), G_coo.row.tolist()))
    return dg


def detect_diagonal_blocks(
    G: sparse.spmatrix,
    nodes_df: pd.DataFrame,
    window_size: int = 20,
    min_density: float = 0.15,
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """Detect dense near-diagonal blocks in discovery order (analogous to Moler Ex. 7.3).

    Scans sliding windows along the diagonal of G and merges overlapping high-density intervals.
    """
    n = G.shape[0]
    if n < 10:
        return []
    w = min(window_size, max(8, n // 15))
    G_csr = G.tocsr()
    global_density = float(G.nnz / (n * n)) if n > 0 else 0.0
    threshold = min(0.60, max(min_density, global_density * 2.5))

    candidate_windows: list[tuple[int, int, float, int]] = []
    step = max(2, w // 4)
    for start in range(0, max(1, n - w + 1), step):
        end = min(n, start + w)
        sub = G_csr[start:end, start:end]
        size = end - start
        possible = size * (size - 1)
        dens = float(sub.nnz / possible) if possible > 0 else 0.0
        if dens >= threshold and sub.nnz >= 10:
            candidate_windows.append((start, end, dens, int(sub.nnz)))

    if not candidate_windows:
        return []

    # Merge overlapping high-density windows
    candidate_windows.sort(key=lambda x: x[0])
    merged: list[list[int]] = []
    for s, e, _, _ in candidate_windows:
        if not merged or s > merged[-1][1]:
            merged.append([s, e])
        else:
            merged[-1][1] = max(merged[-1][1], e)

    blocks: list[dict[str, Any]] = []
    for s, e in merged:
        sub = G_csr[s:e, s:e]
        size = e - s
        possible = size * (size - 1)
        dens = float(sub.nnz / possible) if possible > 0 else 0.0
        sub_nodes = nodes_df.iloc[s:e]
        dom_counts = sub_nodes["domain"].value_counts()
        unit_counts = sub_nodes["org_unit"].value_counts()
        top_dom = str(dom_counts.index[0]) if len(dom_counts) > 0 else ""
        top_dom_share = float(dom_counts.iloc[0] / size) if len(dom_counts) > 0 else 0.0
        top_unit = str(unit_counts.index[0]) if len(unit_counts) > 0 else ""
        blocks.append(
            {
                "start_id": int(s),
                "end_id": int(e - 1),
                "size": int(size),
                "internal_edges": int(sub.nnz),
                "internal_density": dens,
                "density_ratio_vs_global": float(dens / global_density) if global_density > 0 else 0.0,
                "dominant_domain": top_dom,
                "dominant_domain_share": top_dom_share,
                "dominant_org_unit": top_unit,
                "sample_urls": sub_nodes["url"].head(3).tolist(),
            }
        )

    blocks.sort(key=lambda b: (-b["internal_edges"], -b["internal_density"]))
    return blocks[:top_k]


def analyze_connectivity_and_components(G: sparse.spmatrix) -> dict[str, Any]:
    """Compute SCC, WCC, bow-tie structure, reciprocity, and degree summary."""
    dg = build_nx_digraph(G)
    n = dg.number_of_nodes()
    e = dg.number_of_edges()

    wccs = sorted(nx.weakly_connected_components(dg), key=len, reverse=True)
    sccs = sorted(nx.strongly_connected_components(dg), key=len, reverse=True)
    largest_scc = sccs[0] if sccs else set()
    nontrivial_sccs = [c for c in sccs if len(c) > 1]

    # Bow-tie decomposition relative to largest SCC
    in_set: set[int] = set()
    out_set: set[int] = set()
    if largest_scc:
        rep = next(iter(largest_scc))
        ancestors = nx.ancestors(dg, rep)
        descendants = nx.descendants(dg, rep)
        in_set = ancestors - largest_scc
        out_set = descendants - largest_scc
    other_nodes = n - len(largest_scc) - len(in_set) - len(out_set)

    in_deg = np.asarray(G.sum(axis=1)).ravel()
    out_deg = np.asarray(G.sum(axis=0)).ravel()

    return {
        "num_nodes": int(n),
        "num_edges": int(e),
        "density": float(e / (n * n)) if n > 0 else 0.0,
        "num_wcc": len(wccs),
        "largest_wcc_size": len(wccs[0]) if wccs else 0,
        "largest_wcc_pct": float(100.0 * len(wccs[0]) / n) if (wccs and n > 0) else 0.0,
        "num_scc": len(sccs),
        "num_nontrivial_scc": len(nontrivial_sccs),
        "largest_scc_size": len(largest_scc),
        "largest_scc_pct": float(100.0 * len(largest_scc) / n) if n > 0 else 0.0,
        "top_5_scc_sizes": [len(c) for c in sccs[:5]],
        "bow_tie": {
            "core_scc": len(largest_scc),
            "in_component": len(in_set),
            "out_component": len(out_set),
            "tendrils_and_disconnected": int(other_nodes),
        },
        "reciprocity": float(nx.overall_reciprocity(dg)) if e > 0 else 0.0,
        "dangling_nodes": int(np.sum(out_deg == 0)),
        "zero_indegree_nodes": int(np.sum(in_deg == 0)),
        "in_degree_stats": {
            "mean": float(np.mean(in_deg)) if n > 0 else 0.0,
            "median": float(np.median(in_deg)) if n > 0 else 0.0,
            "p90": float(np.percentile(in_deg, 90)) if n > 0 else 0.0,
            "max": int(np.max(in_deg)) if n > 0 else 0,
        },
        "out_degree_stats": {
            "mean": float(np.mean(out_deg)) if n > 0 else 0.0,
            "median": float(np.median(out_deg)) if n > 0 else 0.0,
            "p90": float(np.percentile(out_deg, 90)) if n > 0 else 0.0,
            "max": int(np.max(out_deg)) if n > 0 else 0,
        },
    }


def detect_communities(
    G: sparse.spmatrix,
    nodes_df: pd.DataFrame,
    scores: np.ndarray,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run Louvain community detection on the undirected weighted projection of G."""
    n = G.shape[0]
    G_coo = G.tocoo()
    ug = nx.Graph()
    ug.add_nodes_from(range(n))
    for u, v in zip(G_coo.col.tolist(), G_coo.row.tolist()):
        if u == v:
            continue
        if ug.has_edge(u, v):
            ug[u][v]["weight"] += 1.0
        else:
            ug.add_edge(u, v, weight=1.0)

    communities = list(nx.algorithms.community.louvain_communities(ug, weight="weight", seed=seed))
    # Sort communities by total PageRank descending
    communities.sort(key=lambda comm: float(np.sum(scores[list(comm)])), reverse=True)

    modularity = float(nx.algorithms.community.modularity(ug, communities, weight="weight")) if ug.number_of_edges() > 0 else 0.0

    labels = np.zeros(n, dtype=np.int64)
    comm_summaries: list[dict[str, Any]] = []
    for cid, members in enumerate(communities):
        member_list = sorted(members)
        labels[member_list] = cid
        sub = nodes_df.iloc[member_list]
        pr_sub = scores[member_list]
        top_local = int(member_list[int(np.argmax(pr_sub))])
        dom_vc = sub["domain"].value_counts()
        cat_vc = sub["org_category"].value_counts()
        unit_vc = sub["org_unit"].value_counts()
        comm_summaries.append(
            {
                "community_id": cid,
                "size": len(member_list),
                "total_pagerank": float(np.sum(pr_sub)),
                "total_pagerank_pct": float(100.0 * np.sum(pr_sub)),
                "mean_pagerank": float(np.mean(pr_sub)),
                "dominant_domain": str(dom_vc.index[0]) if len(dom_vc) > 0 else "",
                "dominant_domain_share": float(dom_vc.iloc[0] / len(member_list)) if len(dom_vc) > 0 else 0.0,
                "dominant_category": str(cat_vc.index[0]) if len(cat_vc) > 0 else "",
                "dominant_org_unit": str(unit_vc.index[0]) if len(unit_vc) > 0 else "",
                "top_page_url": str(nodes_df.at[top_local, "url"]),
                "top_page_title": str(nodes_df.at[top_local, "title"]),
                "top_page_pr": float(scores[top_local]),
            }
        )

    info = {
        "algorithm": "Louvain (undirected weighted projection)",
        "num_communities": len(communities),
        "modularity": modularity,
        "communities": comm_summaries,
    }
    return labels, info


def aggregate_by_group(
    nodes_df: pd.DataFrame, scores: np.ndarray, group_col: str
) -> pd.DataFrame:
    """Aggregate PageRank and degree metrics by domain, org_unit, or org_category."""
    df = nodes_df.copy()
    df["_pr"] = scores
    total_pages = len(df)

    rows: list[dict[str, Any]] = []
    for key, grp in df.groupby(group_col, dropna=False):
        idx_max = grp["_pr"].idxmax()
        rows.append(
            {
                group_col: str(key),
                "page_count": int(len(grp)),
                "page_share_pct": float(100.0 * len(grp) / total_pages) if total_pages > 0 else 0.0,
                "total_pagerank": float(grp["_pr"].sum()),
                "total_pagerank_pct": float(100.0 * grp["_pr"].sum()),
                "mean_pagerank": float(grp["_pr"].mean()),
                "median_pagerank": float(grp["_pr"].median()),
                "max_pagerank": float(grp["_pr"].max()),
                "total_in_degree": int(grp["in_degree"].sum()),
                "mean_in_degree": float(grp["in_degree"].mean()),
                "top_url": str(grp.loc[idx_max, "url"]),
                "top_title": str(grp.loc[idx_max, "title"]),
            }
        )
    out_df = pd.DataFrame(rows).sort_values("total_pagerank", ascending=False).reset_index(drop=True)
    return out_df


def compare_template_vs_content_graph(
    G_full: sparse.spmatrix,
    G_content: sparse.spmatrix | None,
    nodes_df: pd.DataFrame,
    p: float = 0.85,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Compare full hyperlink graph against navigation/header/footer-excluded content graph."""
    if G_content is None:
        return {"available": False}

    res_full = pagerank_sparse_power(G_full, p=p, tol=tol, track_history=False)
    res_content = pagerank_sparse_power(G_content, p=p, tol=tol, track_history=False)

    pr_full = res_full.scores
    pr_cont = res_content.scores
    rank_full = stats.rankdata(-pr_full, method="min")
    rank_cont = stats.rankdata(-pr_cont, method="min")

    pearson_r, pearson_p = stats.pearsonr(pr_full, pr_cont)
    spearman_r, spearman_p = stats.spearmanr(pr_full, pr_cont)

    top20_full = set(np.argsort(-pr_full)[:20].tolist())
    top20_cont = set(np.argsort(-pr_cont)[:20].tolist())
    top20_jaccard = len(top20_full & top20_cont) / max(len(top20_full | top20_cont), 1)

    top50_full = set(np.argsort(-pr_full)[:50].tolist())
    top50_cont = set(np.argsort(-pr_cont)[:50].tolist())
    top50_jaccard = len(top50_full & top50_cont) / max(len(top50_full | top50_cont), 1)

    # Identify pages whose PageRank drops most (template-inflated) vs gains most (content-central)
    delta_pr = pr_cont - pr_full
    rank_shift = rank_full - rank_cont  # positive = improved rank in content-only graph

    def _row_dict(idx: int) -> dict[str, Any]:
        return {
            "page_id": int(idx),
            "url": str(nodes_df.at[idx, "url"]),
            "title": str(nodes_df.at[idx, "title"]),
            "org_unit": str(nodes_df.at[idx, "org_unit"]),
            "pr_full": float(pr_full[idx]),
            "pr_content": float(pr_cont[idx]),
            "pr_diff": float(delta_pr[idx]),
            "rank_full": int(rank_full[idx]),
            "rank_content": int(rank_cont[idx]),
            "rank_shift": int(rank_shift[idx]),
        }

    # Among top 50 full-graph pages, which drop most when nav links are stripped?
    top_full_indices = np.argsort(-pr_full)[:50]
    biggest_nav_inflated = sorted(top_full_indices.tolist(), key=lambda i: delta_pr[i])[:10]
    top_cont_indices = np.argsort(-pr_cont)[:50]
    biggest_content_gainers = sorted(top_cont_indices.tolist(), key=lambda i: -delta_pr[i])[:10]

    return {
        "available": True,
        "full_edges": int(G_full.nnz),
        "content_edges": int(G_content.nnz),
        "nav_only_edges_removed": int(G_full.nnz - G_content.nnz),
        "nav_only_edge_pct": float(100.0 * (G_full.nnz - G_content.nnz) / max(G_full.nnz, 1)),
        "full_dangling_nodes": int(np.sum(np.asarray(G_full.sum(axis=0)).ravel() == 0)),
        "content_dangling_nodes": int(np.sum(np.asarray(G_content.sum(axis=0)).ravel() == 0)),
        "pearson_r": float(pearson_r),
        "pearson_p": float(pearson_p),
        "spearman_rho": float(spearman_r),
        "spearman_p": float(spearman_p),
        "l1_distance": float(np.linalg.norm(pr_full - pr_cont, ord=1)),
        "top20_overlap": len(top20_full & top20_cont),
        "top20_jaccard": float(top20_jaccard),
        "top50_overlap": len(top50_full & top50_cont),
        "top50_jaccard": float(top50_jaccard),
        "top_10_full": [_row_dict(i) for i in np.argsort(-pr_full)[:10]],
        "top_10_content": [_row_dict(i) for i in np.argsort(-pr_cont)[:10]],
        "most_template_inflated": [_row_dict(i) for i in biggest_nav_inflated],
        "biggest_content_gainers": [_row_dict(i) for i in biggest_content_gainers],
    }
