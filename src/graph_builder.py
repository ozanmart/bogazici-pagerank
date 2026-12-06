"""Construct nested web graph datasets and sparse connectivity matrices from cached crawls."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from src.storage import CrawlDatabase, save_dataset_artifacts
from src.url_utils import classify_organizational_unit, extract_domain_info

logger = logging.getLogger(__name__)


def build_connectivity_matrix(
    num_nodes: int,
    source_indices: np.ndarray,
    target_indices: np.ndarray,
    remove_self_loops: bool = True,
) -> sparse.csc_matrix:
    """Build Cleve Moler's sparse connectivity matrix G (n x n).

    G[i, j] = 1 if page j links to page i, else 0.
    Duplicate links between the same (j -> i) pair are collapsed to 1.
    """
    src = np.asarray(source_indices, dtype=np.int64)
    tgt = np.asarray(target_indices, dtype=np.int64)

    if src.size == 0:
        return sparse.csc_matrix((num_nodes, num_nodes), dtype=np.float64)

    if remove_self_loops:
        mask = src != tgt
        src = src[mask]
        tgt = tgt[mask]

    if src.size == 0:
        return sparse.csc_matrix((num_nodes, num_nodes), dtype=np.float64)

    # Deduplicate (target=row i, source=col j) pairs
    pairs = np.unique(np.column_stack((tgt, src)), axis=0)
    rows = pairs[:, 0]
    cols = pairs[:, 1]
    data = np.ones(len(rows), dtype=np.float64)
    return sparse.csc_matrix((data, (rows, cols)), shape=(num_nodes, num_nodes), dtype=np.float64)


def build_nested_datasets(
    db_path: str | Path,
    processed_dir: str | Path,
    target_sizes: list[int],
    include_full_crawled: bool = True,
) -> dict[str, dict[str, Any]]:
    """Build nested datasets (e.g., bogazici100, bogazici500, ...) from one cached crawl.

    Reconstructs ALL known hyperlinks among the sampled pages (not just discovery tree edges),
    and builds both the full connectivity matrix G and the navigation-excluded content matrix.
    """
    db = CrawlDatabase(db_path)
    all_pages_df = db.load_pages_df()
    aliases = db.load_aliases()
    total_available = len(all_pages_df)

    if total_available == 0:
        db.close()
        raise RuntimeError(f"No crawled pages found in database: {db_path}")

    # Resolve nested dataset sizes based on actually crawled pages
    sizes_to_build: list[tuple[str, int]] = []
    for s in sorted(set(int(x) for x in target_sizes)):
        if total_available >= s:
            sizes_to_build.append((f"bogazici{s}", s))
        else:
            logger.warning(
                "Target dataset size %d exceeds crawled page count (%d); skipping exact bogazici%d.",
                s, total_available, s,
            )

    if include_full_crawled and all(n != total_available for _, n in sizes_to_build):
        sizes_to_build.append((f"bogazici{total_available}", total_available))

    if not sizes_to_build:
        sizes_to_build.append((f"bogazici{total_available}", total_available))

    # Load all edges once for fast nested slicing
    all_source_set = set(all_pages_df["url"].tolist())
    all_raw_edges = db.load_edges_for_sources(all_source_set)
    db.close()

    # Resolve alias chains (in case A -> B -> C)
    def resolve_url(u: str) -> str:
        seen = set()
        curr = u
        while curr in aliases and curr not in seen:
            seen.add(curr)
            curr = aliases[curr]
        return curr

    built_summaries: dict[str, dict[str, Any]] = {}

    for dataset_name, n in sizes_to_build:
        sub_pages = all_pages_df.iloc[:n].copy().reset_index(drop=True)
        sub_pages["page_id"] = np.arange(n, dtype=np.int64)

        # Refresh organizational classification from latest taxonomy rules
        org_pairs = [
            classify_organizational_unit(u, t)
            for u, t in zip(sub_pages["url"], sub_pages["title"])
        ]
        sub_pages["org_unit"] = [p[0] for p in org_pairs]
        sub_pages["org_category"] = [p[1] for p in org_pairs]

        # Ensure domain/root_domain/subdomain columns are clean
        dom_info = [extract_domain_info(u) for u in sub_pages["url"]]
        sub_pages["domain"] = [d[0] for d in dom_info]
        sub_pages["root_domain"] = [d[1] for d in dom_info]
        sub_pages["subdomain"] = [d[2] for d in dom_info]

        url_to_id = dict(zip(sub_pages["url"], sub_pages["page_id"]))

        # Reconstruct all hyperlinks among these n sampled pages
        edge_map: dict[tuple[int, int], list[int]] = {}  # (src_id, tgt_id) -> [is_nav, is_content]
        for src_u, tgt_u, is_nav, is_content in all_raw_edges:
            src_id = url_to_id.get(src_u)
            if src_id is None:
                continue
            resolved_tgt = resolve_url(tgt_u)
            tgt_id = url_to_id.get(resolved_tgt)
            if tgt_id is None or tgt_id == src_id:
                continue
            key = (src_id, tgt_id)
            prev = edge_map.get(key)
            if prev is None:
                edge_map[key] = [is_nav, is_content]
            else:
                prev[0] = max(prev[0], is_nav)
                prev[1] = max(prev[1], is_content)

        if edge_map:
            edge_records = [
                {
                    "source_id": s,
                    "target_id": t,
                    "source_url": sub_pages.at[s, "url"],
                    "target_url": sub_pages.at[t, "url"],
                    "is_nav": flags[0],
                    "is_content": flags[1],
                }
                for (s, t), flags in sorted(edge_map.items())
            ]
            edges_df = pd.DataFrame(edge_records)
            src_arr = edges_df["source_id"].to_numpy(dtype=np.int64)
            tgt_arr = edges_df["target_id"].to_numpy(dtype=np.int64)
            g_full = build_connectivity_matrix(n, src_arr, tgt_arr, remove_self_loops=True)

            content_edges = edges_df[edges_df["is_content"] == 1]
            g_content = build_connectivity_matrix(
                n,
                content_edges["source_id"].to_numpy(dtype=np.int64),
                content_edges["target_id"].to_numpy(dtype=np.int64),
                remove_self_loops=True,
            )
        else:
            edges_df = pd.DataFrame(
                columns=["source_id", "target_id", "source_url", "target_url", "is_nav", "is_content"]
            )
            g_full = sparse.csc_matrix((n, n), dtype=np.float64)
            g_content = sparse.csc_matrix((n, n), dtype=np.float64)

        # In-degree r_i = row sums of G, out-degree c_j = column sums of G
        in_deg = np.asarray(g_full.sum(axis=1)).ravel().astype(np.int64)
        out_deg = np.asarray(g_full.sum(axis=0)).ravel().astype(np.int64)
        content_in_deg = np.asarray(g_content.sum(axis=1)).ravel().astype(np.int64)
        content_out_deg = np.asarray(g_content.sum(axis=0)).ravel().astype(np.int64)

        sub_pages["in_degree"] = in_deg
        sub_pages["out_degree"] = out_deg
        sub_pages["content_in_degree"] = content_in_deg
        sub_pages["content_out_degree"] = content_out_deg
        sub_pages["pagerank"] = np.nan

        # Reorder columns cleanly
        cols = [
            "page_id",
            "discovery_order",
            "url",
            "requested_url",
            "canonical_url",
            "title",
            "domain",
            "root_domain",
            "subdomain",
            "org_unit",
            "org_category",
            "crawl_depth",
            "http_status",
            "crawl_timestamp",
            "in_degree",
            "out_degree",
            "total_discovered_outlinks",
            "content_in_degree",
            "content_out_degree",
            "pagerank",
        ]
        sub_pages = sub_pages[[c for c in cols if c in sub_pages.columns]]

        nnz = int(g_full.nnz)
        density = float(nnz / (n * n)) if n > 0 else 0.0
        dangling = int(np.sum(out_deg == 0))
        content_nnz = int(g_content.nnz)
        content_dangling = int(np.sum(content_out_deg == 0))

        metadata = {
            "dataset_name": dataset_name,
            "num_pages": n,
            "num_edges": nnz,
            "matrix_shape": [n, n],
            "density": density,
            "num_dangling_nodes": dangling,
            "dangling_fraction": float(dangling / n) if n > 0 else 0.0,
            "avg_out_degree": float(np.mean(out_deg)) if n > 0 else 0.0,
            "avg_in_degree": float(np.mean(in_deg)) if n > 0 else 0.0,
            "max_in_degree": int(np.max(in_deg)) if n > 0 else 0,
            "max_out_degree": int(np.max(out_deg)) if n > 0 else 0,
            "unique_domains": int(sub_pages["domain"].nunique()),
            "unique_org_units": int(sub_pages["org_unit"].nunique()),
            "content_only_edges": content_nnz,
            "content_only_dangling_nodes": content_dangling,
            "nav_only_edges": int(nnz - content_nnz),
            "nested_from_total_crawled": total_available,
        }

        save_dataset_artifacts(
            output_dir=processed_dir,
            dataset_name=dataset_name,
            nodes_df=sub_pages,
            edges_df=edges_df,
            matrix_g=g_full,
            metadata=metadata,
            content_matrix_g=g_content,
        )
        built_summaries[dataset_name] = metadata
        logger.info(
            "Built %s: n=%d, edges=%d, density=%.6f, dangling=%d, domains=%d (content-only edges=%d)",
            dataset_name, n, nnz, density, dangling, metadata["unique_domains"], content_nnz,
        )

    return built_summaries
