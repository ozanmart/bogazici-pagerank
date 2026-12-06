"""Integration tests for storage, graph construction, and graph analysis utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import sparse

from src.graph_analysis import (
    analyze_connectivity_and_components,
    compare_template_vs_content_graph,
    detect_communities,
    detect_diagonal_blocks,
)
from src.graph_builder import build_nested_datasets
from src.numerical_methods import pagerank_sparse_power
from src.storage import CrawlDatabase, load_dataset_artifacts


def test_nested_dataset_builder_and_analysis(tmp_path: Path) -> None:
    db_path = tmp_path / "test_crawl.sqlite"
    processed_dir = tmp_path / "processed"
    db = CrawlDatabase(db_path)

    urls = [
        "https://bogazici.edu.tr/tr",
        "https://cmpe.bogazici.edu.tr/",
        "https://cmpe.bogazici.edu.tr/people",
        "https://cmpe.bogazici.edu.tr/courses",
        "https://ee.bogazici.edu.tr/",
        "https://library.bogazici.edu.tr/",
    ]
    # Insert 6 synthetic pages with full links + nav/content distinction
    edges_spec = {
        0: [(1, 1, 1), (4, 1, 1), (5, 1, 0)],
        1: [(0, 1, 0), (2, 0, 1), (3, 0, 1)],
        2: [(1, 1, 1), (3, 0, 1)],
        3: [(1, 1, 1), (2, 0, 1)],
        4: [(0, 1, 0), (5, 0, 1)],
        5: [],  # dangling node
    }

    for idx, u in enumerate(urls):
        page_data = {
            "url": u,
            "requested_url": u,
            "canonical_url": u,
            "title": f"Page {idx}",
            "domain": u.split("/")[2],
            "root_domain": "bogazici.edu.tr",
            "subdomain": "root" if idx == 0 else u.split("/")[2].split(".")[0],
            "org_unit": "Unit",
            "org_category": "Central University" if idx == 0 else "Academic Department",
            "crawl_depth": 0 if idx == 0 else 1,
            "http_status": 200,
            "content_type": "text/html",
            "crawl_timestamp": "2026-12-06T00:00:00+00:00",
            "total_discovered_outlinks": len(edges_spec[idx]),
            "nav_outlinks_count": sum(1 for _, n, _ in edges_spec[idx] if n),
            "content_outlinks_count": sum(1 for _, _, c in edges_spec[idx] if c),
        }
        edge_rows = [(u, urls[t], is_nav, is_cont) for t, is_nav, is_cont in edges_spec[idx]]
        assert db.save_page_and_edges(page_data, edge_rows) is True

    db.commit()
    db.close()

    summaries = build_nested_datasets(db_path, processed_dir, target_sizes=[4, 6])
    assert "bogazici4" in summaries
    assert "bogazici6" in summaries
    assert summaries["bogazici4"]["num_pages"] == 4
    assert summaries["bogazici6"]["num_pages"] == 6
    assert summaries["bogazici6"]["num_dangling_nodes"] == 1

    nodes_df, edges_df, G, meta, G_content = load_dataset_artifacts(processed_dir, "bogazici6")
    assert G.shape == (6, 6)
    assert G_content is not None
    assert G_content.nnz < G.nnz  # nav-only links were removed

    pr_res = pagerank_sparse_power(G, p=0.85, tol=1e-12)
    conn = analyze_connectivity_and_components(G)
    assert conn["num_nodes"] == 6
    assert conn["dangling_nodes"] == 1
    assert conn["largest_wcc_size"] == 6

    labels, comm_info = detect_communities(G, nodes_df, pr_res.scores)
    assert len(labels) == 6
    assert comm_info["num_communities"] >= 1

    tvc = compare_template_vs_content_graph(G, G_content, nodes_df)
    assert tvc["available"] is True
    assert tvc["nav_only_edges_removed"] > 0

    # Diagonal block detection should run cleanly without crashing on small/medium graphs
    blocks = detect_diagonal_blocks(G, nodes_df)
    assert isinstance(blocks, list)
