"""Automated test suite for URL normalization, graph orientation, and numerical PageRank methods."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from src.graph_builder import build_connectivity_matrix
from src.numerical_methods import (
    build_dense_transition_matrix,
    compare_methods,
    compute_stationary_residual,
    pagerank_dense_power,
    pagerank_eigenvalue,
    pagerank_networkx,
    pagerank_sparse_linear_system,
    pagerank_sparse_power,
    run_all_methods,
    verify_column_stochastic,
)
from src.pagerank import (
    MOLER_TINY_EXPECTED,
    build_moler_disconnected_web,
    build_moler_tiny_web,
    validate_moler_tiny_web,
)
from src.url_utils import classify_organizational_unit, is_crawlable_url, normalize_url


class TestURLUtils:
    def test_relative_and_fragment_normalization(self) -> None:
        base = "https://bogazici.edu.tr/tr/akademik/"
        assert normalize_url("../../en/about#mission", base) == "https://bogazici.edu.tr/en/about"
        assert normalize_url("../duyurular", base) == "https://bogazici.edu.tr/tr/duyurular"
        assert normalize_url("https://BOGAZICI.EDU.TR:443/tr/", None) == "https://bogazici.edu.tr/tr"
        assert normalize_url("https://bogazici.edu.tr", None) == "https://bogazici.edu.tr/"

    def test_tracking_params_removed_and_query_sorted(self) -> None:
        raw = "https://cmpe.bogazici.edu.tr/courses?b=2&utm_source=twitter&a=1&fbclid=xyz#top"
        assert normalize_url(raw) == "https://cmpe.bogazici.edu.tr/courses?a=1&b=2"

    def test_non_http_schemes_rejected(self) -> None:
        assert normalize_url("mailto:info@bogazici.edu.tr") is None
        assert normalize_url("javascript:void(0)") is None
        assert normalize_url("tel:+902123595400") is None
        assert normalize_url("#section") is None

    def test_crawlable_filters(self) -> None:
        assert is_crawlable_url("https://cmpe.boun.edu.tr/people")[0] is True
        assert is_crawlable_url("https://bogazici.edu.tr/tr/duyurular")[0] is True
        assert is_crawlable_url("https://google.com/search")[0] is False
        assert is_crawlable_url("https://bogazici.edu.tr/files/brochure.pdf")[0] is False
        assert is_crawlable_url("https://bogazici.edu.tr/images/logo.png")[0] is False
        assert is_crawlable_url("https://bogazici.edu.tr/user/login")[0] is False
        assert is_crawlable_url("https://takvim.bogazici.edu.tr/2026/05/12")[0] is False
        assert is_crawlable_url("https://haberler.bogazici.edu.tr/news?page=15")[0] is False
        assert is_crawlable_url("https://bogazici.edu.tr/a/b/a/b/c")[0] is False

    def test_org_unit_classification(self) -> None:
        unit, cat = classify_organizational_unit("https://cmpe.bogazici.edu.tr/people")
        assert "CMPE" in unit
        assert cat == "Academic Department"
        unit2, cat2 = classify_organizational_unit("https://bogazici.edu.tr/tr")
        assert cat2 == "Central University"


class TestConnectivityMatrix:
    def test_orientation_and_duplicate_deduplication(self) -> None:
        # Page 0 links to Page 1 twice, Page 1 links to Page 2, self-loop 0 -> 0 ignored
        src = np.array([0, 0, 1, 0])
        tgt = np.array([1, 1, 2, 0])
        G = build_connectivity_matrix(3, src, tgt, remove_self_loops=True)
        dense = G.toarray()
        # G[i, j] = 1 means j -> i
        expected = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        )
        np.testing.assert_array_equal(dense, expected)
        # Column sums = out-degrees [1, 1, 0], row sums = in-degrees [0, 1, 1]
        np.testing.assert_array_equal(dense.sum(axis=0), [1.0, 1.0, 0.0])
        np.testing.assert_array_equal(dense.sum(axis=1), [0.0, 1.0, 1.0])


class TestNumericalPageRank:
    def test_moler_tiny_web_exact_reproduction(self) -> None:
        """Validate against Cleve Moler Ch. 7 Fig. 7.1 (6-node graph with dangling node rho)."""
        urls, G = build_moler_tiny_web()
        assert len(urls) == 6
        assert G.shape == (6, 6)
        assert G.nnz == 9

        # Check column sums match PDF page 6: c = [2, 2, 3, 1, 0, 1]
        c = np.asarray(G.sum(axis=0)).ravel()
        np.testing.assert_array_equal(c, [2.0, 2.0, 3.0, 1.0, 0.0, 1.0])

        # Verify column-stochastic property and smallest entry delta = 0.15/6 = 0.025
        stoch = verify_column_stochastic(G, p=0.85, dense_check=True)
        assert stoch["is_column_stochastic"] is True
        assert stoch["dense_max_col_sum_deviation"] < 1e-14
        assert abs(stoch["dense_min_entry"] - 0.025) < 1e-14

        # Check dangling column 4 (rho, 0-based index 4) has uniform 1/6 entries
        A = build_dense_transition_matrix(G, p=0.85)
        np.testing.assert_allclose(A[:, 4], np.full(6, 1.0 / 6.0), atol=1e-14)

        # Run all 5 numerical methods
        results = run_all_methods(G, p=0.85, tol=1e-12, dense_max_n=100, measure_memory=False)
        assert set(results.keys()) == {
            "dense_power_iteration",
            "sparse_power_iteration",
            "sparse_linear_system",
            "eigenvalue_solver",
            "networkx_reference",
        }

        ref = results["sparse_linear_system"].scores
        # Exact match to 4 decimal places published in Moler's PDF page 6
        np.testing.assert_allclose(np.round(ref, 4), MOLER_TINY_EXPECTED, atol=0.0)

        # Verify all methods agree closely, are nonnegative, sum to 1, and satisfy Ax = x
        for name, res in results.items():
            assert np.all(res.scores > 0.0), f"{name} produced non-positive score"
            assert abs(np.sum(res.scores) - 1.0) < 1e-12, f"{name} sum != 1"
            assert res.residual_l1 < 1e-10, f"{name} residual too large: {res.residual_l1}"
            assert np.linalg.norm(res.scores - ref, ord=1) < 1e-10, f"{name} disagrees with ref"

        # High-level validation helper
        payload = validate_moler_tiny_web()
        assert payload["matches_pdf_to_4dp"] is True

    def test_dangling_nodes_only_graph(self) -> None:
        """Graph with zero edges (all dangling nodes) must yield uniform distribution 1/n."""
        G = sparse.csc_matrix((5, 5), dtype=np.float64)
        stoch = verify_column_stochastic(G, p=0.85, dense_check=True)
        assert stoch["is_column_stochastic"] is True

        expected = np.full(5, 0.2)
        for fn in (
            pagerank_dense_power,
            pagerank_sparse_power,
            pagerank_sparse_linear_system,
            pagerank_eigenvalue,
            pagerank_networkx,
        ):
            res = fn(G, p=0.85)
            np.testing.assert_allclose(res.scores, expected, atol=1e-12)
            assert res.residual_l1 < 1e-12

    def test_known_analytical_two_node_dangling(self) -> None:
        """2-node graph 0 -> 1 (node 1 dangling).
        A = [[(1-p)/2, 1/2], [(1+p)/2, 1/2]] -> x0 = 1/(2+p), x1 = (1+p)/(2+p).
        """
        G = build_connectivity_matrix(2, np.array([0]), np.array([1]))
        p = 0.85
        expected = np.array([1.0 / (2.0 + p), (1.0 + p) / (2.0 + p)])
        res_sp = pagerank_sparse_power(G, p=p, tol=1e-13)
        res_lin = pagerank_sparse_linear_system(G, p=p)
        res_nx = pagerank_networkx(G, p=p, tol=1e-13)
        np.testing.assert_allclose(res_sp.scores, expected, atol=1e-11)
        np.testing.assert_allclose(res_lin.scores, expected, atol=1e-13)
        np.testing.assert_allclose(res_nx.scores, expected, atol=1e-11)

    def test_moler_disconnected_graph_fig75(self) -> None:
        """Exercise 7.6 / Fig. 7.5: two disjoint components still have unique PageRank for p < 1."""
        _, G = build_moler_disconnected_web()
        results = run_all_methods(G, p=0.85, tol=1e-12, dense_max_n=100, measure_memory=False)
        comps = compare_methods(results, reference_key="sparse_linear_system")
        for row in comps:
            assert row["diff_l1_vs_ref"] < 1e-10
            assert row["residual_l1"] < 1e-10
        # By symmetry in component 2 (rho <-> sigma), scores[4] == scores[5]
        x = results["sparse_linear_system"].scores
        assert abs(x[4] - x[5]) < 1e-13
        # Component 2 has 2/6 of nodes and no edges in/out, so total mass = 2/6 = 1/3
        assert abs((x[4] + x[5]) - (1.0 / 3.0)) < 1e-12

    def test_sparse_eigenvalue_matches_power_on_medium_random_graph(self) -> None:
        """Verify ARPACK matrix-free eigensolver agrees with sparse power & linear solver."""
        rng = np.random.default_rng(42)
        n = 80
        rows = rng.integers(0, n, size=320)
        cols = rng.integers(0, n, size=320)
        G = build_connectivity_matrix(n, cols, rows, remove_self_loops=True)

        res_pow = pagerank_sparse_power(G, p=0.85, tol=1e-12)
        res_lin = pagerank_sparse_linear_system(G, p=0.85)
        res_eig = pagerank_eigenvalue(G, p=0.85, tol=1e-12, force_sparse=True)
        res_nx = pagerank_networkx(G, p=0.85, tol=1e-12)

        assert np.linalg.norm(res_pow.scores - res_lin.scores, ord=1) < 1e-10
        assert np.linalg.norm(res_eig.scores - res_lin.scores, ord=1) < 1e-9
        assert np.linalg.norm(res_nx.scores - res_lin.scores, ord=1) < 1e-10
        assert compute_stationary_residual(G, res_eig.scores, p=0.85) < 1e-9
        assert res_eig.extra["submethod"] == "sparse_arpack_eigs"
        assert 0.0 <= res_eig.extra["subdominant_eigenvalue_abs"] <= 0.85 + 1e-6
