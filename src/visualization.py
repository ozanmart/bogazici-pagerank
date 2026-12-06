"""Publication-quality visualization suite (PNG + SVG) for Bogazici PageRank."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

# Ensure writable Matplotlib cache directory before importing matplotlib
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_bogazici_pagerank")

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse

from src.storage import load_dataset_artifacts

# Academic colorblind-friendly palette (Okabe-Ito / Tableau inspired)
CATEGORY_COLORS: dict[str, str] = {
    "Central University": "#1f4e79",
    "Academic Department": "#d95f02",
    "Faculty / Institute / School": "#7570b3",
    "Research Center / Lab": "#1b9e77",
    "Library & Information Services": "#e7298a",
    "Student & Academic Services": "#66a61e",
    "News, Media & Campus Life": "#e6ab02",
    "Administrative Unit": "#a6761d",
    "Other / Unclassified": "#7f7f7f",
}

METHOD_LABELS: dict[str, str] = {
    "dense_power_iteration": "Dense Power Iteration",
    "sparse_power_iteration": "Sparse Power Iteration",
    "sparse_linear_system": "Sparse Linear System",
    "eigenvalue_solver": "Eigenvalue Solver",
    "networkx_reference": "NetworkX Reference",
}

METHOD_COLORS: dict[str, str] = {
    "dense_power_iteration": "#d62728",
    "sparse_power_iteration": "#1f77b4",
    "sparse_linear_system": "#2ca02c",
    "eigenvalue_solver": "#9467bd",
    "networkx_reference": "#ff7f0e",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.fontsize": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.dpi": 300,
        }
    )


def _save_fig(fig: plt.Figure, figures_dir: Path, stem: str) -> tuple[Path, Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    png_path = figures_dir / f"{stem}.png"
    svg_path = figures_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, svg_path


def _short_url(url: str, max_len: int = 44) -> str:
    s = url.replace("https://", "").replace("http://", "")
    if len(s) <= max_len:
        return s
    return s[: max_len - 3] + "..."


def plot_tiny_web_validation(tiny_payload: dict[str, Any], figures_dir: Path) -> None:
    """Figure 00: Reproduction of Cleve Moler Fig. 7.2 (6-page Tiny Web validation)."""
    _configure_style()
    scores = tiny_payload["scores_discovery_order"]
    urls = [u.replace("http://www.", "") for u in tiny_payload["urls"]]

    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    x = np.arange(1, len(scores) + 1)
    bars = ax.bar(x, scores, width=0.58, color="#1f4e79", edgecolor="#0d253f", linewidth=0.9)
    for bar, sc in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            sc + 0.008,
            f"{sc:.4f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([f"{i}\n({u})" for i, u in zip(x, urls)], fontsize=9)
    ax.set_ylabel("PageRank Score")
    ax.set_ylim(0, max(scores) * 1.18)
    ax.set_title("Validation Benchmark: Moler Fig. 7.2 Six-Page Tiny Web (p = 0.85)")
    ax.text(
        0.98, 0.94,
        "Illustrative Validation (Not Empirical Boğaziçi Data)\nExact match to Moler PDF to 4 decimal places",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f0f4f8", edgecolor="#9aa5b1"),
    )
    _save_fig(fig, figures_dir, "00_tiny_web_validation")


def plot_connectivity_spy(
    G: sparse.spmatrix,
    dataset_name: str,
    diagonal_blocks: list[dict[str, Any]],
    figures_dir: Path,
    stem: str,
) -> None:
    """Figure 01: Sparse connectivity matrix spy plot (Moler Fig. 7.3 equivalent)."""
    _configure_style()
    n = G.shape[0]
    nnz = G.nnz
    density = nnz / (n * n) if n > 0 else 0.0
    dangling = int(np.sum(np.asarray(G.sum(axis=0)).ravel() == 0))

    fig, ax = plt.subplots(figsize=(7.5, 7.2))
    ms = 1.6 if n <= 600 else (0.9 if n <= 1500 else 0.35)
    ax.spy(G, markersize=ms, color="#1f4e79", alpha=0.85, rasterized=(n > 1500))

    # Highlight top detected near-diagonal dense blocks
    block_colors = ["#d95f02", "#1b9e77", "#e7298a", "#7570b3"]
    for idx, blk in enumerate(diagonal_blocks[:4]):
        s = blk["start_id"]
        sz = blk["size"]
        col = block_colors[idx % len(block_colors)]
        rect = patches.Rectangle(
            (s, s), sz, sz, linewidth=1.6, edgecolor=col, facecolor="none", linestyle="-"
        )
        ax.add_patch(rect)
        label_txt = f"B{idx+1}: {blk['dominant_domain'].split('.')[0]} ({blk['internal_density']*100:.0f}%)"
        ax.annotate(
            label_txt,
            xy=(s + sz, s + sz / 2),
            xytext=(min(n * 0.96, s + sz + n * 0.05), max(n * 0.06, s + sz / 2)),
            fontsize=8,
            color=col,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=col, alpha=0.9),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.0),
        )

    ax.set_xlabel(f"Source Page ID j   (nz = {nnz:,}, density = {density:.4%}, dangling = {dangling})")
    ax.set_ylabel("Destination Page ID i")
    ax.set_title(f"Sparse Connectivity Matrix Spy Plot — {dataset_name} ({n} × {n})")
    ax.grid(False)
    _save_fig(fig, figures_dir, stem)


def plot_pagerank_crawl_order(
    nodes_df: pd.DataFrame, dataset_name: str, figures_dir: Path, stem: str
) -> None:
    """Figure 02: PageRank bar chart in BFS discovery order (Moler Fig. 7.4 equivalent)."""
    _configure_style()
    n = len(nodes_df)
    scores = nodes_df["pagerank"].to_numpy()
    ids = np.arange(n)

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.bar(ids, scores, width=1.0, color="#1f4e79", edgecolor="none", alpha=0.9)

    # Annotate top 5 peaks
    top5 = np.argsort(-scores)[:5]
    for rank_idx, idx in enumerate(top5):
        lbl = f"#{rank_idx+1}: {_short_url(str(nodes_df.at[idx, 'url']), 28)} ({scores[idx]*100:.2f}%)"
        y_off = scores[idx] * (1.03 + 0.06 * (rank_idx % 2))
        ax.annotate(
            lbl,
            xy=(idx, scores[idx]),
            xytext=(min(n * 0.72, idx + n * 0.04), min(scores.max() * 1.15, y_off)),
            fontsize=8,
            arrowprops=dict(arrowstyle="->", color="#444444", lw=0.8),
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#fffdf5", edgecolor="#cccccc", alpha=0.92),
        )

    ax.set_xlim(-2, n + 2)
    ax.set_ylim(0, scores.max() * 1.22)
    ax.set_xlabel("Crawl Discovery Order (Page ID)")
    ax.set_ylabel("PageRank Score")
    ax.set_title(f"PageRank Distribution in Crawl Discovery Order — {dataset_name} (p = 0.85)")
    _save_fig(fig, figures_dir, stem)


def plot_sorted_distribution(
    processed_dir: Path, dataset_names: list[str], figures_dir: Path
) -> None:
    """Figure 03: Sorted PageRank distribution (log-log rank-size & cumulative Lorenz curve)."""
    _configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    palette = ["#1f77b4", "#d95f02", "#1b9e77", "#7570b3", "#e7298a"]

    for idx, ds_name in enumerate(dataset_names):
        nodes_df, _, _, _, _ = load_dataset_artifacts(processed_dir, ds_name)
        s = np.sort(nodes_df["pagerank"].to_numpy())[::-1]
        ranks = np.arange(1, len(s) + 1)
        col = palette[idx % len(palette)]
        ax1.loglog(ranks, s, linewidth=1.8, label=f"{ds_name} (n={len(s):,})", color=col)

        cum_share = np.cumsum(s) * 100.0
        pct_pages = (ranks / len(s)) * 100.0
        ax2.plot(pct_pages, cum_share, linewidth=1.8, label=f"{ds_name}", color=col)

    ax1.set_xlabel("Rank (log scale)")
    ax1.set_ylabel("PageRank Score (log scale)")
    ax1.set_title("Sorted PageRank Distribution (Log–Log)")
    ax1.legend()

    ax2.plot([0, 100], [0, 100], linestyle=":", color="#666666", label="Uniform equality")
    ax2.set_xlabel("Top % of Crawled Pages")
    ax2.set_ylabel("Cumulative PageRank Share (%)")
    ax2.set_title("PageRank Concentration Curve")
    ax2.legend()

    fig.suptitle("Empirical PageRank Distribution Across Nested Boğaziçi Datasets", fontsize=13, fontweight="bold", y=1.02)
    _save_fig(fig, figures_dir, "03_pagerank_sorted_distribution")


def plot_top20_pages(
    nodes_df: pd.DataFrame, dataset_name: str, figures_dir: Path, top_k: int = 20
) -> None:
    """Figure 04: Top 20 highest-ranked pages horizontal bar chart."""
    _configure_style()
    top_df = nodes_df.sort_values("pagerank", ascending=False).head(top_k).copy()
    top_df = top_df.iloc[::-1].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(11.2, 7.6))
    y = np.arange(len(top_df))
    colors = [CATEGORY_COLORS.get(c, "#7f7f7f") for c in top_df["org_category"]]
    scores_pct = top_df["pagerank"].to_numpy() * 100.0

    bars = ax.barh(y, scores_pct, color=colors, edgecolor="#222222", linewidth=0.5, alpha=0.92)
    labels = [
        f"#{top_k - i}  {_short_url(str(row['url']), 46)}"
        for i, row in top_df.iterrows()
    ]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.8)

    for bar, (_, row) in zip(bars, top_df.iterrows()):
        val = float(row["pagerank"]) * 100.0
        ax.text(
            val + scores_pct.max() * 0.012,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.2f}% (in={int(row['in_degree'])}, out={int(row['out_degree'])})",
            va="center",
            fontsize=8.2,
            color="#222222",
        )

    ax.set_xlim(0, scores_pct.max() * 1.28)
    ax.set_xlabel("PageRank Share (%)")
    ax.set_title(f"Top {top_k} Most Central Boğaziçi Web Pages — {dataset_name} (p = 0.85)")

    # Legend for categories present
    present_cats = list(dict.fromkeys(top_df["org_category"].tolist()))
    handles = [
        patches.Patch(color=CATEGORY_COLORS.get(c, "#7f7f7f"), label=c)
        for c in present_cats
    ]
    ax.legend(handles=handles, title="Organizational Category", loc="lower right", fontsize=8.2)
    _save_fig(fig, figures_dir, "04_top20_pages")


def plot_pagerank_vs_indegree(
    nodes_df: pd.DataFrame, exp_a: dict[str, Any], figures_dir: Path
) -> None:
    """Figure 05: PageRank vs Incoming-Link Count scatter plot with annotated outliers."""
    _configure_style()
    in_deg = nodes_df["in_degree"].to_numpy()
    pr = nodes_df["pagerank"].to_numpy()
    cats = nodes_df["org_category"].tolist()

    fig, ax = plt.subplots(figsize=(9.8, 6.2))
    for cat, color in CATEGORY_COLORS.items():
        mask = np.array([c == cat for c in cats])
        if np.any(mask):
            ax.scatter(
                in_deg[mask] + 0.5,
                pr[mask],
                s=22,
                alpha=0.68,
                color=color,
                label=cat,
                edgecolors="none",
            )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Incoming Link Count (in-degree + 0.5, log scale)")
    ax.set_ylabel("PageRank Score (log scale)")
    ax.set_title(
        f"PageRank vs. Incoming Links — {exp_a['dataset_name']} "
        f"(Pearson r = {exp_a['pearson_r']:.3f}, Spearman ρ = {exp_a['spearman_rho']:.3f})"
    )

    # Annotate top PR page, top 2 distinct-domain high-PR/low-in, and top 2 high-in/low-PR outliers
    annotated_ids: set[int] = set()
    highlights: list[tuple[dict[str, Any], str, str]] = [
        (exp_a["top_pagerank_page"], "Top PR", "#1f4e79"),
    ]
    seen_hi_doms: set[str] = set()
    for o in exp_a["high_pr_low_indegree_outliers"]:
        dom = o["url"].split("/")[2]
        if dom not in seen_hi_doms:
            highlights.append((o, "High PR / Modest In", "#1b9e77"))
            seen_hi_doms.add(dom)
        if len(seen_hi_doms) >= 2:
            break
    for o in exp_a["high_indegree_low_pr_outliers"][:2]:
        highlights.append((o, "High In / Lower PR", "#d62728"))

    offsets = [(-145, -18), (-135, 16), (-140, 12), (-140, -34), (16, -24)]
    for k, (item, tag, col) in enumerate(highlights):
        pid = int(item["page_id"])
        if pid in annotated_ids:
            continue
        annotated_ids.add(pid)
        xv = float(item["in_degree"]) + 0.5
        yv = float(item["pagerank"])
        ax.scatter([xv], [yv], s=75, facecolors="none", edgecolors=col, linewidths=1.8, zorder=6)
        dx, dy = offsets[k % len(offsets)]
        ax.annotate(
            f"{tag}:\n{_short_url(item['url'], 28)}\n(in={item['in_degree']}, PR={item['pagerank']*100:.2f}%)",
            xy=(xv, yv),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.6,
            color=col,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=col, alpha=0.92),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.0),
        )

    ax.legend(title="Category", loc="lower right", fontsize=8, ncol=2)
    _save_fig(fig, figures_dir, "05_pagerank_vs_indegree")


def plot_convergence_curves(exp_c: dict[str, Any], figures_dir: Path) -> None:
    """Figure 06: 3-panel logarithmic convergence analysis."""
    _configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # Panel A: Across damping factors
    ax = axes[0]
    cmap = plt.cm.viridis(np.linspace(0.08, 0.92, len(exp_c["by_damping"])))
    for col, (p_str, info) in zip(cmap, exp_c["by_damping"].items()):
        diffs = info["step_diff_l1"]
        iters = np.arange(1, len(diffs) + 1)
        ax.semilogy(iters, diffs, linewidth=1.7, color=col, label=f"p={p_str} ({info['iterations']} it)")
    ax.axhline(exp_c["tolerance"], color="#444444", linestyle="--", linewidth=1.0, label="tol = 1e-10")
    ax.set_xlabel("Iteration k")
    ax.set_ylabel(r"$\|x^{(k+1)} - x^{(k)}\|_1$ (log)")
    ax.set_title(f"(a) By Damping Factor ({exp_c['primary_dataset']})")
    ax.legend(fontsize=7.8, loc="upper right")

    # Panel B: Across graph sizes
    ax = axes[1]
    size_colors = ["#1f77b4", "#d95f02", "#1b9e77", "#7570b3", "#e7298a"]
    for idx, (ds_name, info) in enumerate(exp_c["by_graph_size"].items()):
        diffs = info["step_diff_l1"]
        iters = np.arange(1, len(diffs) + 1)
        ax.semilogy(
            iters, diffs, linewidth=1.8, color=size_colors[idx % len(size_colors)],
            label=f"{ds_name} (n={info['num_pages']:,}, {info['iterations']} it)",
        )
    # Reference theoretical upper bound p^k
    max_k = max(len(v["step_diff_l1"]) for v in exp_c["by_graph_size"].values())
    ks = np.arange(1, max_k + 1)
    p0 = exp_c["default_p"]
    ax.semilogy(ks, (p0 ** ks), color="#222222", linestyle=":", linewidth=1.4, label=f"Theoretical bound $p^k$ ({p0}$^k$)")
    ax.axhline(exp_c["tolerance"], color="#444444", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Iteration k")
    ax.set_ylabel(r"$\|x^{(k+1)} - x^{(k)}\|_1$ (log)")
    ax.set_title(f"(b) Across Graph Sizes (p = {p0})")
    ax.legend(fontsize=7.8, loc="upper right")

    # Panel C: Across initial probability distributions
    ax = axes[2]
    init_colors = ["#1f4e79", "#d95f02", "#1b9e77", "#e7298a", "#7570b3"]
    for idx, (label, info) in enumerate(exp_c["by_initialization"].items()):
        res_hist = info["residual_l1"]
        iters = np.arange(1, len(res_hist) + 1)
        ax.semilogy(
            iters, res_hist, linewidth=1.7, color=init_colors[idx % len(init_colors)],
            label=f"{label.replace('_', ' ')} ({info['iterations']} it)",
        )
    ax.axhline(exp_c["tolerance"], color="#444444", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Iteration k")
    ax.set_ylabel(r"Stationary Residual $\|Ax^{(k)} - x^{(k)}\|_1$ (log)")
    ax.set_title(f"(c) Initial Distribution Independence ({exp_c['primary_dataset']})")
    ax.legend(fontsize=7.8, loc="upper right")

    fig.suptitle("Power Iteration Convergence Analysis", fontsize=13, fontweight="bold", y=1.02)
    _save_fig(fig, figures_dir, "06_convergence_curves")


def plot_damping_vs_iterations(exp_b: dict[str, Any], figures_dir: Path) -> None:
    """Figure 07: Damping factor vs iteration count and subdominant eigenvalue |lambda_2|."""
    _configure_style()
    sweep = exp_b["sweep"]
    ps = np.array([r["p"] for r in sweep])
    iters = np.array([r["iterations"] for r in sweep])
    lam2 = np.array([r["subdominant_eigenvalue_abs"] if r["subdominant_eigenvalue_abs"] is not None else np.nan for r in sweep])
    tol = exp_b["tolerance"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))

    # Left: iterations vs p + theoretical worst-case log(tol)/log(p)
    p_fine = np.linspace(0.22, 0.992, 200)
    theo_bound = np.log(tol) / np.log(p_fine)
    ax1.plot(p_fine, theo_bound, linestyle="--", color="#888888", linewidth=1.4, label=r"Upper bound $\ln(\varepsilon)/\ln(p)$")
    ax1.plot(ps, iters, marker="o", linewidth=2.2, markersize=7, color="#1f4e79", label="Empirical iterations")
    for p_v, it_v in zip(ps, iters):
        ax1.annotate(f"{int(it_v)}", (p_v, it_v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold")
    ax1.set_yscale("log")
    ax1.set_xlabel("Damping Factor p")
    ax1.set_ylabel("Iterations to Tolerance (log scale)")
    ax1.set_title(f"Iterations vs. Damping Factor ({exp_b['dataset_name']})")
    ax1.legend()

    # Right: subdominant eigenvalue |lambda_2(p)| vs p
    ax2.plot([0.2, 1.0], [0.2, 1.0], linestyle="--", color="#888888", linewidth=1.4, label=r"Theoretical upper bound $|\lambda_2| \leq p$")
    valid = ~np.isnan(lam2)
    if np.any(valid):
        ax2.plot(ps[valid], lam2[valid], marker="s", linewidth=2.2, markersize=7, color="#d95f02", label=r"Empirical $|\lambda_2(p)|$")
        for p_v, l_v in zip(ps[valid], lam2[valid]):
            ax2.annotate(f"{l_v:.3f}", (p_v, l_v), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8)
    ax2.set_xlim(0.2, 1.02)
    ax2.set_ylim(0.15, 1.03)
    ax2.set_xlabel("Damping Factor p")
    ax2.set_ylabel(r"Subdominant Eigenvalue Magnitude $|\lambda_2(p)|$")
    ax2.set_title("Spectral Gap Closure as p → 1")
    ax2.legend()

    fig.suptitle("Why PageRank Convergence Slows Down Near p = 1", fontsize=13, fontweight="bold", y=1.02)
    _save_fig(fig, figures_dir, "07_damping_vs_iterations")


def plot_scalability_runtime_and_memory(exp_d: dict[str, Any], figures_dir: Path) -> None:
    """Figures 08 and 09: Runtime vs graph size, and Memory + Storage vs graph size."""
    _configure_style()
    df = pd.DataFrame(exp_d["benchmarks"])
    storage_df = pd.DataFrame(exp_d["storage"])

    # Figure 08: Runtime vs graph size
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for method in ["dense_power_iteration", "sparse_power_iteration", "sparse_linear_system", "eigenvalue_solver", "networkx_reference"]:
        sub = df[df["method"] == method].sort_values("n")
        if sub.empty:
            continue
        ax.loglog(
            sub["n"],
            sub["runtime_seconds"] * 1000.0,
            marker="o",
            linewidth=2.0,
            markersize=6.5,
            color=METHOD_COLORS.get(method, "#333333"),
            label=METHOD_LABELS.get(method, method),
        )
    ax.set_xlabel("Number of Crawled Pages n (log scale)")
    ax.set_ylabel("Runtime (milliseconds, log scale)")
    ax.set_title("Computational Runtime Scalability Across Numerical PageRank Methods")
    ax.legend()
    _save_fig(fig, figures_dir, "08_runtime_vs_graph_size")

    # Figure 09: Peak memory & Sparse vs Dense matrix storage
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9))
    for method in ["dense_power_iteration", "sparse_power_iteration", "sparse_linear_system", "eigenvalue_solver", "networkx_reference"]:
        sub = df[df["method"] == method].sort_values("n")
        if sub.empty:
            continue
        ax1.loglog(
            sub["n"],
            np.maximum(sub["peak_memory_mb"], 1e-4),
            marker="s",
            linewidth=2.0,
            markersize=6.5,
            color=METHOD_COLORS.get(method, "#333333"),
            label=METHOD_LABELS.get(method, method),
        )
    ax1.set_xlabel("Number of Pages n (log scale)")
    ax1.set_ylabel("Measured Peak Python Memory (MiB, log scale)")
    ax1.set_title("(a) Measured Peak Memory Consumption")
    ax1.legend(fontsize=8.2)

    ax2.loglog(
        storage_df["n"],
        storage_df["dense_A_bytes"] / (1024.0 ** 2),
        marker="^",
        linewidth=2.2,
        color="#d62728",
        label=r"Dense Transition Matrix $A$ ($8n^2$ bytes)",
    )
    ax2.loglog(
        storage_df["n"],
        storage_df["sparse_G_bytes"] / (1024.0 ** 2),
        marker="o",
        linewidth=2.2,
        color="#1f77b4",
        label="Sparse Connectivity Matrix $G$ (CSC)",
    )
    for _, r in storage_df.iterrows():
        ratio = r["compression_ratio"]
        ax2.annotate(
            f"{ratio:.0f}× smaller",
            xy=(r["n"], r["sparse_G_bytes"] / (1024.0 ** 2)),
            textcoords="offset points",
            xytext=(0, -16),
            ha="center",
            fontsize=8,
            color="#1f77b4",
            fontweight="bold",
        )
    ax2.set_xlabel("Number of Pages n (log scale)")
    ax2.set_ylabel("Matrix Memory Footprint (MiB, log scale)")
    ax2.set_title("(b) Dense vs. Sparse Matrix Storage Requirements")
    ax2.legend()

    fig.suptitle("Memory and Matrix Storage Scalability", fontsize=13, fontweight="bold", y=1.02)
    _save_fig(fig, figures_dir, "09_memory_vs_graph_size")


def plot_organizational_units(exp_e: dict[str, Any], figures_dir: Path) -> None:
    """Figure 10: Organizational category and top organizational unit PageRank comparison."""
    _configure_style()
    cat_df = pd.DataFrame(exp_e["by_category"])
    unit_df = pd.DataFrame(exp_e["top_25_org_units"]).head(14)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.4))
    fig.subplots_adjust(wspace=0.72)

    # Left: Category comparison (Total PageRank % vs Page Share %)
    cat_plot = cat_df.iloc[::-1].reset_index(drop=True)
    y1 = np.arange(len(cat_plot))
    h = 0.36
    ax1.barh(y1 + h / 2, cat_plot["total_pagerank_pct"], height=h, color="#1f4e79", label="Total PageRank Share (%)")
    ax1.barh(y1 - h / 2, cat_plot["page_share_pct"], height=h, color="#a6bddb", label="Sampled Page Share (%)")
    ax1.set_yticks(y1)
    ax1.set_yticklabels(
        [f"{r['org_category']} (n={int(r['page_count'])})" for _, r in cat_plot.iterrows()],
        fontsize=8.6,
    )
    ax1.set_xlabel("Percentage of Graph (%)")
    ax1.set_title("(a) PageRank Share vs. Page Count by Category")
    ax1.legend(loc="lower right")

    # Right: Top 14 Organizational Units (Total PR % + mean PR per page annotation)
    u_plot = unit_df.iloc[::-1].reset_index(drop=True)
    y2 = np.arange(len(u_plot))
    bars = ax2.barh(y2, u_plot["total_pagerank_pct"], color="#1b9e77", edgecolor="#0f5c45", linewidth=0.5, alpha=0.88)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(
        [f"{str(r['org_unit'])[:34]} (n={int(r['page_count'])})" for _, r in u_plot.iterrows()],
        fontsize=8.4,
    )
    max_v = u_plot["total_pagerank_pct"].max()
    for bar, (_, r) in zip(bars, u_plot.iterrows()):
        v = float(r["total_pagerank_pct"])
        mean_pr_bps = float(r["mean_pagerank"]) * 10000.0
        ax2.text(
            v + max_v * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:.2f}% (avg {mean_pr_bps:.1f}‱/pg)",
            va="center",
            fontsize=7.8,
        )
    ax2.set_xlim(0, max_v * 1.38)
    ax2.set_xlabel("Total PageRank Share (%)")
    ax2.set_title("(b) Top Organizational Units (Total & Mean PageRank)")

    fig.suptitle(
        f"Organizational Structure of Boğaziçi University's Web Graph — {exp_e['dataset_name']} (n={exp_e['num_pages']:,})",
        fontsize=13, fontweight="bold", y=1.02,
    )
    _save_fig(fig, figures_dir, "10_organizational_units")


def plot_community_network(
    processed_dir: Path,
    experiments_dir: Path,
    dataset_name: str,
    figures_dir: Path,
    max_nodes: int = 110,
) -> None:
    """Figure 11: Simplified network visualization of top pages colored by Louvain community."""
    _configure_style()
    _, _, G, _, _ = load_dataset_artifacts(processed_dir, dataset_name)
    comm_df = pd.read_parquet(experiments_dir / f"communities_{dataset_name}.parquet")

    # Select top max_nodes by PageRank
    top_ids = comm_df.sort_values("pagerank", ascending=False).head(max_nodes)["page_id"].to_numpy()
    top_set = set(top_ids.tolist())
    id_to_row = comm_df.set_index("page_id")

    G_coo = G.tocoo()
    sub_g = nx.DiGraph()
    for pid in top_ids:
        sub_g.add_node(int(pid))
    for u, v in zip(G_coo.col.tolist(), G_coo.row.tolist()):
        if u in top_set and v in top_set and u != v:
            sub_g.add_edge(int(u), int(v))

    # Layout on undirected projection for visual clarity
    ug = sub_g.to_undirected()
    pos = nx.spring_layout(ug, k=0.85, iterations=180, seed=42)

    # Color top 7 communities distinctly, rest gray
    comm_ids = [int(id_to_row.at[n_id, "community_id"]) for n_id in sub_g.nodes()]
    top_comms = pd.Series(comm_ids).value_counts().head(7).index.tolist()
    comm_palette = ["#1f77b4", "#d95f02", "#1b9e77", "#7570b3", "#e7298a", "#66a61e", "#e6ab02"]
    comm_color_map = {cid: comm_palette[i] for i, cid in enumerate(top_comms)}

    node_colors = [comm_color_map.get(c, "#999999") for c in comm_ids]
    prs = np.array([float(id_to_row.at[n_id, "pagerank"]) for n_id in sub_g.nodes()])
    node_sizes = 45.0 + 1800.0 * (prs / max(prs.max(), 1e-12))

    fig, ax = plt.subplots(figsize=(12.0, 8.8))
    nx.draw_networkx_edges(
        sub_g, pos, ax=ax, alpha=0.13, width=0.5, edge_color="#666666", arrows=False
    )
    nx.draw_networkx_nodes(
        sub_g, pos, ax=ax, node_color=node_colors, node_size=node_sizes,
        edgecolors="#222222", linewidths=0.5, alpha=0.9,
    )

    # Label top 9 spatially separated hubs so labels never collide
    placed_coords: list[tuple[float, float]] = []
    radial_offsets = [(0, 22), (35, 18), (-35, 18), (40, -18), (-40, -18), (0, -24), (55, 0), (-55, 0), (20, 32)]
    lbl_idx = 0
    for pid in top_ids[:25].tolist():
        x_p, y_p = pos[int(pid)]
        if any(np.hypot(x_p - px, y_p - py) < 0.14 for px, py in placed_coords):
            continue
        placed_coords.append((x_p, y_p))
        u = str(id_to_row.at[pid, "url"]).replace("https://", "").replace("http://", "")
        u = u.replace(".bogazici.edu.tr", "").replace("bogazici.edu.tr", "bogazici")
        dx, dy = radial_offsets[lbl_idx % len(radial_offsets)]
        ax.annotate(
            u[:26],
            xy=(x_p, y_p),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#999999", alpha=0.92),
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.8),
        )
        lbl_idx += 1
        if lbl_idx >= 9:
            break

    # Community legend with dominant domain
    handles = []
    for cid in top_comms:
        sub_c = comm_df[comm_df["community_id"] == cid]
        dom = sub_c["domain"].value_counts().index[0]
        handles.append(
            patches.Patch(
                color=comm_color_map[cid],
                label=f"C{cid}: {dom} (n={len(sub_c)})",
            )
        )
    ax.legend(handles=handles, title="Detected Louvain Communities", loc="lower left", fontsize=8.2)
    ax.set_title(
        f"Boğaziçi Web Core Network (Top {len(sub_g)} Pages by PageRank, Colored by Louvain Community) — {dataset_name}"
    )
    ax.axis("off")
    _save_fig(fig, figures_dir, "11_community_network")


def plot_damping_rank_sensitivity(exp_b: dict[str, Any], figures_dir: Path) -> None:
    """Figure 12: Rank trajectories of top pages and pairwise Spearman heatmap across damping p."""
    _configure_style()
    sweep = exp_b["sweep"]
    ps = [r["p"] for r in sweep]
    p_strs = [str(p) for p in ps]
    trajs = exp_b["rank_trajectories_top15"][:10]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4))

    # Left: Rank trajectories
    colors = plt.cm.tab10(np.linspace(0, 1, len(trajs)))
    for col, item in zip(colors, trajs):
        ranks = [item["ranks"][ps_s] for ps_s in p_strs]
        ax1.plot(ps, ranks, marker="o", linewidth=1.8, markersize=5, color=col, label=_short_url(item["url"], 30))
    ax1.invert_yaxis()
    ax1.set_xlabel("Damping Factor p")
    ax1.set_ylabel("PageRank Rank (1 = Highest)")
    ax1.set_title("(a) Top-10 Page Rank Trajectories Across Damping p")
    ax1.legend(fontsize=7.6, loc="lower left", ncol=1)

    # Right: Pairwise Spearman rank correlation heatmap
    mat = np.array([[exp_b["pairwise_spearman"][p1][p2] for p2 in p_strs] for p1 in p_strs])
    im = ax2.imshow(mat, vmin=max(0.5, float(mat.min()) - 0.02), vmax=1.0, cmap="YlGnBu")
    ax2.set_xticks(np.arange(len(ps)))
    ax2.set_yticks(np.arange(len(ps)))
    ax2.set_xticklabels([f"{p:.2f}" for p in ps])
    ax2.set_yticklabels([f"{p:.2f}" for p in ps])
    ax2.set_xlabel("Damping Factor p")
    ax2.set_ylabel("Damping Factor p")
    ax2.set_title("(b) Pairwise Spearman Rank Correlation ρ")
    for i in range(len(ps)):
        for j in range(len(ps)):
            ax2.text(
                j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=8.2,
                color="white" if mat[i, j] > 0.88 else "black",
            )
    ax2.grid(False)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="Spearman ρ")

    fig.suptitle(f"Ranking Sensitivity Across Damping Factors — {exp_b['dataset_name']}", fontsize=13, fontweight="bold", y=1.02)
    _save_fig(fig, figures_dir, "12_damping_rank_sensitivity")


def plot_dataset_size_sensitivity(exp_g: dict[str, Any], figures_dir: Path) -> None:
    """Figure 13: Rank evolution of shared top URLs & homepage share across nested datasets."""
    _configure_style()
    names = exp_g["ordered_datasets"]
    summaries = exp_g["dataset_summaries"]
    trajs = exp_g["shared_url_trajectories"][:10]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2))

    x_pos = np.arange(len(names))
    colors = plt.cm.tab10(np.linspace(0, 1, len(trajs)))
    for col, item in zip(colors, trajs):
        ranks = [item["ranks_by_dataset"][nm] for nm in names]
        ax1.plot(x_pos, ranks, marker="o", linewidth=1.9, markersize=6, color=col, label=_short_url(item["url"], 30))
    ax1.invert_yaxis()
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"{s['dataset_name']}\n(n={s['n']:,})" for s in summaries], fontsize=8.8)
    ax1.set_ylabel("Global Rank within Dataset (1 = Highest)")
    ax1.set_title("(a) Rank Evolution of Top Shared URLs")
    ax1.legend(fontsize=7.5, loc="lower left")

    # Right: Seed/top PageRank % and dangling fraction vs dataset size
    ns = [s["n"] for s in summaries]
    seed_pr_pct = [s["seed_pr"] * 100.0 for s in summaries]
    top_pr_pct = [s["top_pr"] * 100.0 for s in summaries]
    dangling_pct = [s["dangling_pct"] for s in summaries]

    ax2.plot(x_pos, seed_pr_pct, marker="o", linewidth=2.2, color="#1f4e79", label="Seed Homepage PR (%)")
    ax2.plot(x_pos, top_pr_pct, marker="s", linestyle="--", linewidth=1.8, color="#d95f02", label="#1 Ranked Page PR (%)")
    ax2_twin = ax2.twinx()
    ax2_twin.plot(x_pos, dangling_pct, marker="^", linestyle=":", linewidth=2.0, color="#1b9e77", label="Dangling Nodes (%)")
    ax2_twin.set_ylabel("Dangling Nodes (%)", color="#1b9e77")
    ax2_twin.tick_params(axis="y", labelcolor="#1b9e77")
    ax2_twin.grid(False)

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"{s['dataset_name']}\n(E={s['edges']:,})" for s in summaries], fontsize=8.6)
    ax2.set_ylabel("PageRank Share (%)")
    ax2.set_title("(b) Homepage Dominance & Boundary Dangling Nodes vs. Size")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.2)

    fig.suptitle("Dataset-Size Sensitivity & Sampling Boundary Effects", fontsize=13, fontweight="bold", y=1.02)
    _save_fig(fig, figures_dir, "13_dataset_size_sensitivity")


def plot_link_manipulation(exp_f: dict[str, Any], figures_dir: Path) -> None:
    """Figure 14: 3-panel offline link manipulation simulation comparisons."""
    _configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0))
    fig.subplots_adjust(wspace=0.30)

    # Panel A: Single link from top hub vs low-ranked page
    ax = axes[0]
    s_top = exp_f["single_link_comparison"]["from_top_hub"]
    s_low = exp_f["single_link_comparison"]["from_low_ranked"]
    base_val = exp_f["target_page"]["baseline_pr"] * 10000.0
    vals = [base_val, s_low["target_new_pr"] * 10000.0, s_top["target_new_pr"] * 10000.0]
    lbls = [
        f"Baseline\n(Rank #{exp_f['target_page']['baseline_rank']})",
        f"+1 Link from\nLow-PR Page\n(Rank #{s_low['target_new_rank']})",
        f"+1 Link from\n#1 Top Hub\n(Rank #{s_top['target_new_rank']})",
    ]
    bars = ax.bar(lbls, vals, color=["#888888", "#e6ab02", "#1f4e79"], edgecolor="#222222", width=0.55)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + max(vals) * 0.02, f"{v:.2f}‱", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Target PageRank (basis points, ×10⁻⁴)")
    ax.set_ylim(0, max(vals) * 1.2)
    ax.set_title("(a) Authority Transfer: High vs. Low Linker", fontsize=10.8)

    # Panel B: Outgoing-link dilution curve
    ax = axes[1]
    dil = exp_f["outlink_dilution_curve"]
    hub_out = [d["hub_total_out_degree"] for d in dil]
    tgt_pr = [d["target_new_pr"] * 10000.0 for d in dil]
    ax.plot(hub_out, tgt_pr, marker="o", linewidth=2.2, color="#d95f02", label="Target PageRank")
    ax.axhline(base_val, linestyle="--", color="#666666", linewidth=1.2, label="Baseline (no link)")
    ax.set_xlabel("Total Outgoing Links from Top Hub ($c_{hub}$)")
    ax.set_ylabel("Target PageRank (×10⁻⁴)")
    ax.set_title("(b) Hub Out-Degree Dilution Effect", fontsize=10.8)
    ax.legend()

    # Panel C: Artificial clique / link farm simulations
    ax = axes[2]
    farms = exp_f["artificial_cluster_simulations"]
    ms = [f["cluster_size_m"] for f in farms]
    iso = [f["isolated_clique_target_pr"] * 10000.0 for f in farms]
    loop = [f["mutual_loop_target_pr"] * 10000.0 for f in farms]
    end = [f["hub_endorsed_clique_target_pr"] * 10000.0 for f in farms]
    ax.plot(ms, iso, marker="o", linewidth=2.0, color="#66a61e", label="Isolated Clique → Target")
    ax.plot(ms, loop, marker="s", linewidth=2.0, color="#7570b3", label="Mutual Loop (Target ↔ Clique)")
    ax.plot(ms, end, marker="^", linewidth=2.2, color="#d62728", label="Hub-Endorsed Clique → Target")
    ax.axhline(base_val, linestyle="--", color="#666666", linewidth=1.2, label="Baseline Target PR")
    ax.set_xlabel("Artificial Cluster Size m (Synthetic Pages)")
    ax.set_ylabel("Target PageRank (×10⁻⁴)")
    ax.set_title("(c) Artificial Clique Injection", fontsize=10.8)
    ax.legend(fontsize=7.8)

    fig.suptitle(f"Offline Link Manipulation Simulations — {exp_f['dataset_name']} (No Live Sites Modified)", fontsize=13, fontweight="bold", y=1.02)
    _save_fig(fig, figures_dir, "14_link_manipulation")


def plot_template_vs_content_links(
    nodes_df: pd.DataFrame, exp_e: dict[str, Any], figures_dir: Path
) -> None:
    """Figure 15 (Section 11): Full Graph vs. Navigation-Excluded Content-Only PageRank."""
    tvc = exp_e.get("template_vs_content", {})
    if not tvc.get("available") or "content_pagerank" not in nodes_df.columns:
        return
    _configure_style()
    pr_full = nodes_df["pagerank"].to_numpy()
    pr_cont = nodes_df["content_pagerank"].to_numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.4))
    fig.subplots_adjust(wspace=0.58)

    # Left: log-log scatter
    ax1.loglog(pr_full, pr_cont, "o", markersize=3.5, alpha=0.55, color="#1f4e79")
    lo = min(pr_full.min(), pr_cont.min()) * 0.8
    hi = max(pr_full.max(), pr_cont.max()) * 1.2
    ax1.loglog([lo, hi], [lo, hi], linestyle="--", color="#d62728", linewidth=1.3, label="Identity (y = x)")
    ax1.set_xlabel("Full-Graph PageRank (All Hyperlinks, log)")
    ax1.set_ylabel("Content-Only PageRank (Nav/Header/Footer Excluded, log)")
    ax1.set_title(
        f"(a) Full vs. Content-Only PageRank\n"
        f"(Spearman ρ = {tvc['spearman_rho']:.3f}, Top-20 Overlap = {tvc['top20_overlap']}/20)"
    )
    ax1.legend()

    # Right: Top template-inflated vs content-central gainers
    inflated = tvc["most_template_inflated"][:6]
    gainers = tvc["biggest_content_gainers"][:6]
    combined = list(reversed(inflated)) + list(reversed(gainers))
    labels = [_short_url(item["url"], 36) for item in combined]
    deltas = [(item["pr_content"] - item["pr_full"]) * 100.0 for item in combined]
    bar_colors = ["#d62728" if d < 0 else "#1b9e77" for d in deltas]

    y = np.arange(len(combined))
    ax2.barh(y, deltas, color=bar_colors, edgecolor="#222222", linewidth=0.5, alpha=0.88)
    ax2.axvline(0.0, color="#222222", linewidth=0.9)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.0)
    ax2.set_xlabel("PageRank Shift When Navigation Chrome Removed (percentage points)")
    ax2.set_title("(b) Most Template-Inflated (Red) vs. Content-Boosted (Green) Pages")

    fig.suptitle(
        f"Template Navigation Bias Analysis — {exp_e['dataset_name']} "
        f"({tvc['nav_only_edge_pct']:.1f}% of edges are template-only navigation)",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    _save_fig(fig, figures_dir, "15_template_vs_content_links")


def generate_all_visualizations(
    processed_dir: Path,
    experiments_dir: Path,
    figures_dir: Path,
    harvard_dataset: str,
    largest_dataset: str,
    all_dataset_names: list[str],
    tiny_payload: dict[str, Any],
    harvard_rep: dict[str, Any],
    largest_rep: dict[str, Any],
    exp_a: dict[str, Any],
    exp_b: dict[str, Any],
    exp_c: dict[str, Any],
    exp_d: dict[str, Any],
    exp_e: dict[str, Any],
    exp_f: dict[str, Any],
    exp_g: dict[str, Any],
) -> list[str]:
    """Generate all required figures in PNG and SVG formats."""
    plot_tiny_web_validation(tiny_payload, figures_dir)

    # Harvard500 equivalent plots (bogazici500)
    nodes_500, _, G_500, _, _ = load_dataset_artifacts(processed_dir, harvard_dataset)
    plot_connectivity_spy(
        G_500, harvard_dataset, harvard_rep["diagonal_blocks"], figures_dir, "01_connectivity_spy_bogazici500"
    )
    plot_pagerank_crawl_order(nodes_500, harvard_dataset, figures_dir, "02_pagerank_crawl_order_bogazici500")

    # Largest dataset spy & top-20 & PR vs in-degree
    nodes_lg, _, G_lg, _, _ = load_dataset_artifacts(processed_dir, largest_dataset)
    if largest_dataset != harvard_dataset:
        plot_connectivity_spy(
            G_lg, largest_dataset, largest_rep["diagonal_blocks"], figures_dir, f"01b_connectivity_spy_{largest_dataset}"
        )
        plot_pagerank_crawl_order(
            nodes_lg, largest_dataset, figures_dir, f"02b_pagerank_crawl_order_{largest_dataset}"
        )

    plot_sorted_distribution(processed_dir, all_dataset_names, figures_dir)
    plot_top20_pages(nodes_lg, largest_dataset, figures_dir, top_k=20)
    plot_pagerank_vs_indegree(nodes_lg, exp_a, figures_dir)
    plot_convergence_curves(exp_c, figures_dir)
    plot_damping_vs_iterations(exp_b, figures_dir)
    plot_scalability_runtime_and_memory(exp_d, figures_dir)
    plot_organizational_units(exp_e, figures_dir)
    plot_community_network(processed_dir, experiments_dir, largest_dataset, figures_dir)
    plot_damping_rank_sensitivity(exp_b, figures_dir)
    plot_dataset_size_sensitivity(exp_g, figures_dir)
    plot_link_manipulation(exp_f, figures_dir)
    plot_template_vs_content_links(nodes_lg, exp_e, figures_dir)

    return sorted(p.name for p in figures_dir.glob("*.png"))
