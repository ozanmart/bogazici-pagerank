# Boğaziçi PageRank — Web Graph Analysis Using Numerical Methods

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-12%20passed-brightgreen.svg)](tests/)
[![Dataset](https://img.shields.io/badge/real%20web%20graph-5%2C000%20pages%20%7C%20198%20domains-0A66C2.svg)](data/processed/bogazici5000/)

A complete, reproducible Python research project replicating and extending **Chapter 7 (*Google PageRank* / `harvard500`) of Cleve Moler's *Experiments with MATLAB*** on the live public web network of **Boğaziçi University** (`bogazici.edu.tr`, `boun.edu.tr`, and their subdomains).

> **Read the full research paper:** [`reports/bogazici_pagerank_report.md`](reports/bogazici_pagerank_report.md)

---

## Table of Contents

1. [What Is PageRank?](#what-is-pagerank)
2. [How We Collected the Data & Obtained These Results](#how-we-collected-the-data--obtained-these-results)
3. [Validation Against Cleve Moler's 6-Page Tiny Web](#validation-against-cleve-molers-6-page-tiny-web)
4. [Empirical Results & Visualizations](#empirical-results--visualizations)
   - [Harvard500 Replication on Boğaziçi](#1-harvard500-replication-connectivity-spy-plot--top-pages)
   - [PageRank vs. Incoming Links](#2-pagerank-vs-incoming-links-experiment-a)
   - [Damping Factor Sensitivity & Real-World Spider Traps](#3-damping-factor-sensitivity--real-world-spider-traps-experiments-b--c)
   - [Computational Scalability](#4-computational-scalability-experiment-d)
   - [Organizational Structure & Community Detection](#5-organizational-structure--community-detection-experiment-e)
   - [Offline Link Manipulation Simulations](#6-offline-link-manipulation-simulations-experiment-f)
   - [Template Navigation Bias](#7-template-navigation-bias-full-vs-content-only-graph)
5. [Repository Structure](#repository-structure)
6. [Installation & Reproducing All Results Offline](#installation--reproducing-all-results-offline)
7. [Methodological Limitations](#methodological-limitations)

---

## What Is PageRank?

**PageRank**, introduced by Larry Page and Sergey Brin, measures the structural importance of web pages using *only* the directed hyperlink graph—without reading page content or search queries.

### The Random Surfer Intuition

Imagine an infinitely dedicated surfer browsing the Web:
- At each step, with probability $p$ (typically $p = 0.85$, the **damping factor**), the surfer clicks a uniformly random outgoing hyperlink on the current page.
- With probability $1 - p = 0.15$, the surfer gets bored and **teleports** to a uniformly random page anywhere in the network.
- If the surfer reaches a **dangling node** (a dead-end page with no outgoing links), they teleport uniformly to a random page with probability $1$.

A page's **PageRank** is the long-run fraction of time this random surfer spends on it. Intuitively, **a page has high PageRank if other high-PageRank pages link to it—especially pages that do not dilute their endorsement across hundreds of outgoing links.**

### Linear Algebra & Markov Chain Formulation

Following Cleve Moler's exact notation, let $G \in \{0, 1\}^{n \times n}$ be the sparse **connectivity matrix** of $n$ web pages:

$$
G_{ij} = \begin{cases}
1, & \text{if page } j \text{ links to page } i \quad (i \neq j), \\
0, & \text{otherwise.}
\end{cases}
$$

Columns represent source pages ($j$) and rows represent destination pages ($i$). Let $c_j = \sum_{i=1}^n G_{ij}$ be the out-degree, $r_i = \sum_{j=1}^n G_{ij}$ be the in-degree, $D = \operatorname{diag}(d_{jj})$ where $d_{jj} = 1/c_j$ if $c_j > 0$ else $0$, and let $d \in \{0,1\}^n$ mark dangling nodes ($d_j = 1 \iff c_j = 0$). The column-stochastic **Google Markov transition matrix** $A$ is:

$$
A_{ij} = \begin{cases}
\dfrac{p G_{ij}}{c_j} + \dfrac{1-p}{n}, & c_j > 0, \\[8pt]
\dfrac{1}{n}, & c_j = 0,
\end{cases}
\qquad \Longleftrightarrow \qquad
A = p G D + \mathbf{1} z^T.
$$

Because $A$ is strictly positive ($A_{ij} \ge (1-p)/n > 0$) and column-stochastic ($\sum_i A_{ij} = 1$), the **Perron–Frobenius Theorem** guarantees that $\lambda_1 = 1$ is a unique simple dominant eigenvalue ($1 = \lambda_1 > |\lambda_2| \ge \dots \ge |\lambda_n|$) with a unique strictly positive stationary probability vector $x > 0$ satisfying:

$$
A x = x, \qquad \sum_{i=1}^{n} x_i = 1.
$$

Crucially, because $A$ is dense ($O(n^2)$ entries), practical numerical methods never form $A$ explicitly:
- **Sparse Power Iteration**: $x^{(k+1)} = p G D x^{(k)} + \dfrac{(1-p) + p\, d^T x^{(k)}}{n}\,\mathbf{1}$, costing $O(E + n)$ per step.
- **Moler's Sparse Linear System**: Since $\|p G D\|_1 \le p < 1$, $(I - p G D)$ is a nonsingular M-matrix; solving $(I - p G D) y = \mathbf{1}$ via sparse LU and normalizing $x = y / \sum_i y_i$ recovers the exact stationary distribution without forming $A$.

---

## How We Collected the Data & Obtained These Results

1. **Responsible Real-World Web Crawling (`src/crawler.py`)**:
   - Seeded strictly at `https://bogazici.edu.tr/`, restricted to `bogazici.edu.tr`, `boun.edu.tr`, and public subdomains.
   - Domain-interleaved Breadth-First Search (BFS) with initial-URL `robots.txt` checks (`16` disallowed URLs respected), per-domain rate limiting ($\le 2$ concurrent requests, $\ge 0.25\text{ s}$ delay), authentication/login/WAF skipping (`32` auth pages skipped), non-HTML MIME filtering, canonical URL deduplication (`1,025` duplicates collapsed), redirect resolution (`620` logged), and trap avoidance (infinite calendars, pagination, search queries).
   - Collected **5,000 real public HTML pages** across **198 unique domains** and **328,085 discovered hyperlinks** into a resumable SQLite cache.
   - Tagged every hyperlink as template navigation chrome (`<nav>`, `<header>`, `<footer>`, sidebars, mega-menus) vs. editorial body content to measure template inflation.

2. **Nested Offline Dataset Construction (`src/graph_builder.py`)**:
   - Built four nested datasets from the same crawl (`bogazici100` $\subset$ `bogazici500` $\subset$ `bogazici1000` $\subset$ `bogazici5000`), reconstructing **all** known hyperlinks between sampled pages (not just BFS discovery tree edges):

| Dataset | Pages ($n$) | Directed Edges ($E$) | Density ($E/n^2$) | Dangling Nodes | Domains | Top Page (`p = 0.85`) | Max $L_1$ Diff vs. NetworkX |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| `bogazici100` | 100 | 6,795 | 67.95% | 3 (3.0%) | 25 | `bogazici.edu.tr/tr` (5.44%) | `1.01e-11` |
| `bogazici500` | 500 | 31,725 | 12.69% | 15 (3.0%) | 94 | `bogazici.edu.tr/tr` (4.23%) | `1.66e-10` |
| `bogazici1000` | 1,000 | 71,989 | 7.20% | 26 (2.6%) | 107 | `bogazici.edu.tr/tr` (2.73%) | `3.40e-10` |
| `bogazici5000` | 5,000 | 283,318 | 1.13% | 40 (0.8%) | 198 | `bogazici.edu.tr/tr` (1.79%) | `8.89e-11` |

3. **Five Independent Numerical Implementations (`src/numerical_methods.py`)**:
   - **Method 1**: Conventional Dense Power Iteration ($n \le 1,500$)
   - **Method 2**: Sparse Power Iteration (main scalable solver)
   - **Method 3**: Moler's Sparse Linear System $(I - pGD)y = \mathbf{1}$ via SciPy SuperLU `spsolve`
   - **Method 4**: Eigenvalue Solver (dense `scipy.linalg.eig` for small graphs; matrix-free ARPACK `LinearOperator` + `eigs` for large graphs, extracting both $\lambda_1 = 1$ and $|\lambda_2|$)
   - **Method 5**: Independent `networkx.pagerank` reference validation

---

## Validation Against Cleve Moler's 6-Page Tiny Web

Before analyzing Boğaziçi data, all five methods were verified against Cleve Moler's 6-page example (Chapter 7, Figures 7.1 & 7.2), matching published 4-decimal scores with **0.0000 discrepancy** (`alpha=0.3210`, `sigma=0.2007`, `beta=0.1705`, `delta=0.1368`, `gamma=0.1066`, `rho=0.0643` [dangling]) and cross-method agreement $\|x - x_{\text{ref}}\|_1 \le 3.61 \times 10^{-13}$.

![Moler Tiny Web Validation](results/figures/00_tiny_web_validation.png)

---

## Empirical Results & Visualizations

### 1. Harvard500 Replication: Connectivity Spy Plot & Top Pages

Like Moler's `harvard500`, `bogazici500` exhibits dense near-diagonal organizational blocks (e.g. main portal core `63.1%` internal density, `mezun.bogazici.edu.tr` alumni cluster `25.5%`, student portal cluster `32.1%`). However, unlike 2003 Harvard's sparse `1.05%` matrix, Boğaziçi's modern shared CMS templates create dense global horizontal/vertical bands (`12.69%` density in `bogazici500`), while the measured homepage shares are Harvard's **8.43%** to **4.23%** (`bogazici500`) and **1.79%** (`bogazici5000`).

<p align="center">
  <img src="results/figures/01_connectivity_spy_bogazici500.png" width="48%" alt="Connectivity Matrix Spy Plot (bogazici500)" />
  <img src="results/figures/02_pagerank_crawl_order_bogazici500.png" width="48%" alt="PageRank in Discovery Order (bogazici500)" />
</p>

![Top 20 Most Central Boğaziçi Web Pages](results/figures/04_top20_pages.png)

### 2. PageRank vs. Incoming Links (Experiment A)

PageRank and raw in-degree correlate strongly (**Pearson $r = 0.9062$**, **Spearman $\rho = 0.8767$**), yet diverge dramatically on structural hubs:
- **Most in-links $\neq$ #1 PageRank**: `cbs.bogazici.edu.tr/rehber` (`in = 3,936`, Rank #3) and `sanaltur.bogazici.edu.tr/` (`in = 3,923`, Rank #2) both have more incoming links than `bogazici.edu.tr/tr` (`in = 3,850`, **Rank #1**).
- **Authority-boosted outliers**: `https://avesis.bogazici.edu.tr/` ranks **#6** (`0.69%`) with only **116** incoming links (518th by in-degree), and `https://ia.bogazici.edu.tr/index.php` ranks **#15** (`0.24%`) with only **54** incoming links (1,185th by in-degree), because their linkers have low out-degrees (`12.4–29.4`) whereas mega-menu pages (`sayilarla.bogazici.edu.tr/`, `in = 585`, PR #145) receive diluted links from pages averaging `~150` out-links.

![PageRank vs Incoming Links](results/figures/05_pagerank_vs_indegree.png)

### 3. Damping Factor Sensitivity & Real-World Spider Traps (Experiments B & C)

Graph component analysis of `bogazici5000` uncovered **three exact zero-outflow sink Strongly Connected Components (spider traps within the sampled graph)**: `avesis.bogazici.edu.tr` (28 pages), `bapsis.bogazici.edu.tr` (8 pages), and `wasc.bogazici.edu.tr` (5 pages). In exact agreement with **Haveliwala & Kamvar's theorem (2003)**, these absorbing components pin the Google matrix's subdominant eigenvalue to **$|\lambda_2(p)| = p$** within $2 \times 10^{-15}$ across all seven tested damping factors:

- Convergence slows by **16×** from `116` iterations at $p = 0.85$ to **`1,858` iterations** at $p = 0.99$.
- At $p = 0.99$, probability accumulates inside the absorbing `avesis.bogazici.edu.tr` trap, causing **AVESİS to overtake the university homepage as #1** (Top-20 Jaccard drops to `0.429`).
- Across 5 radically different initial distributions (`uniform`, point-mass on homepage/last page, random Dirichlet, inverse in-degree), Power Iteration converges to the same stationary distribution within tolerance—confirming Perron–Frobenius global uniqueness.

![Convergence Curves](results/figures/06_convergence_curves.png)

![Damping Factor vs Iterations and Eigenvalue](results/figures/07_damping_vs_iterations.png)

### 4. Computational Scalability (Experiment D)

Times are single instrumented runs. NetworkX timing includes constructing its graph from the sparse matrix. Memory values are traced allocation peaks in MiB. The historical eigenvalue-solver iteration field counts one solver call; ARPACK does not report its internal iteration count here.

| Method (`bogazici5000`, $n=5,000, E=283,318$) | Iterations | Runtime | Peak Memory | Stationary Residual $\|Ax - x\|_1$ |
| :--- | ---: | ---: | ---: | ---: |
| **Sparse Power Iteration** | 116 | **37.6 ms** | **7.82 MiB** | $7.76 \times 10^{-11}$ |
| **Eigenvalue Solver (Matrix-Free ARPACK)** | — | **20.3 ms** | **7.82 MiB** | $7.35 \times 10^{-12}$ |
| **Sparse Linear System (SuperLU)** | 1 | 134.0 ms | 11.33 MiB | **$1.79 \times 10^{-15}$** |
| NetworkX Reference | — | 1,120.8 ms | 108.06 MiB | $7.76 \times 10^{-11}$ |

At $n = 5,000$, sparse matrix `G` requires **3.26 MiB** versus **190.73 MiB** for dense $A$ (**58.5× compression**). At $n = 10^6$ pages, dense $A$ would require **8.00 TB** of RAM.

<p align="center">
  <img src="results/figures/08_runtime_vs_graph_size.png" width="48%" alt="Runtime Scalability" />
  <img src="results/figures/09_memory_vs_graph_size.png" width="48%" alt="Memory and Storage Scalability" />
</p>

### 5. Organizational Structure & Community Detection (Experiment E)

Louvain community detection partitions `bogazici5000` into **40 communities** with strong modularity **$Q = 0.7207$** (97.96% of pages lie in a single core SCC). Research Centers/Labs (`22.81%` PR across 815 pages), Student & Academic Services (`18.48%`, 1,037 pages), and Central University pages (`13.18%`, 454 pages, highest mean PR `2.90‱/page`) account for over half of total PageRank.

![Organizational Units Comparison](results/figures/10_organizational_units.png)

![Community Colored Core Network](results/figures/11_community_network.png)

### 6. Offline Link Manipulation Simulations (Experiment F)

Running strictly on an offline copy of `bogazici5000` (no live site modified) targeting a low-ranked page (`Rank #3,751`):
- **+1 link from #1 Homepage** yields a **+194.8%** PageRank jump (+1,757 ranks to `#1,994`) — **7.57×** greater gain than an equivalent link from a low-ranked page (`+25.7%`).
- Adding outgoing links to the homepage (`153` $\to$ `403`) smoothly dilutes the gain from `+194.8%` down to `+73.9%` ($\propto 1/c_{\text{hub}}$).
- Injecting synthetic link-farm cliques ($m = 5\text{–}50$) boosts the target up to `+356.5%` via teleportation harvesting—and `+376.1%` if even one link from a top hub enters the farm.

![Link Manipulation Simulations](results/figures/14_link_manipulation.png)

### 7. Template Navigation Bias (Full vs. Content-Only Graph)

Removing semantic navigation chrome (`<nav>`, `<header>`, `<footer>`, sidebars, mega-menus) strips **91.88%** (`260,311 / 283,318`) of all edges in `bogazici5000`, dropping rank correlation with full-graph PageRank to **Spearman $\rho = 0.052$** (`Top-20 overlap = 7/20`). Even body-level boilerplate widgets (KVKK cookie modals and embedded event calendars) act as residual sinks once main menus are removed.

![Template vs Content Links](results/figures/15_template_vs_content_links.png)

---

## Repository Structure

```text
bogazici-pagerank/
├── README.md
├── pyproject.toml
├── config.yaml
├── src/
│   ├── url_utils.py          # URL normalization, trap filters, Boğaziçi org taxonomy
│   ├── storage.py            # SQLite crawl cache/checkpointing & Parquet/CSV/JSON/NPZ I/O
│   ├── crawler.py            # Async robots-aware BFS crawler
│   ├── graph_builder.py      # Nested datasets & dual sparse connectivity matrices
│   ├── numerical_methods.py  # 5 PageRank solvers & stochastic checks
│   ├── pagerank.py           # Moler 6-page validation & dataset ranking export
│   ├── graph_analysis.py     # Diagonal blocks, SCC/WCC, Louvain, template-bias analysis
│   ├── experiments.py        # Harvard500 replication + Experiments A–G
│   ├── visualization.py      # 18 publication-quality PNG (300 DPI) + SVG figures
│   └── main.py               # Modular CLI entry point
├── tests/
│   ├── test_pagerank.py      # Mathematical & Moler 6-page Tiny Web unit tests
│   └── test_pipeline.py      # End-to-end storage, builder & analysis tests
├── data/
│   ├── raw/crawl_events.jsonl
│   └── processed/            # Nested datasets: bogazici100, 500, 1000, 5000
├── results/
│   ├── figures/              # All 18 figures in both .png and .svg (36 files)
│   ├── tables/               # Full rankings, Top-30 tables, method & org summaries
│   └── experiments/          # Exact JSON/CSV/Parquet outputs for Experiments A–G
└── reports/
    └── bogazici_pagerank_report.md
```

---

## Installation & Reproducing All Results Offline

Because all processed nested graphs (`bogazici100`, `bogazici500`, `bogazici1000`, `bogazici5000`) and sparse connectivity matrices are committed to this repository, **every numerical solver, test, experiment, and figure can be reproduced completely offline without making a single HTTP request**:

```bash
git clone https://github.com/ozanmart/bogazici-pagerank.git
cd bogazici-pagerank
pip install -e ".[dev]"

# Run all 12 automated unit & integration tests (including Moler 6-page Tiny Web)
pytest -v

# Re-run Moler's 6-page validation
python3 -m src.main validate-tiny

# Re-run all numerical PageRank solvers, Experiments A–G, and regenerate all 18 figures offline
python3 -m src.main experiment --name all
python3 -m src.main visualize

# Optional: crawl fresh data from Boğaziçi University (resumable SQLite checkpointing)
python3 -m src.main crawl --max-pages 5000
python3 -m src.main run-all --skip-crawl
```

---

## Methodological Limitations

PageRank measures **structural centrality inside the sampled hyperlink network**—it does **not** measure academic excellence, research impact, teaching quality, real user traffic, or Google search rankings. Full analysis of sampling biases (homepage BFS seed, incomplete frontier, 91.9% CMS template chrome, Turkish/English bilingual parallelism, JS-rendered SPAs, and website size asymmetry across units) is detailed in Section 7 of [`reports/bogazici_pagerank_report.md`](reports/bogazici_pagerank_report.md).

The archived crawl checked robots rules on initial URLs. Automatic redirects and unavailable robots files limit retrospective compliance claims. The current crawler checks page redirects before fetching each destination.
