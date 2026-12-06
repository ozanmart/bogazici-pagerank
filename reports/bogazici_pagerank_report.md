# Boğaziçi PageRank: Numerical Linear Algebra and Empirical Web Graph Analysis of Boğaziçi University

**A Replication and Extension of Cleve Moler's *Experiments with MATLAB* Chapter 7 (`harvard500`)**

---

## Executive Summary

This study replicates and substantially extends Cleve Moler's classic *Harvard500* PageRank experiment (*Experiments with MATLAB*, Chapter 7) using real-world public web data responsibly crawled from **Boğaziçi University** (`bogazici.edu.tr`, `boun.edu.tr`, and their public subdomains). Starting from `https://bogazici.edu.tr/`, a resumable, robots-aware, domain-interleaved Breadth-First Search (BFS) crawler collected **5,000 public HTML pages** spanning **198 unique Boğaziçi domains/subdomains** and **328,085 discovered hyperlinks**. From this cached crawl, four nested datasets were constructed offline with full internal hyperlink reconstruction:

| Dataset | Pages ($n$) | Directed Edges ($E$) | Density ($E/n^2$) | Dangling Nodes | Unique Domains | Content-Only Edges |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bogazici100` | 100 | 6,795 | 67.950% | 3 (3.0%) | 25 | 252 |
| `bogazici500` | 500 | 31,725 | 12.690% | 15 (3.0%) | 94 | 2,029 |
| `bogazici1000` | 1,000 | 71,989 | 7.199% | 26 (2.6%) | 107 | 4,094 |
| `bogazici5000` | 5,000 | 283,318 | 1.133% | 40 (0.8%) | 198 | 23,007 |

Five PageRank solvers—**Dense Power Iteration**, **Sparse Power Iteration**, **Sparse Linear System** ($(I - pGD)y = \mathbf{1}$), **Eigenvalue Solvers** (dense `eig` and matrix-free ARPACK `eigs`), and **NetworkX**—were implemented, unit-tested against Moler's 6-page Tiny Web (matching published 4-decimal scores with zero discrepancy), and cross-validated across all four Boğaziçi datasets to within $\|x_{\text{method}} - x_{\text{ref}}\|_1 \le 3.41 \times 10^{-10}$.

### Key Empirical Findings

1. **Homepage dominance persists—but is far less extreme than Harvard500**: `https://bogazici.edu.tr/tr` ranks **#1** across all four nested datasets (`5.44%` in `bogazici100`, `4.23%` in `bogazici500`, `2.73%` in `bogazici1000`, `1.79%` in `bogazici5000`). In 2003's `harvard500`, `www.harvard.edu` held **8.43%**—roughly **2×** Boğaziçi homepage's `4.23%` share in `bogazici500`. Shared templates are one possible contributor to the observed density difference (`density = 12.69%` vs. Harvard500's `1.05%`).
2. **Incoming-link count does not determine #1 PageRank**: In `bogazici5000`, `https://cbs.bogazici.edu.tr/rehber` (`in = 3,936`) and `https://sanaltur.bogazici.edu.tr/` (`in = 3,923`) have **more incoming links** than the homepage (`in = 3,850`), yet the homepage ranks **#1** (`1.79%` vs. `1.43%` and `1.40%`). Even more strikingly, `https://avesis.bogazici.edu.tr/` ranks **#6** (`0.69%`) with only **116** incoming links (518th by in-degree), outranking portals with >1,200 in-links.
3. **Real-world absorbing sink traps force $|\lambda_2(p)| = p$ exactly**: Spectral analysis on `bogazici5000` reveals **three closed non-dangling strongly connected components (sink SCCs)** with zero outgoing edges to the rest of the graph: `avesis.bogazici.edu.tr` (28 pages), `bapsis.bogazici.edu.tr` (8 pages), and `wasc.bogazici.edu.tr` (5 pages). In exact agreement with Haveliwala & Kamvar's theorem, these closed sinks pin the Google matrix's subdominant eigenvalue to $|\lambda_2(p)| = p$ within $2 \times 10^{-15}$, inflating convergence from **116 iterations** at $p=0.85$ to **1,858 iterations** at $p=0.99$, where `avesis.bogazici.edu.tr/` actually **overtakes the university homepage as #1**.
4. **Modern institutional CMS templates account for 91.9% of hyperlinks**: Stripping semantic navigation chrome (`<nav>`, `<header>`, `<footer>`, sidebars, mega-menus) removes **260,311 of 283,318 edges (91.88%)**, collapsing rank correlation with full-graph PageRank to Spearman $\rho = 0.052$ (Top-20 overlap `7/20`).
5. **Sparse matrix-free methods dominate scalability**: At $n = 5,000$, sparse `G` uses **3.26 MiB** versus **190.73 MiB** for dense $A$ (**58.5× smaller**). Sparse Power Iteration (`37.6 ms`, `7.82 MiB`) and matrix-free ARPACK `eigs` (`20.3 ms`, `7.82 MiB`) outperform `networkx.pagerank` (`1,120.8 ms`, `108.1 MiB`) by **30–55×**, while the sparse direct linear solver reaches machine-precision stationary residual (`1.79 × 10^-15`) in `134.0 ms`.

---

## 1. Mathematical Formulation & Spectral Theory

Following Cleve Moler's notation in Chapter 7 of *Experiments with MATLAB*, let $W$ be the sampled set of $n$ web pages. Define the binary $n \times n$ **connectivity matrix** $G$:

```math
G_{ij} = \begin{cases}
1, & \text{if page } j \text{ contains a hyperlink to page } i \quad (i \neq j), \\
0, & \text{otherwise.}
\end{cases}
```

Columns index source pages ($j$) and rows index destination pages ($i$). The **out-degree** of page $j$ and **in-degree** of page $i$ are the column and row sums of $G$:

$$
c_j = \sum_{i=1}^{n} G_{ij}, \qquad r_i = \sum_{j=1}^{n} G_{ij}.
$$

Define the diagonal scaling matrix $D$ with $D_{jj} = 1/c_j$ if $c_j > 0$ and $D_{jj} = 0$ if $c_j = 0$, and let $d \in \lbrace 0,1\rbrace^n$ indicate **dangling nodes** ($d_j = 1 \iff c_j = 0$). For damping factor $p \in (0, 1)$ (default $p = 0.85$) and uniform teleportation probability $\delta = (1 - p)/n$, the **Google Markov transition matrix** $A \in \mathbb{R}^{n \times n}$ is:

```math
A_{ij} = \begin{cases}
\dfrac{p G_{ij}}{c_j} + \dfrac{1-p}{n}, & c_j > 0, \\
\dfrac{1}{n}, & c_j = 0.
\end{cases}
```

Equivalently, in Moler's rank-one sparse decomposition:

```math
A = p G D + \mathbf{1} z^T, \qquad z_j = \begin{cases} (1-p)/n, & c_j > 0, \\ 1/n, & c_j = 0. \end{cases}
```

For any probability vector $x$ ($\mathbf{1}^T x = 1$), $z^T x = \frac{(1-p) + p\,d^T x}{n}$, yielding the sparsity-preserving matrix-vector action:

$$
A x = p G D x + \frac{(1-p) + p\,d^T x}{n}\,\mathbf{1}.
$$

### Markov Chains, Perron–Frobenius Theorem, and Eigenvalues

- **Column-Stochasticity & Positivity**: Every column of $A$ sums to 1 ($\sum_{i=1}^n A_{ij} = 1$), with a maximum sparse column-sum deviation of $4.45 \times 10^{-16}$ or less across the four datasets. Because $p < 1$, every entry satisfies $A_{ij} \ge (1-p)/n > 0$, making $A$ strictly positive (hence irreducible and aperiodic / primitive).
- **Existence and Uniqueness (Perron–Frobenius Theorem)**: Because $A > 0$ and column-stochastic, its spectral radius is $\rho(A) = 1$, $\lambda_1 = 1$ is a simple dominant eigenvalue ($1 = \lambda_1 > |\lambda_2| \ge \dots \ge |\lambda_n|$), and there exists a **unique** strictly positive stationary distribution vector $x > 0$ satisfying $Ax = x$ and $\sum_{i=1}^n x_i = 1$.
- **Nonsingularity of Moler's Sparse Linear System**: Rewriting $Ax = x$ as $(I - pGD)x = (z^T x)\mathbf{1} = \gamma \mathbf{1}$, note that every column of $pGD$ has $L_1$ norm either $p$ or $0$, so $\|pGD\|_1 \le p < 1$ and $\rho(pGD) \le p < 1$. Thus $I - pGD$ is a strictly column-diagonally-dominant nonsingular **M-matrix**. Solving $(I - pGD)y = \mathbf{1}$ and normalizing $x = y / \sum_i y_i$ recovers the exact PageRank vector without forming $A$ or even computing $z$ explicitly.
- **Convergence Rate & Spectral Gap**: Because the random-walk perturbation shifts non-dominant eigenvalues proportionally to $p$, $|\lambda_2(A)| \le p$. For probability vectors, teleportation cancels in the difference and the remaining stochastic update contracts the $L_1$ error to at most $p$ times its previous value per step: $\|x_k-x_*\|_1 \le p^k \|x_0-x_*\|_1$. By **Haveliwala & Kamvar (2003)**, if the underlying link graph contains at least two closed non-dangling irreducible components, then $|\lambda_2(A)| = p$ *exactly*.

---

## 2. Web Crawling, Architecture & Dataset Construction

### Responsible Crawling Design

The crawler (`src/crawler.py`) starts from `https://bogazici.edu.tr/` and restricts collection to `bogazici.edu.tr`, `boun.edu.tr`, and public subdomains using a **domain-interleaved BFS strategy** backed by SQLite WAL checkpointing (`data/raw/crawl_cache.sqlite`):

- **Compliance & Politeness**: Fetches and caches `robots.txt` per origin (`16` disallowed URLs respected); enforces per-domain concurrency $\le 2$ and delay $\ge 0.25\text{ s}$; skips authentication portals, `401/403` restricted URLs, and login forms (`32` auth/login pages skipped); excludes non-HTML MIME types (`22` PDFs skipped by header plus pre-fetch extension filtering) and calendar/pagination/search loops.
- **Deduplication & Redirects**: Normalizes scheme/host/default ports/paths, strips fragments and tracking parameters (`utm_*`, `fbclid`, etc.), resolves HTTP redirects (`620` logged), and applies conservative `<link rel="canonical">` deduplication (`1,025` duplicate canonicals collapsed—e.g. `https://bogazici.edu.tr/` $\to$ `https://bogazici.edu.tr/tr`).
- **Dual Edge Tagging (Section 11)**: During HTML parsing, every hyperlink is classified as template navigation chrome (`is_nav`: inside `<nav>`, `<header>`, `<footer>`, `<aside>`, ARIA navigation landmarks, or nav/menu/footer CSS containers) vs. body content (`is_content`), enabling direct empirical measurement of template inflation.
- **Crawl Audit Summary**: `5,000` pages saved across `198` domains (`4,988` under `bogazici.edu.tr`, `12` under `boun.edu.tr`—reflecting the university's migration from legacy `boun.edu.tr` to `bogazici.edu.tr`), `328,085` raw edges recorded, `150` failed fetches (`64` HTTP 404, `42` timeouts, `42` HTTP 502), and `12,817` URLs remaining in the frontier. Depth distribution: depth 0 (`1`), depth 1 (`152`), depth 2 (`2,170`), depth 3 (`2,677`).

---

## 3. Numerical Validation

### 3.1 Reproduction of Cleve Moler's 6-Page Tiny Web (Figure 7.1 / 7.2)

Before analyzing Boğaziçi data, all five numerical methods were validated on Moler's 6-node graph (`alpha`, `beta`, `gamma`, `delta`, `rho` [dangling], `sigma`, $p=0.85$, $\text{tol}=10^{-12}$):

| Rank | Page ID | URL | Computed PageRank | Moler PDF (p. 6) | In-Deg | Out-Deg |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| 1 | 1 | `http://www.alpha.com` | `0.321017` | `0.3210` | 2 | 2 |
| 2 | 6 | `http://www.sigma.com` | `0.200744` | `0.2007` | 2 | 1 |
| 3 | 2 | `http://www.beta.com` | `0.170543` | `0.1705` | 1 | 2 |
| 4 | 4 | `http://www.delta.com` | `0.136793` | `0.1368` | 2 | 1 |
| 5 | 3 | `http://www.gamma.com` | `0.106592` | `0.1066` | 1 | 3 |
| 6 | 5 | `http://www.rho.com` | `0.064312` | `0.0643` | 1 | 0 |

All five methods matched Moler's published 4-decimal values with **zero discrepancy**, agreed with one another to $\|x - x_{\text{ref}}\|_1 \le 3.61 \times 10^{-13}$, verified $\max_j |\sum_i A_{ij} - 1| = 1.11 \times 10^{-16}$, and recovered $|\lambda_2| = 0.586729$. Automated tests (`pytest -v`, 12/12 passing) also verify Moler's disconnected Figure 7.5 graph, all-dangling uniform graphs, and analytical 2-node closed-form solutions.

![Moler Tiny Web Validation](../results/figures/00_tiny_web_validation.png)

### 3.2 Cross-Method Verification on Boğaziçi Datasets

Across all four empirical Boğaziçi datasets ($p = 0.85$, $\varepsilon = 10^{-10}$), all solvers produced strictly positive vectors summing to $1.000000000000000$ with tight cross-method agreement:

- `bogazici100`: max $\|x_{\text{method}} - x_{\text{NX}}\|_1 = 1.01 \times 10^{-11}$
- `bogazici500`: max $\|x_{\text{method}} - x_{\text{NX}}\|_1 = 1.66 \times 10^{-10}$
- `bogazici1000`: max $\|x_{\text{method}} - x_{\text{NX}}\|_1 = 3.40 \times 10^{-10}$
- `bogazici5000`: max $\|x_{\text{method}} - x_{\text{NX}}\|_1 = 8.89 \times 10^{-11}$ (stationary residual $1.79 \times 10^{-15}$ for sparse direct linear solver, $7.76 \times 10^{-11}$ for sparse power iteration)

---

## 4. Harvard500 Replication on Boğaziçi University

### 4.1 Connectivity Matrix Structure & Diagonal Blocks (`bogazici500` vs. `harvard500`)

Comparing our 500-page Boğaziçi graph directly against Moler's August 2003 `harvard500`:

| Metric | `harvard500` (Moler, 2003) | `bogazici500` (2026) | `bogazici5000` (2026) |
| :--- | ---: | ---: | ---: |
| Matrix Dimensions ($n \times n$) | $500 \times 500$ | $500 \times 500$ | $5,000 \times 5,000$ |
| Directed Hyperlinks (`nnz`) | 2,636 | 31,725 | 283,318 |
| Matrix Density | 1.054% | 12.690% | 1.133% |
| Dangling Nodes | >0 (incl. #3 search page) | 15 (3.0%) | 40 (0.8%) |
| #1 Page Share | 8.43% (`www.harvard.edu`) | 4.23% (`bogazici.edu.tr/tr`) | 1.79% (`bogazici.edu.tr/tr`) |
| #2 Page Share | 1.67% (`www.hbs.edu`) | 3.25% (`kisisel-verilerin-korunmasi/155`) | 1.43% (`sanaltur.bogazici.edu.tr/`) |

The `bogazici500` spy plot (Figure 1, Boğaziçi equivalent of Moler Fig. 7.3) reveals **both** Harvard-style near-diagonal dense clusters AND striking modern horizontal/vertical "stripes":

- **Detected Near-Diagonal Dense Blocks in `bogazici500`**:
  - **B1 `[0..114]`** ($115 \times 115$, `8,276` edges, **63.1% density**, $5.0\times$ global): Main `bogazici.edu.tr` institutional portal and depth-1 hubs linked via a shared header/footer mega-menu.
  - **B2 `[445..474]`** ($30 \times 30$, `250` edges, **28.7% density**): Core `bogazici.edu.tr` institutional subpages.
  - **B3 `[315..344]`** ($30 \times 30$, `222` edges, **25.5% density**): Alumni Office (`mezun.bogazici.edu.tr`, 57% of block).
  - **B4 `[280..299]`** ($20 \times 20$, `122` edges, **32.1% density**): Student Portal & campus services cluster.
- **Detected Blocks in `bogazici5000`** include `bogazici.edu.tr` core (`[0..134]`, **56.3% density**, $49.7\times$ global), a secondary portal/research wave (`[580..709]`, **36.8%**, $32.4\times$), `mezun.bogazici.edu.tr` (`[270..349]`, $9.4\times$), and `personel.bogazici.edu.tr` (`[535..564]`, **15.9%**, $14.0\times$).
- **Why dense horizontal lines span the entire spy plot**: Unlike 2003 Harvard's hand-coded HTML pages, Boğaziçi's unified Drupal/Laravel CMS theme embeds identical global header/footer links (homepage, virtual tour `sanaltur`, campus directory `cbs/rehber`, KVKK privacy policy, transportation `ulasim-park`) across thousands of pages on dozens of subdomains.

![Connectivity Matrix Spy Plot bogazici500](../results/figures/01_connectivity_spy_bogazici500.png)

![PageRank Crawl Order bogazici500](../results/figures/02_pagerank_crawl_order_bogazici500.png)

![Sorted PageRank Distribution](../results/figures/03_pagerank_sorted_distribution.png)

### 4.2 Ranked URL Table — Top 30 Most Central Boğaziçi Pages (`bogazici5000`, $p=0.85$)

Complete rankings for all four datasets are exported in `results/tables/<dataset>_full_ranking.csv` and `.parquet`.

| Rank | Page ID | PageRank | PR (%) | In-Deg | Out-Deg | Page Title | URL | Organizational Unit |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| 1 | 0 | 0.01789 | 1.79% | 3,850 | 152 | T.C. Boğaziçi Üniversitesi | `https://bogazici.edu.tr/tr` | Boğaziçi University Homepage |
| 2 | 94 | 0.01432 | 1.43% | 3,923 | 0 | Boğaziçi Üniversitesi Sanal Tur | `https://sanaltur.bogazici.edu.tr/` | Virtual Campus Tour (Sanal Tur) |
| 3 | 4 | 0.01400 | 1.40% | 3,936 | 0 | Boğaziçi Üniversitesi CBS Rehber | `https://cbs.bogazici.edu.tr/rehber` | Campus GIS / Directory (CBS) |
| 4 | 40 | 0.01258 | 1.26% | 3,503 | 189 | Kişisel Verilerin Korunması | `https://bogazici.edu.tr/tr/pages/kisisel-verilerin-korunmasi/155` | Boğaziçi Main Portal (General) |
| 5 | 5 | 0.00991 | 0.99% | 2,904 | 179 | Ulaşım & Park | `https://bogazici.edu.tr/tr/pages/ulasim-park/138` | Boğaziçi Main Portal (General) |
| 6 | 741 | 0.00693 | 0.69% | 116 | 27 | AVESİS — Boğaziçi Üniversitesi | `https://avesis.bogazici.edu.tr/` | Academic Data System (AVESİS) |
| 7 | 107 | 0.00595 | 0.60% | 921 | 67 | Bilgi İşlem Daire Başkanlığı | `https://bilgiislem.bogazici.edu.tr/tr` | Information Technology (Bilgi İşlem / CC) |
| 8 | 114 | 0.00449 | 0.45% | 1,034 | 59 | BÜYEM — Yaşam Boyu Eğitim Merkezi | `https://buyem.bogazici.edu.tr/` | Lifelong Learning Center (BÜYEM) |
| 9 | 9 | 0.00417 | 0.42% | 1,398 | 141 | Boğaziçi University (English) | `https://bogazici.edu.tr/en` | Boğaziçi University Homepage |
| 10 | 340 | 0.00358 | 0.36% | 998 | 142 | Transportation & Park | `https://bogazici.edu.tr/en/pages/transportation-park/735` | Boğaziçi Main Portal (General) |
| 11 | 721 | 0.00358 | 0.36% | 999 | 141 | Protection of Personal Data | `https://bogazici.edu.tr/en/pages/protection-of-personal-data/571` | Boğaziçi Main Portal (General) |
| 12 | 70 | 0.00340 | 0.34% | 1,245 | 105 | Araştırma — Boğaziçi Üniversitesi | `https://arastirma.bogazici.edu.tr/` | Office of Research (Araştırma) |
| 13 | 77 | 0.00339 | 0.34% | 776 | 23 | Teknoloji Transfer Ofisi (TTO) | `https://tto.bogazici.edu.tr/tr` | Technology Transfer Office (TTO) |
| 14 | 111 | 0.00266 | 0.27% | 943 | 74 | Sağlık, Kültür ve Spor Dairesi | `https://sks.bogazici.edu.tr/tr` | Health, Culture & Sports Dept. (SKS) |
| 15 | 782 | 0.00242 | 0.24% | 54 | 30 | International Affairs | `https://ia.bogazici.edu.tr/index.php` | International Affairs |
| 16 | 63 | 0.00240 | 0.24% | 1,049 | 101 | Yabancı Diller Yüksekokulu (YADYOK) | `https://yadyok.bogazici.edu.tr/tr` | School of Foreign Languages (YADYOK) |
| 17 | 6 | 0.00232 | 0.23% | 859 | 6 | BÜRehber — Telefon Rehberi | `https://burehber.bogazici.edu.tr/` | University Directory (BÜRehber) |
| 18 | 18 | 0.00214 | 0.21% | 894 | 189 | Sayılarla Boğaziçi Üniversitesi | `https://bogazici.edu.tr/tr/pages/sayilarla-bogazici-universitesi/262` | Boğaziçi Main Portal (General) |
| 19 | 74 | 0.00211 | 0.21% | 737 | 78 | Projeler — Araştırma | `https://arastirma.bogazici.edu.tr/projeler` | Office of Research (Araştırma) |
| 20 | 66 | 0.00206 | 0.21% | 891 | 58 | Akademik Takvim | `https://akademiktakvim.bogazici.edu.tr/tr/events/akademik` | Academic Calendar |
| 21 | 783 | 0.00205 | 0.21% | 54 | 4 | About — International Affairs | `https://ia.bogazici.edu.tr/about.php` | International Affairs |
| 22 | 24 | 0.00185 | 0.18% | 654 | 17 | Bilgi Edinme Birimi | `https://bilgiedinme.bogazici.edu.tr/tr` | Right to Information Office |
| 23 | 82 | 0.00179 | 0.18% | 813 | 61 | Office of International Relations | `https://intl.bogazici.edu.tr/en` | Office of International Relations |
| 24 | 3 | 0.00173 | 0.17% | 771 | 86 | Mezunlar Ofisi | `https://mezun.bogazici.edu.tr/tr` | Alumni Office |
| 25 | 117 | 0.00173 | 0.17% | 757 | 0 | Access Limit Notice | `https://access-limit.bogazici.edu.tr/` | Restricted Access Gateway |
| 26 | 71 | 0.00173 | 0.17% | 897 | 149 | Boğaziçi'nde Bilim | `https://bogazicindebilim.bogazici.edu.tr/` | Boğaziçi Science Outreach |
| 27 | 124 | 0.00168 | 0.17% | 718 | 83 | Boğaziçi Üniversitesi Kütüphanesi | `https://library.bogazici.edu.tr/tr` | Boğaziçi University Library |
| 28 | 122 | 0.00166 | 0.17% | 885 | 87 | Boğaziçi Haberler | `https://haberler.bogazici.edu.tr/tr` | Boğaziçi News (Haberler) |
| 29 | 106 | 0.00164 | 0.16% | 789 | 88 | Yemekhane | `https://yemekhane.bogazici.edu.tr/tr` | Dining Services (Yemekhane) |
| 30 | 92 | 0.00160 | 0.16% | 729 | 51 | Mediko Sağlık Merkezi | `https://mediko.bogazici.edu.tr/tr` | Health Center (Mediko) |

![Top 20 Most Central Pages](../results/figures/04_top20_pages.png)

---

## 5. Extended Experiments (Experiments A–G)

### Experiment A: PageRank vs. Incoming Links

In `bogazici5000`, PageRank and in-degree are strongly—but far from perfectly—correlated: **Pearson $r = 0.9062$**, **Spearman $\rho = 0.8767$**. Crucially:

- **Highest in-degree $\neq$ highest PageRank**: `cbs.bogazici.edu.tr/rehber` (`in = 3,936`, Rank #3, `1.40%`) and `sanaltur.bogazici.edu.tr/` (`in = 3,923`, Rank #2, `1.43%`) both hold more incoming links than `bogazici.edu.tr/tr` (`in = 3,850`, Rank #1, `1.79%`). Both #2 and #3 are **dangling nodes (`out = 0`)** linked almost exclusively by high-out-degree footer templates across CMS pages, whereas `bogazici.edu.tr/tr` also receives concentrated authority from dedicated institutional subdomains with low out-degree.
- **High PageRank despite modest in-degree**:
  - `https://avesis.bogazici.edu.tr/` (**PR #6**, `0.693%`, vs. **In-Degree #518**, `in = 116`): sits at the hub of a **28-node closed sink SCC** in the sampled graph. Its incoming neighbors average `29.4` outgoing links. A surfer can still leave the component by teleporting.
  - `https://ia.bogazici.edu.tr/index.php` (**PR #15**, `0.242%`, vs. **In-Degree #1,185**, `in = 54`) and `about.php` (**PR #21**, `0.205%`, `in = 54`): linked tightly by focused `ia.bogazici.edu.tr` pages with mean out-degree just **`12.4`**, concentrating $p/12.4$ per link instead of $p/150$.
- **High in-degree despite lower PageRank**:
  - `https://sayilarla.bogazici.edu.tr/` (**In-Degree #53**, `in = 585`, yet **PR #145**, `0.093%`) and `bogazici.edu.tr/tr/pages/kultur-ve-sanat/150` (**In-Degree #54**, `in = 578`, yet **PR #140**, `0.095%`): their linkers average **`148.7–150.1` outgoing links** (mega-menu pages), severely diluting transferred PageRank by $1/c_j$.

![PageRank vs In-Degree](../results/figures/05_pagerank_vs_indegree.png)

### Experiment B: Damping Factor Sensitivity & Spectral Gap Closure

Sweeping $p \in \lbrace 0.25, 0.50, 0.75, 0.85, 0.90, 0.95, 0.99\rbrace$ on `bogazici5000` ($\varepsilon = 10^{-10}$):

| Damping ($p$) | Iterations | Runtime (ms) | Residual $\|Ax-x\|_1$ | $|\lambda_2(p)|$ | Spearman $\rho$ vs. 0.85 | Top-20 Jaccard | Gini | #1 Ranked Page |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 0.25 | 15 | 11.6 | $5.84 \times 10^{-12}$ | 0.250000 | 0.9458 | 0.818 | 0.1594 | `bogazici.edu.tr/tr` |
| 0.50 | 28 | 18.4 | $3.43 \times 10^{-11}$ | 0.500000 | 0.9731 | 0.905 | 0.3162 | `bogazici.edu.tr/tr` |
| 0.75 | 66 | 38.9 | $6.17 \times 10^{-11}$ | 0.750000 | 0.9958 | 0.905 | 0.4812 | `bogazici.edu.tr/tr` |
| **0.85** | **116** | **66.8** | **$7.76 \times 10^{-11}$** | **0.850000** | **1.0000** | **1.000** | **0.5579** | **`bogazici.edu.tr/tr`** |
| 0.90 | 178 | 102.4 | $8.99 \times 10^{-11}$ | 0.900000 | 0.9983 | 0.905 | 0.6030 | `bogazici.edu.tr/tr` |
| 0.95 | 366 | 202.6 | $9.14 \times 10^{-11}$ | 0.950000 | 0.9910 | 0.818 | 0.6597 | `bogazici.edu.tr/tr` |
| 0.99 | 1,858 | 1,017.6 | $9.90 \times 10^{-11}$ | 0.990000 | 0.9708 | 0.429 | 0.7419 | **`avesis.bogazici.edu.tr/`** |

**Why convergence explodes as $p \to 1$**: The asymptotic convergence rate of Power Iteration is governed by $|\lambda_2(A)| / |\lambda_1(A)| = |\lambda_2(p)|$, requiring $k \approx \ln(\varepsilon) / \ln(|\lambda_2(p)|)$ iterations. Because `bogazici5000` contains three closed sink SCCs (`avesis` size 28, `bapsis` size 8, `wasc` size 5, all with `0` outgoing edges to the main core), $|\lambda_2(p)| = p$ **exactly**. As $p \to 1$, the spectral gap $1 - |\lambda_2(p)| = 1 - p$ closes linearly to zero, multiplying iterations by **16×** between $p=0.85$ (`116`) and $p=0.99$ (`1,858`). Simultaneously, Gini inequality climbs from `0.159` ($p=0.25$) to `0.742` ($p=0.99$), Top-20 stability drops sharply (Jaccard `0.429` at $p=0.99$), and probability drains into the absorbing `avesis.bogazici.edu.tr` sink trap—making AVESİS overtake the university homepage at $p=0.99$.

![Damping vs Iterations and Eigenvalue](../results/figures/07_damping_vs_iterations.png)

![Damping Rank Sensitivity](../results/figures/12_damping_rank_sensitivity.png)

### Experiment C: Convergence Analysis

Tracking both $\|x^{(k+1)} - x^{(k)}\|_1$ and $\|Ax^{(k)} - x^{(k)}\|_1$ on logarithmic scales confirms theoretical Power Iteration behavior across all three axes:

1. **Across Damping Factors**: Every curve settles into an exact straight line on a semi-log plot whose slope matches $\log_{10}(|\lambda_2(p)|) = \log_{10}(p)$.
2. **Across Nested Graph Sizes ($p = 0.85$)**:
   - `bogazici100` ($n=100$): `16` iterations, empirical contraction rate `0.2504` (dense strongly connected core mixes rapidly).
   - `bogazici500` ($n=500$): `46` iterations, empirical rate `0.6407`.
   - `bogazici1000` ($n=1,000$): `84` iterations, empirical rate `0.7888`.
   - `bogazici5000` ($n=5,000$): `116` iterations, empirical rate **`0.8499`** (saturating the exact theoretical bound $|\lambda_2| = p = 0.8500$ once closed sink SCCs enter the crawl!).
3. **Across Initial Probability Distributions**: Starting from `uniform` (`116` iters), `point_mass_homepage` (`112`), `point_mass_last_page` (`113`), `random_dirichlet` (`113`), or `inverse_indegree` (`122`), all five curves converge to the **exact same stationary vector** (L1 difference $\le 5.2 \times 10^{-10}$) with identical asymptotic log-linear slope—confirming Perron–Frobenius global uniqueness and independence of $x^{(0)}$.

![Convergence Curves](../results/figures/06_convergence_curves.png)

### Experiment D: Computational Scalability

Times are single instrumented runs. NetworkX timing includes constructing its graph from the sparse matrix. Memory values are traced allocation peaks in MiB. The historical eigenvalue-solver iteration field counts one solver call; ARPACK does not report its internal iteration count here.

Benchmarked across all four nested datasets ($p = 0.85$, $\varepsilon = 10^{-10}$, dense solver capped at $n \le 1,500$):

| Dataset | Method | Iters | Runtime (ms) | Peak Mem (MiB) | Residual $\|Ax-x\|_1$ | $\|x - x_{\text{lin}}\|_1$ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `bogazici500` | Dense Power Iteration | 46 | 2.75 | 3.84 | $5.97 \times 10^{-11}$ | $1.66 \times 10^{-10}$ |
| `bogazici500` | Sparse Power Iteration | 46 | 3.06 | 0.87 | $5.97 \times 10^{-11}$ | $1.66 \times 10^{-10}$ |
| `bogazici500` | Sparse Linear System | 1 | 5.27 | 1.27 | $1.28 \times 10^{-15}$ | $0.00$ |
| `bogazici500` | Eigenvalue Solver (ARPACK) | — | 8.06 | 0.87 | $2.14 \times 10^{-15}$ | $4.58 \times 10^{-15}$ |
| `bogazici500` | NetworkX Reference | — | 113.02 | 11.00 | $5.97 \times 10^{-11}$ | $1.66 \times 10^{-10}$ |
| `bogazici1000` | Dense Power Iteration | 84 | 8.61 | 15.31 | $7.18 \times 10^{-11}$ | $3.40 \times 10^{-10}$ |
| `bogazici1000` | Sparse Power Iteration | 84 | 9.15 | 1.97 | $7.18 \times 10^{-11}$ | $3.40 \times 10^{-10}$ |
| `bogazici1000` | Sparse Linear System | 1 | 11.36 | 2.85 | $1.11 \times 10^{-15}$ | $0.00$ |
| `bogazici1000` | Eigenvalue Solver (ARPACK) | — | 11.79 | 1.97 | $1.89 \times 10^{-15}$ | $3.54 \times 10^{-15}$ |
| `bogazici1000` | NetworkX Reference | — | 273.92 | 26.61 | $7.18 \times 10^{-11}$ | $3.40 \times 10^{-10}$ |
| `bogazici5000` | **Sparse Power Iteration** | **116** | **37.56** | **7.82** | **$7.76 \times 10^{-11}$** | **$8.66 \times 10^{-11}$** |
| `bogazici5000` | **Sparse Linear System** | **1** | **134.01** | **11.33** | **$1.79 \times 10^{-15}$** | **$0.00$** |
| `bogazici5000` | **Eigenvalue Solver (ARPACK)** | — | **20.33** | **7.82** | **$7.35 \times 10^{-12}$** | **$1.76 \times 10^{-11}$** |
| `bogazici5000` | NetworkX Reference | — | 1,120.79 | 108.06 | $7.76 \times 10^{-11}$ | $8.66 \times 10^{-11}$ |

- **Why dense $A$ is infeasible at web scale**: Dense storage scales as $8n^2$ bytes and dense Power Iteration costs $O(k n^2)$ time. At $n=5,000$, dense $A$ already requires **190.73 MiB** versus **3.26 MiB** for sparse CSC `G` (**58.5× compression**). At $n = 10^6$ pages, dense $A$ requires **8.00 TB** (vs. `~0.17 GiB at 15 edges/page` sparse); at Moler's 2004 Google scale ($n = 4 \times 10^9$), dense $A$ would demand **$1.19 \times 10^{11}$ GiB (128 exabytes)**.
- **Complexity Comparison**: Sparse Power Iteration runs in **$O(k(E + n))$** time and **$O(E + n)$** memory with zero fill-in. Direct Sparse LU (`spsolve`) achieves machine precision ($10^{-15}$) in one shot and excels on $n \lesssim 5,000$, but suffers superlinear fill-in on larger irregular web graphs (already 3.6× slower than Sparse Power Iteration at $n = 5,000$). Matrix-free ARPACK (`eigs`) is remarkably fast (`20.3 ms`) at $n = 5,000$ via Krylov acceleration, while **Sparse Power Iteration** remains the most predictable, memory-lean workhorse for massive graphs ($n \gg 10^5$).

![Runtime Scalability](../results/figures/08_runtime_vs_graph_size.png)

![Memory and Storage Scalability](../results/figures/09_memory_vs_graph_size.png)

### Experiment E: Organizational Structure, Communities & Template Bias

#### Organizational Categories (`bogazici5000`)

| Organizational Category | Pages ($n$) | Page Share | Total PageRank | Mean PR ($\times 10^{-4}$) |
| :--- | ---: | ---: | ---: | ---: |
| Research Center / Lab | 815 | 16.30% | **22.81%** | 2.80 |
| Student & Academic Services | 1,037 | 20.74% | **18.48%** | 1.78 |
| Central University | 454 | 9.08% | **13.18%** | **2.90** |
| News, Media & Campus Life | 625 | 12.50% | 10.71% | 1.71 |
| Faculty / Institute / School | 778 | 15.56% | 10.28% | 1.32 |
| Library & Information Services | 331 | 6.62% | 8.72% | 2.63 |
| Administrative Unit | 481 | 9.62% | 8.63% | 1.79 |
| Academic Department | 418 | 8.36% | 5.98% | 1.43 |
| Other / Unclassified | 61 | 1.22% | 1.22% | 1.99 |

Reporting both **total** and **mean** PageRank alongside **page count** reveals a critical structural pattern:
- **Central University** (`mean = 2.90‱/page`), **Research Center / Lab** (`2.80‱/page`), and **Library & Information Services** (`2.63‱/page`) punch well above their page counts (`PR share / page share > 1.3×`).
- **Faculties/Institutes** (`778` pages, `1.32‱/page`) and **Academic Departments** (`418` pages, `1.43‱/page`) have lower average PageRank per page because they sit deeper in the crawl hierarchy (depth 2–3) and receive fewer university-wide footer links than central portals and IT/library infrastructure.
- At the unit level, **Office of Research (`arastirma`)** (`182` pages, `7.27%` total PR, `4.00‱/page`) and **BÜYEM** (`57` pages, `2.55%` total PR, `4.48‱/page`) exhibit notably high per-page centrality.

#### Graph Connectivity & Community Detection

- **Bow-Tie Structure**: `bogazici5000` forms **1 single Weakly Connected Component** (`100%` of pages) with a massive **Core SCC of 4,898 pages (97.96%)**, `4` IN-component pages, `98` OUT-component pages (including `40` dangling nodes and the `3` closed sink SCCs: `avesis` 28, `bapsis` 8, `wasc` 5), and high hyperlink reciprocity (`39.5%`).
- **Louvain Communities**: Detected **40 communities** with high modularity **$Q = 0.7207$**. Communities align cleanly with institutional boundaries—e.g., `C0` (`bogazici.edu.tr` core, 772 pages, 20.39% PR), `C1` (`mezun.bogazici.edu.tr` & campus life, 541 pages, 11.00%), `C2` (`arastirma.bogazici.edu.tr`, 183 pages, 96% domain-pure, 6.84%), `C5` (`bogazicindebilim.bogazici.edu.tr`, 210 pages, 100% pure, 5.21%), and `C6` (`yadyok.bogazici.edu.tr`, 276 pages, 92% pure, 5.19%).

![Organizational Units](../results/figures/10_organizational_units.png)

![Community Network](../results/figures/11_community_network.png)

#### Template Navigation Bias (Full Graph vs. Content-Only Graph)

Excluding links inside `<nav>`, `<header>`, `<footer>`, `<aside>`, and menu/sidebar CSS containers removes **260,311 of 283,318 edges (91.88%)**, raising dangling nodes from `40` to `167`:

- **Rank Collapse**: Pearson correlation drops to $r = 0.261$, Spearman rank correlation collapses to **$\rho = 0.052$**, $L_1$ distance is `1.457`, and Top-20 overlap falls to just **`7/20`** (`Jaccard = 0.212`).
- **Template-Inflated Pages**: `bogazici.edu.tr/tr`, `sanaltur.bogazici.edu.tr/`, `cbs.bogazici.edu.tr/rehber`, `ulasim-park/138`, and `bilgiislem.bogazici.edu.tr/tr` lose substantial PageRank once site-wide header/footer navigation is removed.
- **Subtle Empirical Artifact in Content-Only Mode**: When header/footer chrome is stripped, links inside *body-level* boilerplate widgets—specifically the KVKK privacy-notice modal (`kisisel-verilerin-korunmasi/155`, jumping to `18.32%`) and embedded university event calendar widgets (`takvim.bogazici.edu.tr/tr`, `16.17%`)—become massive residual sinks. This suggests that modern web templates permeate both semantic chrome *and* body-level UI components!

![Template vs Content Links](../results/figures/15_template_vs_content_links.png)

### Experiment F: Offline Link Manipulation Simulations

Executed strictly on an offline copy of `bogazici5000` targeting a low-ranked page (`https://bogazicindebilim.bogazici.edu.tr/blog/matematik`, baseline PR = $0.510 \times 10^{-4}$, Rank **#3,751**):

1. **High-Authority vs. Low-Authority Endorsement**:
   - Adding **1 link from #1 Homepage** (`bogazici.edu.tr/tr`, PR = `1.79%`, $c = 152$) triples the target's PageRank to $1.505 \times 10^{-4}$ (**+194.8%**, jumping **+1,757 ranks** to **#1,994**).
   - Adding **1 link from a low-ranked page** (`koeri.boun.edu.tr/scripts/lst0.asp`, PR = $0.463 \times 10^{-4}$, $c = 2$) raises PageRank only to $0.642 \times 10^{-4}$ (**+25.7%**, **#3,195**). Even though the low-ranked page has 76× fewer out-links, the homepage link delivers **7.57× larger absolute PageRank gain**.
2. **Outgoing-Link Dilution**: Progressively adding $k \in \lbrace 0, 5, 15, 30, 60, 120, 250\rbrace$ extra outgoing links to the homepage ($c_{\text{hub}}: 153 \to 403$) smoothly erodes the target's gain from **+194.8%** ($1.50\text{ bps}$, Rank `#1,994`) down to **+73.9%** ($0.89\text{ bps}$, Rank `#2,837`), tracking the theoretical $p\,x_{\text{hub}}/c_{\text{hub}}$ inverse law.
3. **Artificial Interconnected Cluster (Link Farm) Injection**:
   - Injecting $m \in \lbrace 5, 10, 25, 50\rbrace$ synthetic clique pages pointing to the target boosts target PageRank from **+188.6%** ($m=5$) to **+356.5%** ($m=50$, Rank `#1,080`) purely by harvesting uniform teleportation mass $\frac{1-p}{n+m}$ from the $m$ synthetic pages and funneling it to the target.
   - Adding a reciprocal loop (`Target ↔ Clique`) yields only a modest incremental bump (`+367.6%` at $m=50$), whereas securing just **1 incoming link from the #1 hub** into the clique delivers a sharp extra surge (e.g. **+291.9%** vs. **+188.6%** at $m=5$, jumping to Rank `#1,318`).
4. **Link Removal Robustness**: Removing the top 3 incoming hub links from Rank #3 (`cbs.bogazici.edu.tr/rehber`, `in = 3,936`) reduces its PageRank by only **-1.46%** (`Rank #3` unchanged), showing how heavily distributed footer support buffers globally linked pages against single-edge removal.

![Link Manipulation Simulations](../results/figures/14_link_manipulation.png)

### Experiment G: Dataset-Size Sensitivity

Comparing nested datasets (`bogazici100` $\subset$ `bogazici500` $\subset$ `bogazici1000` $\subset$ `bogazici5000`):

- **Rank Stability on Shared URLs**: Pairwise Spearman correlation remains high across scales (`bogazici500` vs. `bogazici1000`: $\rho = 0.967$; `bogazici1000` vs. `bogazici5000`: $\rho = 0.920$; `bogazici100` vs. `bogazici5000`: $\rho = 0.875$).
- **Top-Rank Drift & Boundary Effects**: Top-10 Jaccard overlap drops from `0.818` (`500` vs. `1000`) to `0.538` (`1000` vs. `5000`) and `0.333` (`100` vs. `5000`) as deeper subdomains (`avesis`, `ia`, `bilgiislem`, `sks`, `yadyok`) enter at depths 2–3. Meanwhile, the homepage's absolute PageRank share dilutes systematically (`5.44%` $\to$ `4.23%` $\to$ `2.73%` $\to$ `1.79%`) and boundary dangling nodes drop from `3.0%` to `0.8%` as outgoing targets are increasingly resolved inside the sample.

![Dataset Size Sensitivity](../results/figures/13_dataset_size_sensitivity.png)

---

## 6. Direct Answers to the Nine Research Questions

1. **Which Boğaziçi University web pages are the most central?**
   `https://bogazici.edu.tr/tr` (#1, `1.79%`), followed by site-wide utility hubs `sanaltur.bogazici.edu.tr/` (#2, `1.43%`), `cbs.bogazici.edu.tr/rehber` (#3, `1.40%`), `kisisel-verilerin-korunmasi/155` (#4, `1.26%`), `ulasim-park/138` (#5, `0.99%`), and major institutional portals `avesis.bogazici.edu.tr/` (#6, `0.69%`), `bilgiislem.bogazici.edu.tr/tr` (#7, `0.60%`), `buyem.bogazici.edu.tr/` (#8, `0.45%`), `bogazici.edu.tr/en` (#9, `0.42%`), and `arastirma.bogazici.edu.tr/` (#12, `0.34%`).
2. **Does the university homepage dominate the ranking, as Harvard's homepage did?**
   Yes in rank (#1 across all four nested datasets), **no in magnitude**: Harvard's homepage held `8.43%` (5× #2) in `harvard500`, whereas Boğaziçi's homepage holds `4.23%` in `bogazici500` (only 1.3× #2) and `1.79%` in `bogazici5000` (1.25× #2) in these two samples. The comparison cannot isolate the effect of templates from differences in crawl strategy, institution, and year.
3. **Which organizational units form densely connected communities?**
   Louvain community detection ($Q = 0.7207$) identifies tightly bound communities around the main `bogazici.edu.tr` portal (`772` pages), Alumni & campus media (`mezun`, `541`), Office of Research (`arastirma`, `183`, 96% pure), Boğaziçi'nde Bilim (`210`, 100% pure), School of Foreign Languages (`yadyok`, `276`, 92% pure), Scientific Research Projects (`bapproje`, `121`), and closed departmental/system subgraphs (`avesis`, `bapsis`, `wasc`).
4. **How different is PageRank from simple incoming-link counting?**
   Overall correlation is strong ($r = 0.906, \rho = 0.877$), but **structural divergences are dramatic**: the highest in-degree page (`cbs/rehber`) is NOT #1 by PageRank, and low-out-degree sink hubs like `avesis.bogazici.edu.tr/` (`in = 116`, PR #6) and `ia.bogazici.edu.tr/index.php` (`in = 54`, PR #15) leap hundreds to over a thousand places ahead of mega-menu pages with 5×–10× more raw in-links.
5. **How does the damping factor affect ranking and convergence?**
   Higher $p$ sharpens concentration (Gini `0.159` $\to$ `0.742`), amplifies sink traps (`avesis` overtakes the homepage at $p=0.99$), and closes the spectral gap $1 - |\lambda_2(p)| = 1 - p$, causing iteration counts to explode from `15` ($p=0.25$) to `116` ($p=0.85$) and `1,858` ($p=0.99$).
6. **Which numerical method provides the best balance between accuracy and computational efficiency?**
   **Sparse Power Iteration** offers the best overall balance of $O(k(E+n))$ time, $O(E+n)$ memory (`7.82 MiB`, `37.6 ms` at $n=5,000$), trivial implementation, and predictable scalability to millions of pages. The direct solve achieved a stationary residual of $1.79 \times 10^{-15}$, compared with $7.35 \times 10^{-12}$ for ARPACK on the largest graph.
7. **How well does the algorithm scale with increasing graph size?**
   Sparse storage grows linearly with $E$ (`3.26 MiB` at $n=5,000$, `58.5×` smaller than dense $A$), and sparse iteration runtime scales near-linearly with $k \cdot E$ (`1.2 ms` $\to$ `3.1 ms` $\to$ `9.2 ms` $\to$ `37.6 ms` from $n=100$ to $5,000$). Dense methods hit an $O(n^2)$ memory wall rapidly.
8. **How sensitive are the results to crawling strategy and sampled network?**
   Shared-URL rank ordering is fairly robust ($\rho = 0.875\text{–}0.967$), but Top-10/Top-20 membership shifts substantially (`Top-10 Jaccard = 0.333` from `100` to `5000`) as new subdomains and sink traps enter at deeper BFS horizons.
9. **What interesting and unexpected patterns emerge from the real university web graph?**
   (a) The astonishing dominance of shared CMS footer links (virtual tour, GIS directory, KVKK privacy page, parking info occupying Ranks #2–#5 and `91.9%` of all edges); (b) the discovery of three exact zero-outflow sink SCCs (`avesis`, `bapsis`, `wasc`) empirically realizing $|\lambda_2(p)| = p$ within $2 \times 10^{-15}$; (c) the sample imbalance between `boun.edu.tr` (`12` crawled pages) and `bogazici.edu.tr` (`4,988` crawled pages); and (d) the prominence of bilingual Turkish/English parallel portals (`bogazici.edu.tr/tr` #1 vs. `/en` #9, `ulasim-park` #5 vs. `transportation-park` #10, KVKK #4 vs. `protection-of-personal-data` #11).

---

## 7. Methodological Limitations & Potential Biases

> **Interpretation Warning**: PageRank measures **structural centrality within the sampled hyperlink graph**. It does **not** measure academic excellence, research impact, teaching quality, real user web traffic, or Google search rankings.

1. **Homepage Seed & BFS Discovery Bias**: Starting at `https://bogazici.edu.tr/` gives Turkish-language main-portal pages and depth-1 links an immediate head start over deeper academic departments (`cmpe`, `ee`, `math`, `econ`, etc.) that appear primarily at depth 2–3.
2. **Incomplete Graph Coverage & Frontier Cutoff**: `12,817` discovered URLs remained queued beyond our `5,000`-page budget, and per-domain caps (`500` per subdomain, `750` for apex) prevented single subdomains from dominating the crawl. Uncrawled outbound targets create artificial boundary dangling nodes (`0.8%` in `bogazici5000`) and omit deeper departmental subtrees.
3. **External Link Omission**: Outgoing links to external academic resources (arXiv, PubMed, YÖK, social media) are excluded from $G$, slightly concentrating weight on remaining internal out-links.
4. **Template Navigation Chrome Inflation**: As quantified in Experiment E, **91.88%** of edges are repeated template links (`<nav>`, `<header>`, `<footer>`), elevating institutional utility pages (KVKK, virtual tour, parking) ahead of academic faculties and departments. Even body-level UI widgets (cookie modals, event calendars) distort content-only PageRank.
5. **Bilingual Turkish / English Parallelism**: Many Boğaziçi portals publish mirror `/tr` and `/en` trees. Because the seed redirects to `/tr`, Turkish versions receive ~3–4× more sampled in-links and PageRank than their English counterparts (e.g., `/tr` `1.79%` vs. `/en` `0.42%`).
6. **Redirects, Canonicalization & Legacy Domain Transition**: `620` redirects and `1,025` duplicate canonicals were collapsed, and several legacy `boun.edu.tr` URLs redirect to `bogazici.edu.tr` or timed out (`42` timeouts, `42` 502s, `64` 404s).
7. **JavaScript-Rendered Links**: Standard HTML parsing (`httpx` + `lxml`) cannot discover client-side SPA routes or dynamically injected links, potentially causing JS-heavy apps (such as `sanaltur` and `cbs/rehber`) to appear as dangling nodes (`out = 0`).
8. **Website Size Asymmetry Across Units**: Large CMS-driven portals (`yadyok` 253 pages, `mezun` 212, `bogazicindebilim` 209) accumulate higher *total* PageRank simply by publishing more pages, which is why all organizational tables report **page count** and **mean PageRank per page** alongside total PageRank.

The archived crawl checked robots rules on initial URLs. Automatic redirects and unavailable robots files limit retrospective compliance claims. The current crawler checks page redirects before fetching each destination.

Reference: Cleve Moler, *Experiments with MATLAB*, Chapter 7, “Google PageRank” ([MathWorks](https://www.mathworks.com/content/dam/mathworks/mathworks-dot-com/moler/exm/book.pdf#page=93)).
