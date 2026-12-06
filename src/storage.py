"""Persistent SQLite crawl cache, checkpointing, and dataset export/load utilities."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy import sparse


@dataclass
class CrawledPage:
    discovery_order: int
    url: str
    requested_url: str
    canonical_url: str
    title: str
    domain: str
    root_domain: str
    subdomain: str
    org_unit: str
    org_category: str
    crawl_depth: int
    http_status: int
    content_type: str
    crawl_timestamp: str
    total_discovered_outlinks: int
    nav_outlinks_count: int
    content_outlinks_count: int


class CrawlDatabase:
    """SQLite-backed persistent storage supporting resumable BFS crawls."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS pages (
                discovery_order INTEGER PRIMARY KEY AUTOINCREMENT,
                url TEXT UNIQUE NOT NULL,
                requested_url TEXT NOT NULL,
                canonical_url TEXT NOT NULL,
                title TEXT NOT NULL,
                domain TEXT NOT NULL,
                root_domain TEXT NOT NULL,
                subdomain TEXT NOT NULL,
                org_unit TEXT NOT NULL,
                org_category TEXT NOT NULL,
                crawl_depth INTEGER NOT NULL,
                http_status INTEGER NOT NULL,
                content_type TEXT NOT NULL,
                crawl_timestamp TEXT NOT NULL,
                total_discovered_outlinks INTEGER NOT NULL,
                nav_outlinks_count INTEGER NOT NULL DEFAULT 0,
                content_outlinks_count INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS edges (
                source_url TEXT NOT NULL,
                target_url TEXT NOT NULL,
                is_nav INTEGER NOT NULL DEFAULT 0,
                is_content INTEGER NOT NULL DEFAULT 1,
                PRIMARY KEY (source_url, target_url)
            );

            CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source_url);
            CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target_url);

            CREATE TABLE IF NOT EXISTS url_aliases (
                alias_url TEXT PRIMARY KEY,
                canonical_url TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS frontier (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                url TEXT UNIQUE NOT NULL,
                depth INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'queued',
                reason TEXT DEFAULT ''
            );

            CREATE INDEX IF NOT EXISTS idx_frontier_status_seq ON frontier(status, seq);

            CREATE TABLE IF NOT EXISTS crawl_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                event_type TEXT NOT NULL,
                url TEXT NOT NULL,
                final_url TEXT DEFAULT '',
                http_status INTEGER DEFAULT 0,
                reason TEXT DEFAULT ''
            );
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def page_count(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) AS c FROM pages").fetchone()
        return int(row["c"]) if row else 0

    def has_url_seen(self, url: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM frontier WHERE url = ? UNION SELECT 1 FROM url_aliases WHERE alias_url = ? LIMIT 1",
            (url, url),
        ).fetchone()
        return row is not None

    def get_all_seen_urls(self) -> set[str]:
        rows1 = self.conn.execute("SELECT url FROM frontier").fetchall()
        rows2 = self.conn.execute("SELECT alias_url FROM url_aliases").fetchall()
        rows3 = self.conn.execute("SELECT url FROM pages").fetchall()
        seen = {r[0] for r in rows1}
        seen.update(r[0] for r in rows2)
        seen.update(r[0] for r in rows3)
        return seen

    def get_domain_page_counts(self) -> dict[str, int]:
        rows = self.conn.execute("SELECT domain, COUNT(*) AS c FROM pages GROUP BY domain").fetchall()
        return {str(r["domain"]): int(r["c"]) for r in rows}

    def enqueue_urls(self, items: Iterable[tuple[str, int]]) -> int:
        cur = self.conn.executemany(
            "INSERT OR IGNORE INTO frontier(url, depth, status) VALUES (?, ?, 'queued')",
            list(items),
        )
        return cur.rowcount

    def reset_in_progress_frontier(self) -> None:
        """Reset interrupted 'in_progress' items back to 'queued' on resume."""
        self.conn.execute("UPDATE frontier SET status = 'queued' WHERE status = 'in_progress'")
        self.conn.commit()

    def pop_batch_from_frontier(
        self, batch_size: int, max_per_domain_in_batch: int = 3
    ) -> list[tuple[int, str, int]]:
        """Pop a BFS-ordered batch (strictly lowest depth first), interleaving domains within each depth."""
        from urllib.parse import urlparse

        # Inspect a window of the lowest-depth queued items to spread requests across domains politely
        scan_limit = max(batch_size * 15, 400)
        rows = self.conn.execute(
            "SELECT seq, url, depth FROM frontier WHERE status = 'queued' ORDER BY depth ASC, seq ASC LIMIT ?",
            (scan_limit,),
        ).fetchall()
        if not rows:
            return []

        selected: list[tuple[int, str, int]] = []
        selected_seqs: set[int] = set()
        dom_counts: dict[str, int] = {}

        # First pass: select up to max_per_domain_in_batch per host in strict BFS order
        for r in rows:
            if len(selected) >= batch_size:
                break
            seq, url, depth = int(r["seq"]), str(r["url"]), int(r["depth"])
            host = (urlparse(url).hostname or "").lower()
            if dom_counts.get(host, 0) < max_per_domain_in_batch:
                selected.append((seq, url, depth))
                selected_seqs.add(seq)
                dom_counts[host] = dom_counts.get(host, 0) + 1

        # Second pass: if fewer than batch_size (e.g. few domains left), fill remaining in BFS order
        if len(selected) < batch_size:
            for r in rows:
                if len(selected) >= batch_size:
                    break
                seq = int(r["seq"])
                if seq not in selected_seqs:
                    selected.append((seq, str(r["url"]), int(r["depth"])))
                    selected_seqs.add(seq)

        seqs = [(s[0],) for s in selected]
        self.conn.executemany("UPDATE frontier SET status = 'in_progress' WHERE seq = ?", seqs)
        self.conn.commit()
        return selected

    def mark_frontier_status(self, seq: int, status: str, reason: str = "") -> None:
        self.conn.execute(
            "UPDATE frontier SET status = ?, reason = ? WHERE seq = ?",
            (status, reason, seq),
        )

    def add_alias(self, alias_url: str, canonical_url: str) -> None:
        if alias_url and canonical_url and alias_url != canonical_url:
            self.conn.execute(
                "INSERT OR REPLACE INTO url_aliases(alias_url, canonical_url) VALUES (?, ?)",
                (alias_url, canonical_url),
            )

    def save_page_and_edges(
        self,
        page_data: dict[str, Any],
        edge_rows: list[tuple[str, str, int, int]],
    ) -> bool:
        """Insert a successfully crawled page and its outgoing edges. Returns True if newly inserted."""
        cur = self.conn.execute(
            """
            INSERT OR IGNORE INTO pages (
                url, requested_url, canonical_url, title, domain, root_domain, subdomain,
                org_unit, org_category, crawl_depth, http_status, content_type,
                crawl_timestamp, total_discovered_outlinks, nav_outlinks_count, content_outlinks_count
            ) VALUES (
                :url, :requested_url, :canonical_url, :title, :domain, :root_domain, :subdomain,
                :org_unit, :org_category, :crawl_depth, :http_status, :content_type,
                :crawl_timestamp, :total_discovered_outlinks, :nav_outlinks_count, :content_outlinks_count
            )
            """,
            page_data,
        )
        inserted = cur.rowcount > 0
        if inserted and edge_rows:
            self.conn.executemany(
                """
                INSERT INTO edges(source_url, target_url, is_nav, is_content)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(source_url, target_url) DO UPDATE SET
                    is_nav = MAX(is_nav, excluded.is_nav),
                    is_content = MAX(is_content, excluded.is_content)
                """,
                edge_rows,
            )
        return inserted

    def log_event(
        self,
        timestamp: str,
        event_type: str,
        url: str,
        final_url: str = "",
        http_status: int = 0,
        reason: str = "",
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO crawl_events(timestamp, event_type, url, final_url, http_status, reason)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (timestamp, event_type, url, final_url, http_status, reason),
        )

    def commit(self) -> None:
        self.conn.commit()

    def load_pages_df(self, limit: int | None = None) -> pd.DataFrame:
        sql = "SELECT * FROM pages ORDER BY discovery_order ASC"
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        return pd.read_sql_query(sql, self.conn)

    def load_aliases(self) -> dict[str, str]:
        rows = self.conn.execute("SELECT alias_url, canonical_url FROM url_aliases").fetchall()
        return {str(r["alias_url"]): str(r["canonical_url"]) for r in rows}

    def load_edges_for_sources(self, source_urls: set[str]) -> list[tuple[str, str, int, int]]:
        rows = self.conn.execute("SELECT source_url, target_url, is_nav, is_content FROM edges").fetchall()
        return [
            (str(r["source_url"]), str(r["target_url"]), int(r["is_nav"]), int(r["is_content"]))
            for r in rows
            if str(r["source_url"]) in source_urls
        ]

    def get_crawl_summary(self) -> dict[str, Any]:
        pages_n = self.page_count()
        edges_n = int(self.conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0])
        ev_rows = self.conn.execute(
            "SELECT event_type, COUNT(*) AS c FROM crawl_events GROUP BY event_type"
        ).fetchall()
        events_by_type = {str(r["event_type"]): int(r["c"]) for r in ev_rows}
        reason_rows = self.conn.execute(
            "SELECT event_type, reason, COUNT(*) AS c FROM crawl_events WHERE event_type != 'success' "
            "GROUP BY event_type, reason ORDER BY c DESC LIMIT 25"
        ).fetchall()
        top_non_success = [
            {"event_type": str(r["event_type"]), "reason": str(r["reason"]), "count": int(r["c"])}
            for r in reason_rows
        ]
        frontier_rows = self.conn.execute(
            "SELECT status, COUNT(*) AS c FROM frontier GROUP BY status"
        ).fetchall()
        frontier_stats = {str(r["status"]): int(r["c"]) for r in frontier_rows}
        domains_n = int(self.conn.execute("SELECT COUNT(DISTINCT domain) FROM pages").fetchone()[0])
        return {
            "total_pages": pages_n,
            "total_discovered_edges": edges_n,
            "unique_domains": domains_n,
            "events_by_type": events_by_type,
            "frontier_stats": frontier_stats,
            "top_non_success_reasons": top_non_success,
        }


def save_dataset_artifacts(
    output_dir: str | Path,
    dataset_name: str,
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    matrix_g: sparse.csc_matrix,
    metadata: dict[str, Any],
    content_matrix_g: sparse.csc_matrix | None = None,
) -> Path:
    """Save a constructed graph dataset in Parquet, CSV, JSON, and SciPy NPZ formats."""
    ds_dir = Path(output_dir) / dataset_name
    ds_dir.mkdir(parents=True, exist_ok=True)

    nodes_df.to_parquet(ds_dir / "nodes.parquet", index=False)
    nodes_df.to_csv(ds_dir / "nodes.csv", index=False)
    nodes_df.to_json(ds_dir / "nodes.json", orient="records", indent=2, force_ascii=False)

    edges_df.to_parquet(ds_dir / "edges.parquet", index=False)
    edges_df.to_csv(ds_dir / "edges.csv", index=False)

    sparse.save_npz(ds_dir / "G_connectivity.npz", matrix_g.tocsc())
    if content_matrix_g is not None:
        sparse.save_npz(ds_dir / "G_content_only.npz", content_matrix_g.tocsc())

    with (ds_dir / "metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)

    return ds_dir


def load_dataset_artifacts(
    processed_dir: str | Path, dataset_name: str
) -> tuple[pd.DataFrame, pd.DataFrame, sparse.csc_matrix, dict[str, Any], sparse.csc_matrix | None]:
    """Load a previously built dataset from disk without network access."""
    ds_dir = Path(processed_dir) / dataset_name
    nodes_df = pd.read_parquet(ds_dir / "nodes.parquet")
    edges_df = pd.read_parquet(ds_dir / "edges.parquet")
    matrix_g = sparse.load_npz(ds_dir / "G_connectivity.npz").tocsc()
    with (ds_dir / "metadata.json").open("r", encoding="utf-8") as fh:
        metadata = json.load(fh)
    content_path = ds_dir / "G_content_only.npz"
    content_g = sparse.load_npz(content_path).tocsc() if content_path.exists() else None
    return nodes_df, edges_df, matrix_g, metadata, content_g
