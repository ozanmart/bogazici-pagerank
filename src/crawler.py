"""Responsible, resumable BFS web crawler for Boğaziçi University's web graph."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup, Tag

from src.storage import CrawlDatabase
from src.url_utils import (
    classify_organizational_unit,
    extract_domain_info,
    is_allowed_domain,
    is_crawlable_url,
    normalize_url,
)

logger = logging.getLogger(__name__)

NAV_TAG_NAMES = frozenset({"nav", "header", "footer", "aside"})
NAV_ROLES = frozenset({"navigation", "banner", "contentinfo"})
NAV_ATTR_RE = re.compile(
    r"(^|[-_\s])(nav|navbar|menu|main-menu|header|footer|topbar|sidebar|breadcrumb|megamenu|site-header|site-footer)([-_\s]|$)",
    re.I,
)
BLOCKED_TITLE_PATTERNS = (
    "the url you requested has been blocked",
    "access denied",
    "403 forbidden",
    "404 not found",
    "sayfa bulunamadı",
    "page not found",
    "just a moment",
    "attention required",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_nav_link(anchor: Tag) -> bool:
    """Heuristically determine whether an <a> tag belongs to template navigation chrome."""
    parent = anchor.parent
    depth = 0
    while isinstance(parent, Tag) and depth < 12:
        name = (parent.name or "").lower()
        if name in ("body", "html"):
            break
        if name in NAV_TAG_NAMES:
            return True
        role = str(parent.get("role", "")).lower()
        if role in NAV_ROLES:
            return True
        classes = " ".join(parent.get("class") or [])
        elem_id = str(parent.get("id") or "")
        if (classes and NAV_ATTR_RE.search(classes)) or (elem_id and NAV_ATTR_RE.search(elem_id)):
            return True
        parent = parent.parent
        depth += 1
    return False


def _detect_login_or_blocked_page(soup: BeautifulSoup, title: str) -> str | None:
    """Return a reason string if the HTML looks like a login wall, CAPTCHA, or WAF block."""
    title_l = title.lower()
    for pat in BLOCKED_TITLE_PATTERNS:
        if pat in title_l:
            return f"blocked_or_error_title:{pat}"

    # Detect CAPTCHA / anti-bot gates
    body_text_head = (soup.get_text(" ", strip=True)[:1500]).lower()
    if any(tok in body_text_head for tok in ("verify you are human", "captcha", "cf-turnstile", "hcaptcha")):
        return "captcha_or_bot_gate"

    # Detect dedicated login pages (password input + short login-oriented content)
    pwd_inputs = soup.find_all("input", attrs={"type": re.compile(r"^password$", re.I)})
    if pwd_inputs:
        if len(body_text_head) < 800 or any(
            kw in title_l for kw in ("login", "sign in", "giriş", "oturum", "cas ", "shibboleth", "sso")
        ):
            return "login_protected_page"
    return None


def _select_canonical_url(
    final_url: str,
    soup: BeautifulSoup,
    allowed_root_domains: list[str],
    excluded_subdomains: list[str],
) -> str:
    """Determine the canonical URL conservatively to avoid broken CMS canonical tags."""
    canon_tag = soup.find("link", rel=lambda v: v and ("canonical" in v if isinstance(v, list) else "canonical" in str(v).lower()))
    if not canon_tag or not canon_tag.get("href"):
        return final_url
    raw_canon = str(canon_tag.get("href")).strip()
    norm_canon = normalize_url(raw_canon, base_url=final_url)
    if not norm_canon:
        return final_url

    p_final = urlparse(final_url)
    p_canon = urlparse(norm_canon)
    allowed, _ = is_allowed_domain(p_canon.hostname or "", allowed_root_domains, excluded_subdomains)
    if not allowed:
        return final_url

    # Must stay on the same host (ignoring leading www.)
    h_final = (p_final.hostname or "").removeprefix("www.")
    h_canon = (p_canon.hostname or "").removeprefix("www.")
    if h_final != h_canon:
        return final_url

    # Guard against broken CMS templates setting every subpage canonical to "/" or "/tr"
    final_path = p_final.path or "/"
    canon_path = p_canon.path or "/"
    if final_path not in ("/", "/tr", "/en", "/index.html", "/index.php") and canon_path in ("/", "/tr", "/en"):
        return final_url

    return norm_canon


class RobotsCache:
    """Async cached robots.txt checker per origin."""

    def __init__(self, user_agent: str, respect_robots: bool = True) -> None:
        self.user_agent = user_agent
        self.respect_robots = respect_robots
        self._parsers: dict[str, RobotFileParser | None] = {}
        self._disallowed_origins: set[str] = set()
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    async def can_fetch(self, client: httpx.AsyncClient, url: str) -> bool:
        if not self.respect_robots:
            return True
        parsed = urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin in self._disallowed_origins:
            return False
        if origin not in self._parsers:
            async with self._locks[origin]:
                if origin not in self._parsers:
                    await self._fetch_robots(client, origin)
        if origin in self._disallowed_origins:
            return False
        rp = self._parsers.get(origin)
        if rp is None:
            return True
        return rp.can_fetch(self.user_agent, url)

    async def _fetch_robots(self, client: httpx.AsyncClient, origin: str) -> None:
        robots_url = f"{origin}/robots.txt"
        try:
            resp = await client.get(robots_url, timeout=6.0, follow_redirects=True)
            if resp.status_code == 200 and "text" in resp.headers.get("content-type", "text/plain").lower():
                rp = RobotFileParser()
                rp.set_url(robots_url)
                rp.parse(resp.text.splitlines())
                self._parsers[origin] = rp
            elif resp.status_code in (401, 403, 429) or resp.status_code >= 500:
                # Conservatively skip origins with restricted or unavailable rules.
                self._disallowed_origins.add(origin)
                self._parsers[origin] = None
            else:
                self._parsers[origin] = None
        except httpx.HTTPError:
            self._disallowed_origins.add(origin)
            self._parsers[origin] = None


class BogaziciCrawler:
    """Configurable, checkpointed BFS crawler for Boğaziçi University public websites."""

    def __init__(self, config: dict[str, Any], project_root: Path) -> None:
        self.config = config
        self.project_root = project_root
        proj = config["project"]
        crawl_cfg = config["crawler"]
        paths_cfg = config["paths"]

        self.seed_urls: list[str] = [
            u for u in (normalize_url(s) for s in proj["seed_urls"]) if u
        ]
        self.allowed_root_domains: list[str] = list(proj["allowed_root_domains"])
        self.excluded_subdomains: list[str] = list(crawl_cfg.get("excluded_subdomains", []))

        self.max_pages: int = int(crawl_cfg["max_pages"])
        self.max_depth: int = int(crawl_cfg.get("max_depth", 8))
        self.concurrency: int = int(crawl_cfg.get("concurrency", 12))
        self.per_domain_concurrency: int = int(crawl_cfg.get("per_domain_concurrency", 2))
        self.per_domain_delay: float = float(crawl_cfg.get("per_domain_delay_seconds", 0.35))
        self.timeout_seconds: float = float(crawl_cfg.get("timeout_seconds", 12.0))
        self.max_retries: int = int(crawl_cfg.get("max_retries", 2))
        self.retry_backoff: float = float(crawl_cfg.get("retry_backoff_seconds", 1.0))
        self.respect_robots: bool = bool(crawl_cfg.get("respect_robots_txt", True))
        self.max_pages_per_domain: int = int(crawl_cfg.get("max_pages_per_domain", 800))
        self.max_html_bytes: int = int(crawl_cfg.get("max_html_bytes", 2_500_000))
        self.checkpoint_interval: int = int(crawl_cfg.get("checkpoint_interval", 50))
        self.user_agent: str = str(crawl_cfg.get("user_agent", "python-httpx/0.28.1"))

        self.db_path = project_root / paths_cfg["raw_db"]
        self.log_path = project_root / paths_cfg["crawl_log"]
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

        self.db = CrawlDatabase(self.db_path)
        self.robots = RobotsCache(self.user_agent, self.respect_robots)

        self._domain_semaphores: dict[str, asyncio.Semaphore] = defaultdict(
            lambda: asyncio.Semaphore(self.per_domain_concurrency)
        )
        self._domain_last_req: dict[str, float] = defaultdict(float)
        self._domain_rate_locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    def _append_jsonl_log(self, record: dict[str, Any]) -> None:
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _record_event(
        self,
        event_type: str,
        url: str,
        final_url: str = "",
        http_status: int = 0,
        reason: str = "",
    ) -> None:
        ts = _utc_now_iso()
        self.db.log_event(ts, event_type, url, final_url, http_status, reason)
        self._append_jsonl_log(
            {
                "timestamp": ts,
                "event_type": event_type,
                "url": url,
                "final_url": final_url,
                "http_status": http_status,
                "reason": reason,
            }
        )

    def _domain_limit(self, host: str) -> int:
        # Allow slightly higher cap on the apex institutional portal bogazici.edu.tr / boun.edu.tr
        if host in ("bogazici.edu.tr", "www.bogazici.edu.tr", "boun.edu.tr", "www.boun.edu.tr"):
            return int(self.max_pages_per_domain * 1.5)
        return self.max_pages_per_domain

    async def _rate_limit_domain(self, host: str) -> None:
        async with self._domain_rate_locks[host]:
            now = time.monotonic()
            elapsed = now - self._domain_last_req[host]
            if elapsed < self.per_domain_delay:
                await asyncio.sleep(self.per_domain_delay - elapsed)
            self._domain_last_req[host] = time.monotonic()

    async def _fetch_one(
        self, client: httpx.AsyncClient, seq: int, url: str, depth: int
    ) -> dict[str, Any]:
        """Fetch and parse a single URL with retries, robots.txt check, and rate limiting."""
        last_error = ""
        for attempt in range(self.max_retries + 1):
            try:
                current = url
                for hop in range(11):
                    host = (urlparse(current).hostname or "").lower()
                    allowed, reason = is_crawlable_url(current, self.allowed_root_domains, self.excluded_subdomains)
                    if not allowed or not await self.robots.can_fetch(client, current):
                        return {"seq": seq, "url": url, "depth": depth, "outcome": "skipped",
                                "reason": reason if not allowed else "robots_disallowed"}
                    async with self._domain_semaphores[host]:
                        await self._rate_limit_domain(host)
                        resp = await client.get(current, follow_redirects=False, timeout=self.timeout_seconds)
                    if not resp.has_redirect_location:
                        break
                    current = normalize_url(resp.headers["location"], str(resp.url))
                    if current is None or hop == 10:
                        return {"seq": seq, "url": url, "depth": depth, "outcome": "skipped",
                                "reason": "invalid_or_excessive_redirect"}
                status = resp.status_code
                final_url = normalize_url(str(resp.url)) or url
                content_type = resp.headers.get("content-type", "")

                if status in (429, 502, 503, 504) and attempt < self.max_retries:
                    await asyncio.sleep(self.retry_backoff * (attempt + 1))
                    continue

                if status in (401, 403):
                    return {
                        "seq": seq, "url": url, "depth": depth,
                        "outcome": "skipped", "http_status": status,
                        "final_url": final_url, "reason": f"http_{status}_restricted",
                    }
                if status >= 400:
                    return {
                        "seq": seq, "url": url, "depth": depth,
                        "outcome": "failed", "http_status": status,
                        "final_url": final_url, "reason": f"http_{status}",
                    }

                # Validate HTML content type
                ct_lower = content_type.lower()
                if "text/html" not in ct_lower and "application/xhtml+xml" not in ct_lower:
                    return {
                        "seq": seq, "url": url, "depth": depth,
                        "outcome": "skipped", "http_status": status,
                        "final_url": final_url, "reason": f"non_html_content_type:{ct_lower.split(';')[0]}",
                    }

                # Check redirected final URL domain & crawlability
                ok_final, final_reason = is_crawlable_url(
                    final_url, self.allowed_root_domains, self.excluded_subdomains
                )
                if not ok_final:
                    return {
                        "seq": seq, "url": url, "depth": depth,
                        "outcome": "skipped", "http_status": status,
                        "final_url": final_url, "reason": f"redirected_{final_reason}",
                    }

                raw_bytes = resp.content
                if len(raw_bytes) > self.max_html_bytes:
                    return {
                        "seq": seq, "url": url, "depth": depth,
                        "outcome": "skipped", "http_status": status,
                        "final_url": final_url, "reason": "html_too_large",
                    }

                html_text = resp.text
                return {
                    "seq": seq,
                    "url": url,
                    "depth": depth,
                    "outcome": "fetched",
                    "http_status": status,
                    "final_url": final_url,
                    "redirected": final_url != url,
                    "content_type": content_type.split(";")[0].strip(),
                    "html": html_text,
                    "timestamp": _utc_now_iso(),
                }

            except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError) as exc:
                last_error = type(exc).__name__
                if attempt < self.max_retries:
                    await asyncio.sleep(self.retry_backoff * (attempt + 1))
                    continue
            except Exception as exc:
                last_error = f"{type(exc).__name__}:{str(exc)[:80]}"
                break

        return {
            "seq": seq, "url": url, "depth": depth,
            "outcome": "failed", "http_status": 0,
            "final_url": "", "reason": last_error or "request_failed",
        }

    def _parse_html_page(self, fetch_res: dict[str, Any]) -> dict[str, Any]:
        """Parse fetched HTML into page metadata, canonical URL, and classified links."""
        html = fetch_res["html"]
        final_url = fetch_res["final_url"]
        soup = BeautifulSoup(html, "lxml")

        title = ""
        if soup.title and soup.title.string:
            title = re.sub(r"\s+", " ", soup.title.string).strip()[:300]
        if not title:
            h1 = soup.find("h1")
            if h1:
                title = re.sub(r"\s+", " ", h1.get_text(" ", strip=True)).strip()[:300]

        block_reason = _detect_login_or_blocked_page(soup, title)
        if block_reason:
            return {"outcome": "skipped", "reason": block_reason}

        canonical_url = _select_canonical_url(
            final_url, soup, self.allowed_root_domains, self.excluded_subdomains
        )

        # Extract all hyperlinks and distinguish navigation chrome vs body content
        link_flags: dict[str, list[int]] = {}  # target_url -> [is_nav, is_content]
        total_outlinks = 0
        for a in soup.find_all("a", href=True):
            href = a.get("href")
            if not isinstance(href, str):
                continue
            norm_target = normalize_url(href, base_url=final_url)
            if not norm_target:
                continue
            total_outlinks += 1
            if norm_target == canonical_url or norm_target == final_url:
                continue  # ignore self-loops
            is_nav = _is_nav_link(a)
            flags = link_flags.get(norm_target)
            if flags is None:
                link_flags[norm_target] = [1 if is_nav else 0, 0 if is_nav else 1]
            else:
                if is_nav:
                    flags[0] = 1
                else:
                    flags[1] = 1

        # Keep order of appearance for BFS queue stability
        ordered_targets = list(link_flags.keys())
        nav_count = sum(1 for f in link_flags.values() if f[0] == 1)
        content_count = sum(1 for f in link_flags.values() if f[1] == 1)

        return {
            "outcome": "parsed",
            "canonical_url": canonical_url,
            "title": title or "(Untitled)",
            "total_discovered_outlinks": total_outlinks,
            "link_flags": link_flags,
            "ordered_targets": ordered_targets,
            "nav_outlinks_count": nav_count,
            "content_outlinks_count": content_count,
        }

    async def run_async(self, target_pages: int | None = None, resume: bool = True) -> dict[str, Any]:
        """Execute or resume the BFS crawl until target_pages or frontier exhaustion."""
        goal = int(target_pages if target_pages is not None else self.max_pages)
        start_time = time.monotonic()

        if resume:
            self.db.reset_in_progress_frontier()

        seen_urls = self.db.get_all_seen_urls()
        domain_counts = self.db.get_domain_page_counts()

        # Enqueue seed URLs if not already present
        seed_to_add = [(u, 0) for u in self.seed_urls if u not in seen_urls]
        if seed_to_add:
            self.db.enqueue_urls(seed_to_add)
            self.db.commit()
            for u, _ in seed_to_add:
                seen_urls.add(u)

        crawled_count = self.db.page_count()
        logger.info(
            "Starting crawl (resume=%s): currently %d pages cached, target=%d pages",
            resume, crawled_count, goal,
        )

        limits = httpx.Limits(max_connections=self.concurrency * 2, max_keepalive_connections=self.concurrency)
        headers = {
            "User-Agent": self.user_agent,
            "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
        }

        async with httpx.AsyncClient(headers=headers, limits=limits, verify=True) as client:
            pending_tasks: set[asyncio.Task[dict[str, Any]]] = set()
            local_queue: list[tuple[int, str, int]] = []
            unsaved_ops = 0
            last_log_count = crawled_count

            def _refill_local_queue() -> None:
                nonlocal local_queue
                if len(local_queue) < self.concurrency * 2:
                    more = self.db.pop_batch_from_frontier(
                        batch_size=max(self.concurrency * 4, 64),
                        max_per_domain_in_batch=3,
                    )
                    local_queue.extend(more)

            def _schedule_tasks() -> None:
                while len(pending_tasks) < self.concurrency and (crawled_count + len(pending_tasks)) < (goal + self.concurrency):
                    if not local_queue:
                        _refill_local_queue()
                    if not local_queue:
                        break
                    seq, url, depth = local_queue.pop(0)
                    if depth > self.max_depth:
                        self.db.mark_frontier_status(seq, "skipped", "max_depth_exceeded")
                        self._record_event("skipped", url, reason="max_depth_exceeded")
                        continue
                    host = (urlparse(url).hostname or "").lower()
                    if domain_counts.get(host, 0) >= self._domain_limit(host):
                        self.db.mark_frontier_status(seq, "skipped", "domain_page_cap")
                        self._record_event("skipped", url, reason="domain_page_cap")
                        continue
                    task = asyncio.create_task(self._fetch_one(client, seq, url, depth))
                    pending_tasks.add(task)

            _schedule_tasks()

            while pending_tasks and crawled_count < goal:
                done, pending_tasks = await asyncio.wait(
                    pending_tasks, return_when=asyncio.FIRST_COMPLETED
                )

                for finished in done:
                    res = finished.result()
                    seq = res["seq"]
                    req_url = res["url"]
                    depth = res["depth"]
                    outcome = res["outcome"]

                    if crawled_count >= goal:
                        self.db.mark_frontier_status(seq, "queued", "target_reached")
                        continue

                    if outcome == "skipped":
                        self.db.mark_frontier_status(seq, "skipped", res.get("reason", ""))
                        self._record_event(
                            "skipped", req_url,
                            final_url=res.get("final_url", ""),
                            http_status=int(res.get("http_status", 0)),
                            reason=res.get("reason", ""),
                        )
                        unsaved_ops += 1
                        continue

                    if outcome == "failed":
                        self.db.mark_frontier_status(seq, "failed", res.get("reason", ""))
                        self._record_event(
                            "failed", req_url,
                            final_url=res.get("final_url", ""),
                            http_status=int(res.get("http_status", 0)),
                            reason=res.get("reason", ""),
                        )
                        unsaved_ops += 1
                        continue

                    parsed_info = self._parse_html_page(res)
                    if parsed_info["outcome"] != "parsed":
                        self.db.mark_frontier_status(seq, "skipped", parsed_info["reason"])
                        self._record_event(
                            "skipped", req_url,
                            final_url=res["final_url"],
                            http_status=res["http_status"],
                            reason=parsed_info["reason"],
                        )
                        unsaved_ops += 1
                        continue

                    canonical_url = parsed_info["canonical_url"]
                    final_url = res["final_url"]
                    host, root_domain, subdomain = extract_domain_info(canonical_url)

                    if domain_counts.get(host, 0) >= self._domain_limit(host):
                        self.db.mark_frontier_status(seq, "skipped", "canonical_domain_cap")
                        self._record_event(
                            "skipped", req_url, final_url=canonical_url,
                            http_status=res["http_status"], reason="canonical_domain_cap",
                        )
                        unsaved_ops += 1
                        continue

                    if req_url != canonical_url:
                        self.db.add_alias(req_url, canonical_url)
                        seen_urls.add(req_url)
                    if final_url != canonical_url:
                        self.db.add_alias(final_url, canonical_url)
                        seen_urls.add(final_url)
                    if res.get("redirected"):
                        self._record_event(
                            "redirected", req_url,
                            final_url=final_url,
                            http_status=res["http_status"],
                            reason=f"canonical:{canonical_url}",
                        )

                    title = parsed_info["title"]
                    org_unit, org_category = classify_organizational_unit(canonical_url, title)

                    edge_rows: list[tuple[str, str, int, int]] = []
                    new_frontier_items: list[tuple[str, int]] = []
                    for tgt in parsed_info["ordered_targets"]:
                        ok_tgt, _ = is_crawlable_url(
                            tgt, self.allowed_root_domains, self.excluded_subdomains
                        )
                        if not ok_tgt:
                            continue
                        is_nav, is_content = parsed_info["link_flags"][tgt]
                        edge_rows.append((canonical_url, tgt, is_nav, is_content))
                        if tgt not in seen_urls and (depth + 1) <= self.max_depth:
                            seen_urls.add(tgt)
                            new_frontier_items.append((tgt, depth + 1))

                    page_record = {
                        "url": canonical_url,
                        "requested_url": req_url,
                        "canonical_url": canonical_url,
                        "title": title,
                        "domain": host,
                        "root_domain": root_domain,
                        "subdomain": subdomain,
                        "org_unit": org_unit,
                        "org_category": org_category,
                        "crawl_depth": depth,
                        "http_status": res["http_status"],
                        "content_type": res["content_type"],
                        "crawl_timestamp": res["timestamp"],
                        "total_discovered_outlinks": parsed_info["total_discovered_outlinks"],
                        "nav_outlinks_count": parsed_info["nav_outlinks_count"],
                        "content_outlinks_count": parsed_info["content_outlinks_count"],
                    }

                    inserted = self.db.save_page_and_edges(page_record, edge_rows)
                    if inserted:
                        crawled_count += 1
                        domain_counts[host] = domain_counts.get(host, 0) + 1
                        seen_urls.add(canonical_url)
                        self.db.mark_frontier_status(seq, "done", "ok")
                        self._record_event(
                            "success", req_url,
                            final_url=canonical_url,
                            http_status=res["http_status"],
                            reason=f"depth={depth},out={len(edge_rows)}",
                        )
                        if new_frontier_items:
                            self.db.enqueue_urls(new_frontier_items)
                    else:
                        self.db.mark_frontier_status(seq, "skipped", "duplicate_canonical")
                        self._record_event(
                            "skipped", req_url,
                            final_url=canonical_url,
                            http_status=res["http_status"],
                            reason="duplicate_canonical",
                        )
                    unsaved_ops += 1

                if unsaved_ops >= self.checkpoint_interval or crawled_count >= goal:
                    self.db.commit()
                    unsaved_ops = 0

                if crawled_count - last_log_count >= 100 or crawled_count >= goal:
                    elapsed = time.monotonic() - start_time
                    rate = max(crawled_count - 1413 if elapsed < 30 else crawled_count, 1) / max(elapsed, 1e-6)
                    logger.info(
                        "Progress: %d / %d pages crawled across %d domains (elapsed %.1fs)",
                        crawled_count, goal, len(domain_counts), elapsed,
                    )
                    last_log_count = crawled_count

                if crawled_count < goal:
                    _schedule_tasks()

            # Cancel any remaining in-flight tasks and requeue unused items cleanly
            for task in pending_tasks:
                task.cancel()
            if pending_tasks:
                await asyncio.gather(*pending_tasks, return_exceptions=True)
            for seq, _, _ in local_queue:
                self.db.mark_frontier_status(seq, "queued", "target_reached")
            self.db.reset_in_progress_frontier()
            self.db.commit()

        summary = self.db.get_crawl_summary()
        summary["elapsed_seconds"] = round(time.monotonic() - start_time, 2)
        summary["target_pages"] = goal
        self.db.close()
        return summary

    def run(self, target_pages: int | None = None, resume: bool = True) -> dict[str, Any]:
        return asyncio.run(self.run_async(target_pages=target_pages, resume=resume))
