"""Reddit search/scrape tool
Current caveat: Arctic Shift's full-text keyword search (the `query` /
`body` params) is under maintenance as of 2026-07 and returns
{"error": "Under maintenance"} with a 503. Plain filtered listing
(by subreddit/author, no keyword) works fine. So this module:
  1. Tries full-text search first, per subreddit -- if Arctic Shift's
     search comes back online, this path just starts working again with
     no code changes needed.
  2. Falls back to pulling recent posts/comments from the target
     subreddits and filtering client-side for the query terms.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Optional

import requests

logger = logging.getLogger(__name__)

BASE_URL = "https://arctic-shift.photon-reddit.com/api"
USER_AGENT = "iknowball-fantasy-agent/0.1"
REQUEST_TIMEOUT = 15
MAINTENANCE_ERROR = "Under maintenance"
# Arctic Shift can transiently time out on complex/deep queries against
# high-volume subreddits (its own docs warn about this) -- retry those a
# couple times before giving up on the request.
TRANSIENT_STATUS_CODES = {422, 429, 502, 503, 504}
MAX_RETRIES = 3

# Subreddits scanned when no explicit list is passed in. Tuned for a
# fantasy football agent; pass `subreddits=[...]` to override
DEFAULT_SUBREDDITS = ["fantasyfootball", "nfl", "DynastyFF"]

# How many recent posts to pull per subreddit when full-text search is
# unavailable and we have to filter client-side instead. High-volume subs
# (r/nfl) need several pages to cover enough history to find name mentions;
# low-volume ones (a team sub) find matches within the first page.
FALLBACK_PAGE_SIZE = 100
FALLBACK_MAX_PAGES = 5


@dataclass
class RedditComment:
    body: str
    score: int
    author: str


@dataclass
class RedditThread:
    title: str
    subreddit: str
    score: int
    num_comments: int
    permalink: str
    selftext: str
    created_utc: float
    top_comments: list[RedditComment] = field(default_factory=list)

    def to_context_block(self) -> str:
        lines = [
            f"[r/{self.subreddit}] {self.title} (score: {self.score}, comments: {self.num_comments})"
        ]
        if self.selftext:
            lines.append(f"Post body: {self.selftext.strip()[:1000]}")
        for c in self.top_comments:
            lines.append(f"  - comment (score {c.score}, u/{c.author}): {c.body.strip()[:500]}")
        lines.append(f"  source: https://www.reddit.com{self.permalink}")
        return "\n".join(lines)


def _get(path: str, params: dict) -> Optional[list[dict]]:
    """GETs an Arctic Shift endpoint. Returns None if the endpoint is
    (currently) under maintenance, so callers can fall back cleanly.
    Retries transient errors (timeouts, rate limiting) before raising."""
    last_exc: Optional[requests.HTTPError] = None
    for attempt in range(MAX_RETRIES):
        resp = requests.get(
            f"{BASE_URL}{path}",
            params=params,
            headers={"User-Agent": USER_AGENT},
            timeout=REQUEST_TIMEOUT,
        )
        body = resp.json()
        if resp.status_code == 503 and body.get("error") == MAINTENANCE_ERROR:
            return None
        if resp.status_code in TRANSIENT_STATUS_CODES:
            last_exc = requests.HTTPError(
                f"{resp.status_code} error for {resp.url}: {body.get('error')}", response=resp
            )
            time.sleep(0.5 * (attempt + 1))
            continue
        resp.raise_for_status()
        return body.get("data") or []
    raise last_exc


def _keyword_terms(query: str) -> list[str]:
    return [t for t in re.findall(r"\w+", query) if len(t) > 1]


def _matches_all_terms(text: str, terms: list[str]) -> bool:
    text = text.lower()
    return all(term.lower() in text for term in terms)


def _search_posts(query: str, subreddits: list[str], limit: int) -> list[dict]:
    """Full-text search per subreddit. Returns [] if maintenance blocks it
    (caller should then use `_scan_and_filter_posts`)."""
    combined: list[dict] = []
    for sub in subreddits:
        data = _get("/posts/search", {"query": query, "subreddit": sub, "limit": limit, "sort": "desc"})
        if data is None:
            logger.info("Arctic Shift full-text post search unavailable, falling back to client-side filter")
            return []
        combined.extend(data)
    return combined


def _scan_and_filter_posts(query: str, subreddits: list[str], limit: int) -> list[dict]:
    """Paginate backwards through each subreddit's recent posts, filtering
    client-side for the query terms. Stops early per-subreddit once enough
    matches are found, or after FALLBACK_MAX_PAGES pages (high-volume subs
    like r/nfl need multiple pages; a team sub usually matches on page 1)."""
    terms = _keyword_terms(query)
    matched: list[dict] = []
    for sub in subreddits:
        before: Optional[int] = None
        sub_matches = 0
        for _ in range(FALLBACK_MAX_PAGES):
            params = {"subreddit": sub, "limit": FALLBACK_PAGE_SIZE, "sort": "desc"}
            if before is not None:
                params["before"] = before
            try:
                page = _get("/posts/search", params) or []
            except requests.HTTPError as exc:
                # Very active subreddits can time out on deep pagination
                # (documented Arctic Shift behavior) -- stop paging this
                # subreddit rather than failing the whole search.
                logger.warning("Post scan failed for r/%s, stopping pagination: %s", sub, exc)
                break
            if not page:
                break
            for post in page:
                haystack = f"{post.get('title', '')} {post.get('selftext', '')}"
                if _matches_all_terms(haystack, terms):
                    matched.append(post)
                    sub_matches += 1
            if sub_matches >= limit:
                break
            before = min(p["created_utc"] for p in page)
    return matched


def fetch_thread_comments(post_id: str, limit: int = 5) -> list[RedditComment]:
    """Fetch top comments for a single post by its Reddit id (e.g. '1uqfsn3')."""
    link_id = post_id if post_id.startswith("t3_") else f"t3_{post_id}"
    data = _get("/comments/search", {"link_id": link_id, "limit": 100, "sort": "desc"}) or []
    comments = [
        RedditComment(body=c["body"], score=c.get("score", 0), author=c.get("author", "unknown"))
        for c in data
        if c.get("body") and c["body"] not in ("[deleted]", "[removed]")
    ]
    comments.sort(key=lambda c: c.score, reverse=True)
    return comments[:limit]


def search_reddit(
    query: str,
    limit: int = 8,
    subreddits: Optional[list[str]] = None,
    comments_per_thread: int = 5,
    fetch_comments: bool = True,
) -> list[RedditThread]:
    """Search Reddit for threads matching `query` and optionally pull top comments.

    This is the raw tool: it decides nothing about *what* to search for --
    the caller (agent) picks the query string.
    """
    subreddits = subreddits or DEFAULT_SUBREDDITS

    posts = _search_posts(query, subreddits, limit)
    if not posts:
        posts = _scan_and_filter_posts(query, subreddits, limit)

    posts.sort(key=lambda p: p.get("score", 0), reverse=True)
    posts = posts[:limit]

    threads = [
        RedditThread(
            title=post.get("title", ""),
            subreddit=post.get("subreddit", ""),
            score=post.get("score", 0),
            num_comments=post.get("num_comments", 0),
            permalink=post.get("permalink", ""),
            selftext=(post.get("selftext") or ""),
            created_utc=post.get("created_utc", 0.0),
        )
        for post in posts
        if post.get("selftext") not in ("[removed]", "[deleted]")
    ]
    # keep a mapping back to Reddit's post id for comment lookups
    id_by_permalink = {p.get("permalink"): p.get("id") for p in posts}

    if fetch_comments:
        for thread in threads:
            post_id = id_by_permalink.get(thread.permalink)
            if not post_id:
                continue
            try:
                thread.top_comments = fetch_thread_comments(post_id, comments_per_thread)
            except Exception as exc:
                logger.warning("Could not fetch comments for %s: %s", thread.permalink, exc)

    return threads


def get_reddit_context(
    query: str,
    num_threads: int = 5,
    comments_per_thread: int = 5,
    subreddits: Optional[list[str]] = None,
) -> str:
    """High-level helper: returns one text blob ready to drop into an LLM prompt.

    This is the shape the agent will eventually call as a tool -- takes a
    query string, returns a plain-text context string, no framework glue.
    """
    threads = search_reddit(
        query,
        limit=num_threads,
        subreddits=subreddits,
        comments_per_thread=comments_per_thread,
    )
    if not threads:
        return f"No Reddit threads found for query: {query!r}"
    blocks = [t.to_context_block() for t in threads]
    return f"Reddit search results for {query!r}:\n\n" + "\n\n".join(blocks)
