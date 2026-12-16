from __future__ import annotations

import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

warnings.filterwarnings("ignore", message=".*urllib3 v2 only supports OpenSSL.*")

import duckdb
import requests

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "radar.duckdb"

# High-intent frustration phrases signaling real software pain points
KEYWORDS = [
    "switched away from",
    "subscription fatigue",
    "lightweight alternative",
    "too bloated",
    "wish there was an app",
    "canceling my subscription",
    "alternative to",
    "getting bloated",
    "enshittification",
    "paywall",
]

TARGET_SUBREDDITS = ["selfhosted", "software", "macapps", "Productivity"]
PAGES_PER_SUBREDDIT = 5  # 5 pages * 100 posts = 500 recent posts scanned per subreddit

HEADERS = {
    "User-Agent": "PainPointRadar/0.1 (UCSB student data science project)"
}


def init_db(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("""
        CREATE TABLE IF NOT EXISTS bronze_posts (
            post_id VARCHAR PRIMARY KEY,
            source VARCHAR,
            community VARCHAR,
            title VARCHAR,
            body VARCHAR,
            matched_keyword VARCHAR,
            score INTEGER,
            num_comments INTEGER,
            url VARCHAR,
            created_utc BIGINT,
            ingested_at TIMESTAMP
        )
    """)


def request_with_backoff(url: str, params: dict, max_retries: int = 3) -> dict | None:
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, params=params, headers=HEADERS, timeout=20)
            if resp.status_code in (422, 429) or resp.status_code >= 500:
                wait_sec = 2 ** (attempt + 1)
                print(f"  [HTTP {resp.status_code}] Backing off for {wait_sec}s...")
                time.sleep(wait_sec)
                continue
            if 400 <= resp.status_code < 500:
                print(f"  [HTTP {resp.status_code} Client Error] {resp.text[:200]}")
                return None
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            wait_sec = 2 ** (attempt + 1)
            print(f"  [Network error: {exc}] Retrying in {wait_sec}s...")
            time.sleep(wait_sec)
    print(f"  [Skipped] Failed after {max_retries} attempts: {url}")
    return None


def insert_post(con: duckdb.DuckDBPyConnection, row: tuple) -> int:
    res = con.execute(
        """
        INSERT INTO bronze_posts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (post_id) DO NOTHING
        RETURNING post_id
        """,
        list(row),
    )
    inserted_row = res.fetchone()
    return 1 if inserted_row is not None else 0


def match_keyword(title: str, body: str) -> str | None:
    combined = f"{title}\n{body}".lower()
    for kw in KEYWORDS:
        if kw in combined:
            return kw
    return None


def fetch_hacker_news(con: duckdb.DuckDBPyConnection) -> int:
    inserted = 0
    endpoint = "https://hn.algolia.com/api/v1/search_by_date"

    for kw in KEYWORDS:
        params = {
            "query": f'"{kw}"',
            "tags": "(story,ask_hn)",
            "hitsPerPage": 50,
        }
        payload = request_with_backoff(endpoint, params)
        if not payload:
            continue

        for hit in payload.get("hits", []):
            obj_id = hit.get("objectID")
            if not obj_id:
                continue

            post_id = f"hn_{obj_id}"
            title = hit.get("title") or ""
            body = hit.get("story_text") or ""
            url = hit.get("url") or f"https://news.ycombinator.com/item?id={obj_id}"

            row = (
                post_id,
                "hackernews",
                "AskHN/Story",
                title,
                body,
                kw,
                int(hit.get("points") or 0),
                int(hit.get("num_comments") or 0),
                url,
                int(hit.get("created_at_i") or 0),
                datetime.now(timezone.utc),
            )
            inserted += insert_post(con, row)

        time.sleep(0.4)

    return inserted


def fetch_reddit_arctic_shift(con: duckdb.DuckDBPyConnection) -> int:
    inserted = 0
    endpoint = "https://arctic-shift.photon-reddit.com/api/posts/search"

    for sub in TARGET_SUBREDDITS:
        before_ts: int | None = None
        scanned = 0

        for page in range(PAGES_PER_SUBREDDIT):
            params: dict = {
                "subreddit": sub,
                "limit": 100,
                "sort": "desc",
            }
            if before_ts is not None:
                params["before"] = before_ts

            payload = request_with_backoff(endpoint, params)
            if not payload:
                break

            posts = payload.get("data", [])
            if not posts:
                break

            scanned += len(posts)
            oldest_ts = None

            for post in posts:
                raw_id = post.get("id")
                created_utc = int(post.get("created_utc") or 0)
                if created_utc > 0 and (oldest_ts is None or created_utc < oldest_ts):
                    oldest_ts = created_utc

                if not raw_id:
                    continue

                title = post.get("title") or ""
                body = post.get("selftext") or ""
                matched_kw = match_keyword(title, body)
                if not matched_kw:
                    continue

                post_id = f"reddit_{raw_id}"
                permalink = post.get("permalink") or f"/r/{sub}/comments/{raw_id}/"

                row = (
                    post_id,
                    "reddit",
                    f"r/{sub}",
                    title,
                    body,
                    matched_kw,
                    int(post.get("score") or 0),
                    int(post.get("num_comments") or 0),
                    f"https://www.reddit.com{permalink}",
                    created_utc,
                    datetime.now(timezone.utc),
                )
                inserted += insert_post(con, row)

            if oldest_ts is None or oldest_ts == before_ts:
                break
            before_ts = oldest_ts
            time.sleep(1.0)

        print(f"    r/{sub}: scanned {scanned} recent posts")

    return inserted


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB_PATH))
    init_db(con)

    print("1/2 Fetching Hacker News threads via Algolia API...")
    hn_new = fetch_hacker_news(con)
    print(f"    -> Inserted {hn_new} new Hacker News posts.")

    print("2/2 Scanning Reddit archives via Arctic Shift (cursor-paginated)...")
    reddit_new = fetch_reddit_arctic_shift(con)
    print(f"    -> Inserted {reddit_new} new Reddit posts.")

    total = con.execute("SELECT COUNT(*) FROM bronze_posts").fetchone()[0]
    print(f"\nComplete! Total unique posts in {DB_PATH.name}: {total}")
    con.close()


if __name__ == "__main__":
    main()
