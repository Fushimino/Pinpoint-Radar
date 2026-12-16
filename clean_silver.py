from __future__ import annotations

import html
import re
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import duckdb
import pandas as pd
from datasketch import MinHash, MinHashLSH

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "radar.duckdb"
LABEL_CSV = DATA_DIR / "label_sample.csv"

DELETED_MARKERS = {
    "[removed]",
    "[deleted]",
    "[ removed by moderator ]",
    "[ removed by reddit ]",
}


def clean_text(raw: str) -> str:
    if not raw:
        return ""
    text = html.unescape(raw)
    # Strip HTML tags (common in Hacker News story_text)
    text = re.sub(r"<[^>]+>", " ", text)
    # Strip URLs so shared links don't distort lexical similarity
    text = re.sub(r"https?://\S+", " ", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def make_minhash(text: str, num_perm: int = 128) -> MinHash:
    mh = MinHash(num_perm=num_perm)
    tokens = re.findall(r"\w+", text.lower())
    # Use 3-word shingles to capture phrasing rather than isolated words
    shingles = (
        [" ".join(tokens[i : i + 3]) for i in range(len(tokens) - 2)]
        if len(tokens) >= 3
        else tokens
    )
    for s in shingles:
        mh.update(s.encode("utf-8"))
    return mh


def main() -> None:
    con = duckdb.connect(str(DB_PATH))
    df = con.execute("SELECT * FROM bronze_posts ORDER BY created_utc ASC").df()
    print(f"Loaded {len(df)} rows from bronze_posts.")

    # 1. Clean text and drop removed/stub posts
    df["clean_title"] = df["title"].apply(clean_text)
    df["clean_body"] = df["body"].apply(clean_text)

    valid_mask = (
        ~df["clean_title"].str.lower().isin(DELETED_MARKERS)
        & ~df["clean_body"].str.lower().isin(DELETED_MARKERS)
        & ((df["clean_title"].str.len() + df["clean_body"].str.len()) >= 35)
    )
    df = df[valid_mask].copy().reset_index(drop=True)
    print(f"After removing deleted/short stubs: {len(df)} rows remain.")

    # 2. MinHash + LSH near-duplicate removal (Jaccard >= 0.80)
    lsh = MinHashLSH(threshold=0.80, num_perm=128)
    keep_indices = []
    near_dups = 0

    for idx, row in df.iterrows():
        combined = f"{row['clean_title']} {row['clean_body']}".strip()
        mh = make_minhash(combined)
        matches = lsh.query(mh)
        if matches:
            near_dups += 1
            continue
        lsh.insert(str(idx), mh)
        keep_indices.append(idx)

    silver_df = df.loc[keep_indices].copy().reset_index(drop=True)
    silver_df["is_pain_point"] = None  # Populated after supervised classifier runs
    print(f"Removed {near_dups} near-duplicates via MinHash LSH -> {len(silver_df)} unique Silver posts.")

    # 3. Write Silver table to DuckDB
    con.execute("DROP TABLE IF EXISTS silver_posts")
    con.execute("CREATE TABLE silver_posts AS SELECT * FROM silver_df")

    # 4. Export a stratified 100-row sample for fast manual labeling (if not already created)
    if not LABEL_CSV.exists():
        sample_n = min(100, len(silver_df))
        sample = silver_df.sample(n=sample_n, random_state=42)[
            ["post_id", "source", "community", "matched_keyword", "clean_title", "clean_body"]
        ].copy()
        sample["clean_body"] = sample["clean_body"].str.slice(0, 220)
        sample["label"] = ""  # Fill in 1 = real software pain point/need, 0 = noise/off-topic
        sample.to_csv(LABEL_CSV, index=False)
        print(f"Exported {sample_n} rows to {LABEL_CSV} for ground-truth labeling.")
    else:
        print(f"Keeping existing {LABEL_CSV} untouched.")

    con.close()


if __name__ == "__main__":
    main()
