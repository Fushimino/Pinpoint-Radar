from __future__ import annotations

import re
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import duckdb
import numpy as np
import pandas as pd
import torch
from bertopic import BERTopic
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from transformers import pipeline
from umap import UMAP

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
GOLD_DIR = DATA_DIR / "gold"
DB_PATH = DATA_DIR / "radar.duckdb"

# Strip search-trigger phrases before c-TF-IDF keyword extraction so topics name the
# software domain (e.g., "postman api", "pdf editor") instead of "lightweight alternative"
TRIGGER_PHRASES = [
    r"\bswitched away from\b",
    r"\bsubscription fatigue\b",
    r"\blightweight alternative\b",
    r"\balternative to\b",
    r"\btoo bloated\b",
    r"\bgetting bloated\b",
    r"\bwish there was an app\b",
    r"\bcanceling my subscription\b",
    r"\benshittification\b",
    r"\bpaywall\b",
    r"\bshow hn\b",
    r"\bask hn\b",
]


def strip_trigger_words(text: str) -> str:
    cleaned = text.lower()
    for pat in TRIGGER_PHRASES:
        cleaned = re.sub(pat, " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def compute_frustration_scores(texts: list[str]) -> list[float]:
    """
    Score cluster-level frustration (anger + disgust + sadness) using
    j-hartmann/emotion-english-distilroberta-base (66% single-post eval ceiling;
    aggregated across clusters to cancel single-post noise).
    """
    device = 0 if torch.cuda.is_available() else -1
    emo_pipe = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=None,
        truncation=True,
        max_length=256,
        device=device,
    )
    truncated = [t[:600] for t in texts]
    outputs = emo_pipe(truncated, batch_size=32)

    scores = []
    for dist in outputs:
        prob_map = {item["label"].lower(): float(item["score"]) for item in dist}
        frust = prob_map.get("anger", 0.0) + prob_map.get("disgust", 0.0) + 0.5 * prob_map.get("sadness", 0.0)
        scores.append(round(min(1.0, frust), 4))
    return scores


def main() -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    df = con.execute("SELECT * FROM silver_posts").df()
    con.close()

    # Filter out self-promotional Show HN launches and low-probability posts
    not_promo = ~df["clean_title"].str.lower().str.startswith(("show hn:", "launch hn:"))
    if "pain_prob" in df.columns and df["pain_prob"].notna().sum() > 0:
        pain_df = df[not_promo & (df["pain_prob"] >= 0.52)].copy().reset_index(drop=True)
    else:
        pain_df = df[not_promo].copy().reset_index(drop=True)

    docs_full = (
        pain_df["clean_title"].fillna("") + ". " + pain_df["clean_body"].fillna("")
    ).str.strip().tolist()
    docs_for_keywords = [strip_trigger_words(d) for d in docs_full]

    print(f"1/3 Encoding {len(docs_full)} filtered pain-point posts with all-MiniLM-L6-v2...")
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = embedding_model.encode(docs_full, show_progress_bar=False)

    # Tuned for granular sub-niche discovery on 150–500 post corpora:
    # 'leaf' selection prevents HDBSCAN from merging distinct app domains into one giant cluster
    umap_model = UMAP(
        n_neighbors=10,
        n_components=5,
        min_dist=0.0,
        metric="cosine",
        random_state=42,
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=6,
        min_samples=2,
        metric="euclidean",
        cluster_selection_method="leaf",
        prediction_data=True,
    )
    vectorizer_model = CountVectorizer(ngram_range=(1, 2), stop_words="english", min_df=2)

    topic_model = BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        top_n_words=6,
        calculate_probabilities=False,
        verbose=False,
    )

    # Fit embeddings on full text, extract c-TF-IDF topic names from trigger-stripped text
    topics, _ = topic_model.fit_transform(docs_for_keywords, embeddings=embeddings)
    pain_df["topic_id"] = topics

    print("2/3 Computing DistilRoBERTa frustration intensity across posts...")
    pain_df["frustration_score"] = compute_frustration_scores(docs_full)

    topic_info = topic_model.get_topic_info()
    clean_names = {}
    for _, row in topic_info.iterrows():
        tid = int(row["Topic"])
        if tid == -1:
            clean_names[tid] = "Outlier / Unclustered"
        else:
            parts = str(row["Name"]).split("_")[1:5]
            clean_names[tid] = " · ".join(parts).title()

    pain_df["topic_label"] = pain_df["topic_id"].map(clean_names).fillna("Outlier / Unclustered")

    print("3/3 Aggregating Gold Opportunity Leaderboard...")
    clustered = pain_df[pain_df["topic_id"] != -1].copy()
    now_ts = pd.Timestamp.now(tz="UTC").timestamp()

    agg_rows = []
    for tid, grp in clustered.groupby("topic_id"):
        post_count = int(len(grp))
        avg_score = float(grp["score"].fillna(0).mean())
        total_comments = int(grp["num_comments"].fillna(0).sum())
        mean_frust = float(grp["frustration_score"].mean())

        ages_days = np.maximum(1.0, (now_ts - grp["created_utc"].fillna(now_ts)) / 86400.0)
        recent_share = float((ages_days <= 30.0).mean())

        opp_score = round(
            (np.log1p(post_count) * 25.0)
            + (np.log1p(max(0.0, avg_score) + total_comments * 0.5) * 10.0)
            + (recent_share * 20.0)
            + (mean_frust * 25.0),
            2,
        )

        top_post = grp.sort_values("score", ascending=False).iloc[0]
        agg_rows.append({
            "topic_id": int(tid),
            "topic_label": str(grp["topic_label"].iloc[0]),
            "post_count": post_count,
            "avg_score": round(avg_score, 1),
            "total_comments": total_comments,
            "recent_30d_share": round(recent_share, 2),
            "mean_frustration": round(mean_frust, 3),
            "opportunity_score": opp_score,
            "top_example_title": str(top_post["clean_title"])[:120],
            "top_example_url": str(top_post["url"]),
        })

    gold_topics = pd.DataFrame(agg_rows).sort_values("opportunity_score", ascending=False).reset_index(drop=True)

    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    gold_topics.to_parquet(GOLD_DIR / "gold_topics.parquet", index=False)
    pain_df.to_parquet(GOLD_DIR / "gold_posts.parquet", index=False)

    con_w = duckdb.connect(str(DB_PATH))
    con_w.execute("DROP TABLE IF EXISTS gold_topics")
    con_w.execute("CREATE TABLE gold_topics AS SELECT * FROM gold_topics")
    con_w.close()

    outliers = int((pain_df["topic_id"] == -1).sum())
    print(f"\nClustered {len(pain_df)} posts into {len(gold_topics)} granular niches ({outliers} outliers in topic -1).")
    print("\n=== Top Ranked Software Pain-Point Niches ===")
    print(
        gold_topics[["topic_id", "topic_label", "post_count", "mean_frustration", "opportunity_score"]]
        .head(12)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
