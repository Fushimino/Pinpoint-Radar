from __future__ import annotations

from pathlib import Path
import duckdb
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
GOLD_DIR = BASE_DIR / "data" / "gold"
TOPICS_PARQUET = GOLD_DIR / "gold_topics.parquet"
POSTS_PARQUET = GOLD_DIR / "gold_posts.parquet"

st.set_page_config(
    page_title="Software Pain-Point Radar",
    page_icon="📡",
    layout="wide",
)


@st.cache_data(max_entries=5, ttl=3600)
def load_gold_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    con = duckdb.connect(":memory:")
    topics_df = con.execute(f"SELECT * FROM read_parquet('{TOPICS_PARQUET.as_posix()}')").df()
    posts_df = con.execute(
        f"""
        SELECT post_id, source, community, clean_title, clean_body,
               matched_keyword, score, num_comments, url, created_utc,
               pain_prob, topic_id, topic_label, frustration_score
        FROM read_parquet('{POSTS_PARQUET.as_posix()}')
        """
    ).df()
    con.close()
    return topics_df, posts_df


def main() -> None:
    st.title("📡 Software Pain-Point & Bloatware Sentiment Radar")
    st.caption(
        "Automated NLP opportunity discovery across Hacker News & Reddit "
        "(Medallion Bronze→Silver→Gold pipeline · DuckDB + BERTopic + DistilRoBERTa)"
    )

    if not TOPICS_PARQUET.exists() or not POSTS_PARQUET.exists():
        st.error("Gold Parquet artifacts not found. Run `ingest.py`, `clean_silver.py`, `train_filter.py`, and `cluster_gold.py` first.")
        return

    topics_df, posts_df = load_gold_tables()

    # Sidebar filters
    st.sidebar.header("Filter Signals")
    min_posts = st.sidebar.slider("Minimum posts per niche", min_value=3, max_value=25, value=5)
    source_filter = st.sidebar.multiselect(
        "Data sources",
        options=sorted(posts_df["source"].unique().tolist()),
        default=sorted(posts_df["source"].unique().tolist()),
    )

    filtered_posts = posts_df[posts_df["source"].isin(source_filter)].copy()
    filtered_topics = topics_df[topics_df["post_count"] >= min_posts].copy()

    # Top KPI row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Actionable Pain Points", f"{len(filtered_posts):,}")
    c2.metric("Discovered Niches", f"{len(filtered_topics):,}")
    top_niche = filtered_topics.iloc[0]["topic_label"] if len(filtered_topics) else "N/A"
    c3.metric("Top Opportunity Niche", top_niche)
    avg_frust = filtered_topics["mean_frustration"].mean() if len(filtered_topics) else 0.0
    c4.metric("Mean Cluster Frustration", f"{avg_frust:.2f}")

    st.divider()

    # Opportunity Leaderboard
    st.subheader("🏆 Ranked Software Opportunity Leaderboard")
    st.dataframe(
        filtered_topics[
            [
                "topic_label",
                "opportunity_score",
                "post_count",
                "avg_score",
                "total_comments",
                "recent_30d_share",
                "mean_frustration",
                "top_example_title",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    # Evidence Drawer: Inspect underlying user complaints for any niche
    st.subheader("🔍 Niche Evidence Drawer")
    if len(filtered_topics) == 0:
        st.info("Lower the 'Minimum posts per niche' slider to inspect clusters.")
        return

    selected_label = st.selectbox(
        "Select a software niche to inspect real user complaints:",
        options=filtered_topics["topic_label"].tolist(),
    )
    selected_tid = int(filtered_topics[filtered_topics["topic_label"] == selected_label].iloc[0]["topic_id"])

    niche_posts = (
        filtered_posts[filtered_posts["topic_id"] == selected_tid]
        .sort_values("score", ascending=False)
        .head(10)
    )

    for _, row in niche_posts.iterrows():
        with st.container(border=True):
            st.markdown(f"**[{row['clean_title']}]({row['url']})**")
            st.caption(
                f"{row['source']} ({row['community']}) · ▲ {row['score']} · "
                f"💬 {row['num_comments']} · Frustration: {row['frustration_score']:.2f} · "
                f"Trigger: `{row['matched_keyword']}`"
            )
            if pd.notna(row["clean_body"]) and str(row["clean_body"]).strip():
                st.write(str(row["clean_body"])[:320] + ("..." if len(str(row["clean_body"])) > 320 else ""))


if __name__ == "__main__":
    main()
