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
    page_title="Pinpoint Radar",
    page_icon="◎",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.html(
    """
    <style>
      html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", "Inter", sans-serif;
        letter-spacing: -0.01em;
      }
      .block-container {
        padding-top: 2.25rem;
        padding-bottom: 3rem;
        max-width: 960px;
      }
      .st-key-kpi_row div[data-testid="stMetric"] {
        background: #1C1C1E;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 16px 18px;
      }
      .radar-kicker {
        color: #8E8E93;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 0.35rem;
      }
      .radar-title {
        color: #F5F5F7;
        font-size: 2rem;
        font-weight: 600;
        letter-spacing: -0.03em;
        margin: 0 0 0.25rem 0;
        line-height: 1.15;
      }
      .radar-subtitle {
        color: #A1A1A6;
        font-size: 0.95rem;
        margin: 0;
      }
      .niche-score {
        color: #0A84FF;
        font-size: 1.25rem;
        font-weight: 600;
        text-align: right;
      }
    </style>
    """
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
    st.html(
        """
        <div style="margin-bottom: 1.25rem;">
          <div class="radar-kicker">Opportunity Index</div>
          <h1 class="radar-title">Pinpoint Radar</h1>
          <p class="radar-subtitle">
            Hacker News &amp; Reddit pain points · DuckDB, BERTopic &amp; DistilRoBERTa
          </p>
        </div>
        """
    )

    if not TOPICS_PARQUET.exists() or not POSTS_PARQUET.exists():
        st.error(
            "Gold Parquet artifacts not found. Run `ingest.py`, `clean_silver.py`, "
            "`train_filter.py`, and `cluster_gold.py` first."
        )
        return

    topics_df, posts_df = load_gold_tables()

    # Segmented navigation modeled after clean account/settings tabs
    active_tab = st.segmented_control(
        "Section",
        options=["Overview", "Leaderboard", "Evidence"],
        default="Overview",
        label_visibility="collapsed",
    )

    # Compact inline filter bar (keeps sidebar collapsed by default)
    source_options = sorted(posts_df["source"].unique().tolist())
    col_src, col_min = st.columns([2, 1])
    with col_src:
        source_filter = st.multiselect(
            "Sources",
            options=source_options,
            default=source_options,
            label_visibility="collapsed",
        )
    with col_min:
        min_posts = st.slider(
            "Min posts per niche",
            min_value=3,
            max_value=25,
            value=5,
            label_visibility="collapsed",
        )

    active_sources = source_filter if source_filter else source_options
    filtered_posts = posts_df[posts_df["source"].isin(active_sources)].copy()
    filtered_topics = topics_df[topics_df["post_count"] >= min_posts].copy()

    st.divider()

    if active_tab == "Overview":
        with st.container(key="kpi_row"):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Actionable Posts", f"{len(filtered_posts):,}")
            c2.metric("Niches", f"{len(filtered_topics):,}")
            top_niche = filtered_topics.iloc[0]["topic_label"] if len(filtered_topics) else "N/A"
            c3.metric("Top Niche", top_niche)
            avg_frust = filtered_topics["mean_frustration"].mean() if len(filtered_topics) else 0.0
            c4.metric("Avg Frustration", f"{avg_frust:.2f}")

        st.subheader("Top Niches")
        for _, topic in filtered_topics.head(5).iterrows():
            with st.container(border=True):
                left, right = st.columns([4, 1])
                with left:
                    st.markdown(f"**{topic['topic_label']}**")
                    st.caption(str(topic["top_example_title"]))
                with right:
                    st.html(f"<div class='niche-score'>{topic['opportunity_score']:.1f}</div>")
                    st.caption(f"{int(topic['post_count'])} posts")

    elif active_tab == "Leaderboard":
        st.subheader("Ranked Software Opportunities")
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

    else:
        st.subheader("Evidence Drawer")
        if len(filtered_topics) == 0:
            st.info("Lower the minimum posts slider to inspect clusters.")
            return

        selected_label = st.selectbox(
            "Select a software niche",
            options=filtered_topics["topic_label"].tolist(),
            label_visibility="collapsed",
        )
        selected_tid = int(
            filtered_topics[filtered_topics["topic_label"] == selected_label].iloc[0]["topic_id"]
        )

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
                    body = str(row["clean_body"])
                    st.write(body[:320] + ("..." if len(body) > 320 else ""))


if __name__ == "__main__":
    main()
