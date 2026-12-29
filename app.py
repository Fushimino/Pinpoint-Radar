from __future__ import annotations

from html import escape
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
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&display=swap');
      .stApp, .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label,
      .stApp button, .stApp input { font-family: 'DM Sans', system-ui, sans-serif; }
      [data-testid="stHeader"] { background: transparent; }
      .block-container { max-width: 1200px; padding-top: 4rem; padding-bottom: 3rem; }
      .radar-title { font-size: clamp(2.4rem, 6vw, 3.8rem); font-weight: 700;
                     letter-spacing: -0.035em; line-height: 1.05; margin: 0; padding: 0; }
      .radar-subtitle { color: #a3a3a3; font-size: 1.05rem; margin: .5rem 0 0; }
      .st-key-kpi_row div[data-testid="stMetric"] {
        background: #1c1c1c; border: 1px solid #2a2a2a;
        border-radius: 16px; padding: 16px 18px; }
      .nv-row { display: flex; gap: 16px; overflow-x: auto; padding: 4px 2px 18px;
                scroll-snap-type: x mandatory; }
      a.nv-card { flex: 0 0 270px; min-height: 250px; scroll-snap-align: start;
        display: flex; flex-direction: column; gap: 10px; padding: 18px;
        border-radius: 16px; border: 1px solid #2a2a2a; background: #1c1c1c;
        color: #f5f5f5 !important; text-decoration: none !important; }
      a.nv-card:hover, a.nv-card:focus-visible { border-color: #f5f5f5; }
      .nv-score { font-size: 2.4rem; font-weight: 700; line-height: 1; }
      .nv-title { font-weight: 700; font-size: 1.1rem; line-height: 1.3; margin-top: auto; }
      .nv-example, .nv-meta { color: #a3a3a3; font-size: .85rem; line-height: 1.4; }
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


def niche_row(topics: pd.DataFrame) -> None:
    cards = []
    for _, t in topics.iterrows():
        url = str(t["top_example_url"])
        url = url if url.startswith(("https://", "http://")) else "#"
        text = lambda v: escape(str(v)).replace("$", "&#36;")
        cards.append(
            f'<a class="nv-card" href="{escape(url)}" target="_blank" rel="noopener">'
            f'<span class="nv-score">{t["opportunity_score"]:.1f}</span>'
            f'<span class="nv-meta">{int(t["post_count"])} posts</span>'
            f'<span class="nv-title">{text(t["topic_label"])}</span>'
            f'<span class="nv-example">{text(t["top_example_title"])}</span></a>'
        )
    st.markdown(f'<div class="nv-row">{"".join(cards)}</div>', unsafe_allow_html=True)


def main() -> None:
    st.html(
        """
        <div style="margin-bottom: 1.25rem;">
          <h1 class="radar-title">Pinpoint Radar</h1>
          <p class="radar-subtitle">
            Software complaints from Hacker News and Reddit, ranked by opportunity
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
        niche_row(filtered_topics.head(8))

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
