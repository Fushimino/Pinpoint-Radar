# Pinpoint Radar

Find underserved software niches in what people complain about.

Pinpoint Radar collects frustrated posts from Hacker News and Reddit, groups them into niches, ranks each one, and links back to the original threads.

**[Open the live dashboard](https://pinpoint-radar-brpvwj8voqwwnmdcs6fci5.streamlit.app/)**

## What you can do

- **Overview:** see headline numbers and the top niches.
- **Leaderboard:** compare every niche side by side.
- **Evidence:** read the posts behind a niche.

## How it works

| Stage | Script | What happens |
| --- | --- | --- |
| Bronze | `ingest.py` | Searches Hacker News (Algolia API) and r/selfhosted, r/software, r/macapps and r/Productivity (Arctic Shift archive) for phrases such as "too bloated" or "alternative to" |
| Silver | `clean_silver.py` | Cleans text, drops deleted or very short posts, and removes near-duplicates with MinHash LSH |
| Filter | `train_filter.py` | Trains TF-IDF + logistic regression on hand-labeled posts to separate real complaints from noise |
| Gold | `cluster_gold.py` | Clusters complaints with BERTopic (`all-MiniLM-L6-v2`, UMAP, HDBSCAN), scores emotion, and ranks the niches |
| Dashboard | `app.py` | Reads the Gold Parquet files with DuckDB in Streamlit |

## Opportunity score

Each niche's score adds up:

- `25 × ln(1 + post count)`
- `10 × ln(1 + average upvotes + 0.5 × total comments)`
- `20 × share of posts from the last 30 days`
- `25 × mean frustration` (anger + disgust + half of sadness, capped at 1)

It is a way to sort ideas, not proof of demand. Read the threads and talk to users before building.

## Run it

The repo includes Gold data, so you can start the dashboard right away (Python 3.11):

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

To rebuild the data:

```bash
pip install -r requirements-ml.txt
python ingest.py
python clean_silver.py
python train_filter.py
python cluster_gold.py
```

The first run downloads the two language models.

## Weekly refresh

GitHub Actions runs the pipeline every Sunday at 00:00 UTC, or on demand, and commits the new Parquet files. The raw DuckDB database is not committed, so each scheduled run starts from a fresh fetch.

## Labeling

`data/label_sample.csv` holds the training labels: `1` for a real software pain point, `0` for noise. Add more rows to improve the filter.
