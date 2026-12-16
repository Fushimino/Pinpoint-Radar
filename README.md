# Software Pain-Point & Bloatware Sentiment Radar

An end-to-end automated NLP and data engineering pipeline that discovers underserved software niches from **Hacker News** and **Reddit**, scores user frustration, and serves a live interactive leaderboard.

## Architecture (Medallion Pattern)
1. **Bronze (`ingest.py`):** Idempotent ingestion (`ON CONFLICT DO NOTHING` + `RETURNING`) from the Hacker News Algolia API and Arctic Shift Reddit archive into **DuckDB** (`445` raw posts).
2. **Silver (`clean_silver.py` & `train_filter.py`):** HTML/stub removal, **MinHash + LSH** near-duplicate filtering (`Jaccard >= 0.80`), and a 5-fold cross-validated **TF-IDF + Logistic Regression** classifier trained on 100 human-labeled examples (`385` unique Silver posts -> `212` actionable complaints).
3. **Gold (`cluster_gold.py`):** Semantic embeddings (`all-MiniLM-L6-v2`), **UMAP + HDBSCAN (`leaf` selection)** clustering into `13` software niches (`16.5%` outlier isolation), and cluster-level frustration scoring via `j-hartmann/emotion-english-distilroberta-base` (aggregated at the cluster level to mitigate its documented 66% single-post evaluation accuracy ceiling).
4. **Serving & Automation (`app.py` & GitHub Actions):** Decoupled **Streamlit** dashboard reading pre-aggregated **Parquet** artifacts via in-memory DuckDB (`<200 MB` RAM footprint, well below Community Cloud 690 MB floor), refreshed weekly via GitHub Actions.

## Quickstart
- Create a virtual environment and run `pip install -r requirements-ml.txt`
- Run `python ingest.py && python clean_silver.py && python train_filter.py && python cluster_gold.py`
- Launch the dashboard with `streamlit run app.py --server.headless=true`
