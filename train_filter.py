from __future__ import annotations

import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import duckdb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "radar.duckdb"
LABEL_CSV = DATA_DIR / "label_sample.csv"


def main() -> None:
    labeled = pd.read_csv(LABEL_CSV)
    labeled = labeled[labeled["label"].isin([0, 1])].copy()
    if len(labeled) < 30:
        raise ValueError(f"Found only {len(labeled)} labeled rows in {LABEL_CSV}. Label at least 50–100 rows first.")

    X_train = (labeled["clean_title"].fillna("") + " " + labeled["clean_body"].fillna("")).str.strip()
    y_train = labeled["label"].astype(int)

    # Classic linear NLP baseline: word + bigram TF-IDF + L2-regularized Logistic Regression
    clf = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, stop_words="english", sublinear_tf=True)),
        ("lr", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = cross_val_predict(clf, X_train, y_train, cv=cv)

    print("=== 5-Fold Cross-Validation Report (TF-IDF + Logistic Regression) ===")
    print(classification_report(y_train, oof_preds, target_names=["Noise (0)", "Pain Point (1)"]))

    # Fit on all labeled examples and score the entire Silver table
    clf.fit(X_train, y_train)

    con = duckdb.connect(str(DB_PATH))
    silver_df = con.execute("SELECT * FROM silver_posts").df()
    X_all = (silver_df["clean_title"].fillna("") + " " + silver_df["clean_body"].fillna("")).str.strip()

    silver_df["pain_prob"] = np.round(clf.predict_proba(X_all)[:, 1], 4)
    silver_df["is_pain_point"] = (silver_df["pain_prob"] >= 0.50).astype(int)

    con.execute("DROP TABLE IF EXISTS silver_posts")
    con.execute("CREATE TABLE silver_posts AS SELECT * FROM silver_df")

    kept = int(silver_df["is_pain_point"].sum())
    print(f"Filtered Silver dataset: {kept} / {len(silver_df)} posts classified as actionable pain points.")
    con.close()


if __name__ == "__main__":
    main()
