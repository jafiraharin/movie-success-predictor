"""
Movie Success Predictor
=======================
Predicts whether a movie will be a HIT or a FLOP (classification) and its
likely box-office revenue (regression) from ratings and review text.

Run it:
    pip install pandas numpy scikit-learn scipy
    python movie_success_predictor.py                  # uses built-in demo data
    python movie_success_predictor.py --csv movies.csv # uses your own data

Your CSV needs these columns (names can be changed in the CONFIG section):
    rating        average rating, e.g. 0-10
    votes         number of ratings/votes
    budget        production budget
    review        review text (several reviews can be joined into one string)
    revenue       box-office revenue (what we want to predict)
"""

import argparse
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, classification_report,
                             mean_absolute_error, r2_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ----------------------------- CONFIG ---------------------------------------
RATING_COL, VOTES_COL, BUDGET_COL = "rating", "votes", "budget"
REVIEW_COL, REVENUE_COL = "review", "revenue"
HIT_MULTIPLIER = 2.0   # a movie is a "hit" if revenue >= 2x its budget
RANDOM_STATE = 42
# -----------------------------------------------------------------------------


def make_demo_data(n=1500, seed=RANDOM_STATE):
    """Creates realistic-looking fake data so the project runs out of the box."""
    rng = np.random.default_rng(seed)
    good = ["brilliant", "amazing", "masterpiece", "gripping", "heartfelt",
            "stunning", "hilarious", "fantastic", "powerful", "must-watch"]
    bad = ["boring", "terrible", "predictable", "waste", "dull",
           "awful", "confusing", "forgettable", "weak", "disappointing"]
    filler = ["the", "plot", "acting", "story", "movie", "film", "ending",
              "cast", "script", "visuals", "music", "pacing"]

    quality = rng.normal(0, 1, n)                       # hidden "true quality"
    rating = np.clip(6 + quality * 1.3 + rng.normal(0, 0.4, n), 1, 10)
    votes = np.exp(rng.normal(9 + quality * 0.5, 1.0, n)).astype(int)
    budget = np.exp(rng.normal(16.5, 1.0, n))
    revenue = budget * np.exp(0.9 * quality + rng.normal(0.3, 0.8, n))

    reviews = []
    for q in quality:
        words = list(rng.choice(filler, 8))
        k = rng.integers(2, 6)
        pool = good if q + rng.normal(0, 0.7) > 0 else bad
        words += list(rng.choice(pool, k))
        rng.shuffle(words)
        reviews.append(" ".join(words))

    return pd.DataFrame({RATING_COL: rating.round(1), VOTES_COL: votes,
                         BUDGET_COL: budget.round(0), REVIEW_COL: reviews,
                         REVENUE_COL: revenue.round(0)})


def load_data(path):
    if path:
        df = pd.read_csv(path)
        print(f"Loaded {len(df)} rows from {path}")
    else:
        df = make_demo_data()
        print(f"No CSV given -> using {len(df)} rows of built-in demo data")

    df = df.dropna(subset=[RATING_COL, VOTES_COL, BUDGET_COL, REVENUE_COL])
    df = df[df[BUDGET_COL] > 0].copy()
    df[REVIEW_COL] = df.get(REVIEW_COL, "").fillna("").astype(str)
    df["is_hit"] = (df[REVENUE_COL] >= HIT_MULTIPLIER * df[BUDGET_COL]).astype(int)
    return df.reset_index(drop=True)


class MovieModel:
    """Turns ratings + review text into features and trains two models."""

    def __init__(self):
        self.tfidf = TfidfVectorizer(max_features=300, stop_words="english",
                                     ngram_range=(1, 2))
        self.scaler = StandardScaler()
        self.clf = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)
        self.reg = RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE)

    def _numeric(self, df):
        return np.column_stack([
            df[RATING_COL],
            np.log1p(df[VOTES_COL]),
            np.log1p(df[BUDGET_COL]),
        ])

    def _features(self, df, fit=False):
        if fit:
            text = self.tfidf.fit_transform(df[REVIEW_COL])
            nums = self.scaler.fit_transform(self._numeric(df))
        else:
            text = self.tfidf.transform(df[REVIEW_COL])
            nums = self.scaler.transform(self._numeric(df))
        return hstack([text, csr_matrix(nums)]).tocsr()

    def fit(self, df):
        X = self._features(df, fit=True)
        self.clf.fit(X, df["is_hit"])
        self.reg.fit(X, np.log1p(df[REVENUE_COL]))   # log scale tames huge values
        return self

    def predict(self, df):
        X = self._features(df)
        prob = self.clf.predict_proba(X)[:, 1]
        revenue = np.expm1(self.reg.predict(X))
        return prob, revenue


def evaluate(model, test):
    prob, rev = model.predict(test)
    pred = (prob >= 0.5).astype(int)
    print("\n=== HIT / FLOP CLASSIFIER ===")
    print(f"Accuracy: {accuracy_score(test['is_hit'], pred):.3f}")
    print(classification_report(test["is_hit"], pred, target_names=["flop", "hit"]))
    print("=== REVENUE REGRESSOR ===")
    print(f"R^2 (log revenue): {r2_score(np.log1p(test[REVENUE_COL]), np.log1p(rev)):.3f}")
    print(f"Mean absolute error: ${mean_absolute_error(test[REVENUE_COL], rev):,.0f}")


def show_top_words(model, n=8):
    """Shows which review words push predictions toward hit or flop."""
    words = model.tfidf.get_feature_names_out()
    imp = model.clf.feature_importances_[:len(words)]
    top = np.argsort(imp)[::-1][:n]
    print("\nMost influential review words:", ", ".join(words[top]))


def predict_new_movie(model, rating, votes, budget, review):
    row = pd.DataFrame({RATING_COL: [rating], VOTES_COL: [votes],
                        BUDGET_COL: [budget], REVIEW_COL: [review]})
    prob, rev = model.predict(row)
    verdict = "HIT" if prob[0] >= 0.5 else "FLOP"
    print(f"\nPrediction -> {verdict} (hit probability {prob[0]:.0%}), "
          f"estimated revenue ${rev[0]:,.0f}")


def main():
    ap = argparse.ArgumentParser(description="Predict movie success")
    ap.add_argument("--csv", help="path to your movies CSV (optional)")
    args = ap.parse_args()

    df = load_data(args.csv)
    print(f"Hit rate in data: {df['is_hit'].mean():.0%}")

    train, test = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE,
                                   stratify=df["is_hit"])
    model = MovieModel().fit(train)
    evaluate(model, test)
    show_top_words(model)

    # ---- Try it on new movies ----
    print("\n=== TRY NEW MOVIES ===")
    predict_new_movie(model, 8.2, 250_000, 40_000_000,
                      "brilliant gripping story with stunning visuals, a masterpiece")
    predict_new_movie(model, 4.1, 3_000, 60_000_000,
                      "boring predictable plot, a waste of a talented cast")


if __name__ == "__main__":
    main()
