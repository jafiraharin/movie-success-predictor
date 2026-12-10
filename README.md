# Movie Success Predictor

A Python machine learning project that predicts whether a movie will be a **hit or a flop**, and estimates its **box-office revenue**, from ratings, votes, budget and review text.

## Run in your browser

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/movie-success-predictor/blob/main/movie_success_predictor.ipynb)

Replace `YOUR-USERNAME` in the link above with your GitHub username. Click the badge, then choose **Runtime > Run all**.

## How it works

1. **Define success:** a movie is a hit if its revenue is at least 2x its budget (change `HIT_MULTIPLIER` in the script).
2. **Build features:** rating, log of votes, log of budget, plus TF-IDF word features from the review text.
3. **Train two models:** a random forest classifier (hit or flop) and a random forest regressor (revenue, trained on a log scale).
4. **Evaluate and predict:** prints accuracy, precision/recall, R² and mean absolute error, then scores new example movies.

## Run it

```
pip install -r requirements.txt
python movie_success_predictor.py
```

With no arguments it runs on built-in synthetic demo data, so no input is needed.

To use your own data:

```
python movie_success_predictor.py --csv movies.csv
```

The CSV needs these columns: `rating`, `votes`, `budget`, `review`, `revenue`. Column names can be changed in the `CONFIG` section at the top of the script.

## Sample results (demo data)

| Metric | Value |
|---|---|
| Hit/flop accuracy | about 80% |
| R² on log revenue | about 0.72 |

The demo data is synthetic, so results on real movie data will differ.

## Predict a new movie

Edit the `predict_new_movie(...)` lines at the bottom of the script:

```python
predict_new_movie(model, 7.5, 120_000, 25_000_000, "funny and heartfelt, great cast")
```

## Tech used

Python, pandas, NumPy, scikit-learn, SciPy.

## Note

Ratings and votes are only known after release, so the model predicts success from early audience reaction. For pre-release prediction, remove those columns and rely on budget and critic or early review text.
