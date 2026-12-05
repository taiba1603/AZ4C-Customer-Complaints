
"""Theme and sentiment classification for TiffinRocket reviews."""

from __future__ import annotations

import csv
from collections import Counter
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

THEMES = (
    "late_delivery",
    "cold_food",
    "wrong_item",
    "rude_staff",
    "price",
    "app_issue",
    "other",
)

SENTIMENTS = ("positive", "negative", "neutral")

DATA = Path(__file__).resolve().parents[1] / "data" / "reviews.csv"


def load_reviews(path: str | Path = DATA) -> list[dict]:
    """Load all reviews from the CSV file."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def make_model():
    """Create a model using both word and character patterns."""
    features = FeatureUnion([
        ("word", TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )),
        ("char", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=2,
            sublinear_tf=True,
        )),
    ])

    return Pipeline([
        ("features", features),
        ("classifier", LinearSVC(
            C=1.0,
            class_weight="balanced",
        )),
    ])


@lru_cache(maxsize=1)
def train_models():
    """Train theme and sentiment models using labelled reviews."""
    rows = [
        row for row in load_reviews()
        if row["theme"].strip() and row["sentiment"].strip()
    ]

    if not rows:
        raise ValueError(
            "No labelled reviews found. Run data/generate.py first."
        )

    texts = [row["text"] for row in rows]
    themes = [row["theme"] for row in rows]
    sentiments = [row["sentiment"] for row in rows]

    theme_model = make_model()
    sentiment_model = make_model()

    theme_model.fit(texts, themes)
    sentiment_model.fit(texts, sentiments)

    return theme_model, sentiment_model


def classify(texts: list[str]) -> list[dict]:
    """Predict the theme and sentiment for every review."""
    if not texts:
        return []

    theme_model, sentiment_model = train_models()

    theme_predictions = theme_model.predict(texts)
    sentiment_predictions = sentiment_model.predict(texts)

    results = []

    for theme, sentiment in zip(
        theme_predictions, sentiment_predictions
    ):
        results.append({
            "theme": str(theme),
            "sentiment": str(sentiment),
        })

    return results



def weekly_report(reviews: list[dict], week_start: str) -> list[dict]:
    """Return the top three negative complaint themes for a week."""
    start = date.fromisoformat(week_start)
    end = start + timedelta(days=6)

    weekly_rows = []
    missing_rows = []
    missing_positions = []

    for index, review in enumerate(reviews):
        review_date = date.fromisoformat(review["date"])

        if start <= review_date <= end:
            weekly_rows.append((index, review))

            if not (
                review.get("theme", "").strip()
                and review.get("sentiment", "").strip()
            ):
                missing_rows.append(review["text"])
                missing_positions.append(index)

    predictions = classify(missing_rows)
    predicted_by_index = dict(zip(missing_positions, predictions))

    counts = Counter()
    earliest_examples = {}

    for index, review in weekly_rows:
        if (
            review.get("theme", "").strip()
            and review.get("sentiment", "").strip()
        ):
            theme = review["theme"]
            sentiment = review["sentiment"]
        else:
            prediction = predicted_by_index[index]
            theme = prediction["theme"]
            sentiment = prediction["sentiment"]

        if sentiment != "negative" or theme == "other":
            continue

        counts[theme] += 1

        # Save the earliest review by date.
        current_date = date.fromisoformat(review["date"])

        if (
            theme not in earliest_examples
            or current_date < earliest_examples[theme][0]
        ):
            earliest_examples[theme] = (
                current_date,
                index,
                review["text"],
            )

    top_themes = sorted(
        counts,
        key=lambda theme: (-counts[theme], theme),
    )[:3]

    return [
        {
            "theme": theme,
            "count": counts[theme],
            "example": earliest_examples[theme][2],
        }
        for theme in top_themes
    ]
