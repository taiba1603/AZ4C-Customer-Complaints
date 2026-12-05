
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report

from reviews import load_reviews

reviews = [
    row for row in load_reviews()
    if row["theme"].strip() and row["sentiment"].strip()
]

texts = [row["text"] for row in reviews]
themes = [row["theme"] for row in reviews]
sentiments = [row["sentiment"] for row in reviews]


def test_model(labels, name):
    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.20,
        random_state=42,
        stratify=labels
    )

    features = FeatureUnion([
        ("word", TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            sublinear_tf=True
        )),
        ("char", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=2,
            sublinear_tf=True
        ))
    ])

    model = Pipeline([
        ("features", features),
        ("classifier", LinearSVC(
            C=1.0,
            class_weight="balanced"
        ))
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"\n===== {name} =====")
    print("Accuracy:", round(accuracy_score(y_test, predictions) * 100, 2), "%")
    print(classification_report(y_test, predictions, zero_division=0))


test_model(themes, "THEME - LinearSVC")
test_model(sentiments, "SENTIMENT - LinearSVC")
