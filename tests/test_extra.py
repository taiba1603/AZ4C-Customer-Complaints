
from reviews import weekly_report


def make_review(day, theme, sentiment, text):
    return {
        "date": f"2026-10-{day:02d}",
        "text": text,
        "theme": theme,
        "sentiment": sentiment,
    }


def test_empty_week_returns_empty_list():
    assert weekly_report([], "2026-10-05") == []


def test_only_positive_reviews_returns_empty_list():
    reviews = [
        make_review(5, "price", "positive", "Good price"),
        make_review(6, "cold_food", "positive", "Food was nice"),
    ]

    assert weekly_report(reviews, "2026-10-05") == []


def test_week_boundary_is_inclusive():
    reviews = [
        make_review(5, "price", "negative", "Start day"),
        make_review(11, "cold_food", "negative", "Last day"),
        make_review(12, "wrong_item", "negative", "Outside week"),
    ]

    result = weekly_report(reviews, "2026-10-05")

    assert [x["theme"] for x in result] == ["cold_food", "price"]


def test_same_count_uses_alphabetical_order():
    reviews = [
        make_review(5, "price", "negative", "Price issue"),
        make_review(5, "app_issue", "negative", "App issue"),
        make_review(5, "cold_food", "negative", "Cold food"),
    ]

    result = weekly_report(reviews, "2026-10-05")

    assert [x["theme"] for x in result] == [
        "app_issue",
        "cold_food",
        "price",
    ]


def test_earliest_example_when_input_is_unsorted():
    reviews = [
        make_review(8, "late_delivery", "negative", "Later complaint"),
        make_review(5, "late_delivery", "negative", "Earlier complaint"),
    ]

    result = weekly_report(reviews, "2026-10-05")

    assert result[0]["example"] == "Earlier complaint"
