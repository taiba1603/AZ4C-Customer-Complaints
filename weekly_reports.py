
from collections import defaultdict
from reviews import load_reviews, weekly_report


def main():
    reviews = load_reviews()

    # Group review dates by week (Monday to Sunday).
    weeks = defaultdict(list)

    for review in reviews:
        review_date = review["date"]
        from datetime import date, timedelta

        current_date = date.fromisoformat(review_date)
        week_start = current_date - timedelta(days=current_date.weekday())

        weeks[week_start.isoformat()].append(review)

    # Print the report for every week.
    for week_start in sorted(weeks):
        print(f"\n{'=' * 50}")
        print(f"Weekly report starting: {week_start}")
        print("=" * 50)

        report = weekly_report(weeks[week_start], week_start)

        if not report:
            print("No negative complaints found.")
            continue

        for item in report:
            print(f"\nTheme: {item['theme']}")
            print(f"Count: {item['count']}")
            print(f"Example: {item['example']}")


if __name__ == "__main__":
    main()
