
import csv
from pathlib import Path
from collections import Counter

folder = Path(__file__).parent

files = [
    "customer_support.csv",
    "train.csv",
    "validation.csv",
    "test.csv"
]

for filename in files:
    path = folder / filename

    with path.open("r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    questions = [row["question"].strip().lower() for row in rows]
    answers = [row["answer"].strip() for row in rows]

    empty_questions = sum(not q for q in questions)
    empty_answers = sum(not a for a in answers)
    duplicate_questions = len(questions) - len(set(questions))

    print(f"\nChecking: {filename}")
    print("-" * 35)
    print("Total rows:", len(rows))
    print("Empty questions:", empty_questions)
    print("Empty answers:", empty_answers)
    print("Duplicate questions:", duplicate_questions)

    categories = Counter(row["category"] for row in rows)

    print("\nCategory distribution:")
    for category, count in categories.items():
        print(f"{category}: {count}")

print("\nDataset inspection completed!")
