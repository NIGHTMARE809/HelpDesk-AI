
import csv
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ENCODED_DIR = ROOT / "dataset" / "customer_support" / "encoded"
VOCAB_FILE = ROOT / "dataset" / "customer_support" / "processed" / "vocab.json"

with VOCAB_FILE.open("r", encoding="utf-8") as file:
    vocab = json.load(file)

PAD_ID = vocab["word_to_index"]["<PAD>"]
SOS_ID = vocab["word_to_index"]["<SOS>"]
EOS_ID = vocab["word_to_index"]["<EOS>"]

MAX_LENGTH = 30

files = [
    "train_encoded.csv",
    "validation_encoded.csv",
    "test_encoded.csv"
]

for filename in files:
    path = ENCODED_DIR / filename

    with path.open("r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    print(f"\nChecking {filename}")
    print("-" * 35)
    print("Examples:", len(rows))

    for row in rows[:5]:
        inputs = ast.literal_eval(row["input_ids"])
        targets = ast.literal_eval(row["target_ids"])

        assert len(inputs) == MAX_LENGTH
        assert len(targets) == MAX_LENGTH

        assert EOS_ID in inputs
        assert targets[0] == SOS_ID
        assert EOS_ID in targets

        assert all(isinstance(x, int) for x in inputs)
        assert all(isinstance(x, int) for x in targets)

        assert all(0 <= x < vocab["vocab_size"] for x in inputs)
        assert all(0 <= x < vocab["vocab_size"] for x in targets)

    print("Sequence length: 30")
    print("Special tokens: valid")
    print("Token IDs: valid")

print("\nEncoding verification completed!")
