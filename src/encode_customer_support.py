
import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "dataset" / "customer_support"
PROCESSED_DIR = DATASET_DIR / "processed"
ENCODED_DIR = DATASET_DIR / "encoded"

VOCAB_FILE = PROCESSED_DIR / "vocab.json"

MAX_LENGTH = 30

ENCODED_DIR.mkdir(parents=True, exist_ok=True)

# Load vocabulary
with VOCAB_FILE.open("r", encoding="utf-8") as file:
    vocabulary = json.load(file)

word_to_index = vocabulary["word_to_index"]

PAD_ID = word_to_index["<PAD>"]
SOS_ID = word_to_index["<SOS>"]
EOS_ID = word_to_index["<EOS>"]
UNK_ID = word_to_index["<UNK>"]


def tokenize(sentence):
    import re
    return re.findall(r"\b\w+\b|[^\w\s]", sentence.lower())


def encode_sentence(sentence, add_sos=False):
    tokens = tokenize(sentence)

    if add_sos:
        ids = [SOS_ID]
    else:
        ids = []

    ids.extend([
        word_to_index.get(token, UNK_ID)
        for token in tokens
    ])

    ids.append(EOS_ID)

    # Keep sequence within maximum length
    ids = ids[:MAX_LENGTH]

    # Ensure EOS remains at the end
    ids[-1] = EOS_ID

    # Padding
    while len(ids) < MAX_LENGTH:
        ids.append(PAD_ID)

    return ids


def encode_file(input_name, output_name):
    input_file = DATASET_DIR / input_name
    output_file = ENCODED_DIR / output_name

    encoded_rows = []

    with input_file.open("r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            question_ids = encode_sentence(
                row["question"],
                add_sos=False
            )

            answer_ids = encode_sentence(
                row["answer"],
                add_sos=True
            )

            encoded_rows.append({
                "input_ids": question_ids,
                "target_ids": answer_ids
            })

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=["input_ids", "target_ids"]
        )

        writer.writeheader()

        for row in encoded_rows:
            writer.writerow({
                "input_ids": json.dumps(row["input_ids"]),
                "target_ids": json.dumps(row["target_ids"])
            })

    print(f"{output_name}: {len(encoded_rows)} examples encoded.")


if __name__ == "__main__":
    encode_file("train.csv", "train_encoded.csv")
    encode_file("validation.csv", "validation_encoded.csv")
    encode_file("test.csv", "test_encoded.csv")

    print("\nEncoding completed successfully!")
