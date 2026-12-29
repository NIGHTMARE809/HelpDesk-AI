
import json
import re
from collections import Counter
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "dataset" / "customer_support"
OUTPUT_DIR = DATASET_DIR / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = DATASET_DIR / "train.csv"
VOCAB_FILE = OUTPUT_DIR / "vocab.json"

# Special tokens
PAD_TOKEN = "<PAD>"
SOS_TOKEN = "<SOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"

SPECIAL_TOKENS = [
    PAD_TOKEN,
    SOS_TOKEN,
    EOS_TOKEN,
    UNK_TOKEN
]

MIN_FREQUENCY = 1


def tokenize(sentence):
    """Convert a sentence into lowercase word tokens."""
    return re.findall(r"\b\w+\b|[^\w\s]", sentence.lower())


def build_vocabulary():
    counter = Counter()

    # Read training data only to avoid data leakage
    import csv

    with TRAIN_FILE.open("r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            counter.update(tokenize(row["question"]))
            counter.update(tokenize(row["answer"]))

    # Start with special tokens
    word_to_index = {
        token: index
        for index, token in enumerate(SPECIAL_TOKENS)
    }

    # Add remaining words
    for word, frequency in counter.most_common():
        if frequency >= MIN_FREQUENCY and word not in word_to_index:
            word_to_index[word] = len(word_to_index)

    index_to_word = {
        str(index): word
        for word, index in word_to_index.items()
    }

    vocabulary = {
        "word_to_index": word_to_index,
        "index_to_word": index_to_word,
        "vocab_size": len(word_to_index),
        "special_tokens": {
            "PAD": PAD_TOKEN,
            "SOS": SOS_TOKEN,
            "EOS": EOS_TOKEN,
            "UNK": UNK_TOKEN
        }
    }

    with VOCAB_FILE.open("w", encoding="utf-8") as file:
        json.dump(vocabulary, file, indent=4)

    print("\nVocabulary created successfully!")
    print("--------------------------------")
    print("Vocabulary size:", len(word_to_index))
    print("PAD:", word_to_index[PAD_TOKEN])
    print("SOS:", word_to_index[SOS_TOKEN])
    print("EOS:", word_to_index[EOS_TOKEN])
    print("UNK:", word_to_index[UNK_TOKEN])
    print("Saved to:", VOCAB_FILE)


if __name__ == "__main__":
    build_vocabulary()
