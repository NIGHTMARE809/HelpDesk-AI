
import os
import json
import pandas as pd
from collections import Counter

# ==========================================
# CONFIGURATION
# ==========================================

TRAIN_FILE = "dataset/processed/train.csv"
OUTPUT_FILE = "dataset/processed/vocab.json"

MIN_FREQUENCY = 2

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


# ==========================================
# BUILD VOCABULARY
# ==========================================

def build_vocabulary():

    if not os.path.exists(TRAIN_FILE):
        raise FileNotFoundError(
            "Training dataset not found. Run preprocessing.py first."
        )

    print("Loading training dataset...")

    df = pd.read_csv(TRAIN_FILE)

    word_counter = Counter()

    print("Counting words...")

    for _, row in df.iterrows():

        input_text = str(row["input"])
        target_text = str(row["target"])

        word_counter.update(input_text.split())
        word_counter.update(target_text.split())

    print("Unique words found:", len(word_counter))

    # Start vocabulary with special tokens
    word_to_index = {}

    for token in SPECIAL_TOKENS:
        word_to_index[token] = len(word_to_index)

    # Add frequently occurring words
    for word, frequency in word_counter.most_common():

        if frequency >= MIN_FREQUENCY:
            word_to_index[word] = len(word_to_index)

    # Reverse mapping: index to word
    index_to_word = {
        str(index): word
        for word, index in word_to_index.items()
    }

    vocabulary = {
        "word_to_index": word_to_index,
        "index_to_word": index_to_word,
        "vocab_size": len(word_to_index),
        "special_tokens": SPECIAL_TOKENS
    }

    # Save vocabulary
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(vocabulary, file, indent=4)

    print("\n================================")
    print("VOCABULARY CREATED SUCCESSFULLY")
    print("================================")

    print("Vocabulary size:", len(word_to_index))
    print("Minimum word frequency:", MIN_FREQUENCY)

    print("\nSpecial token mappings:")

    for token in SPECIAL_TOKENS:
        print(token, "=", word_to_index[token])

    print("\nSample word mappings:")

    for word, index in list(word_to_index.items())[4:14]:
        print(word, "=", index)

    print("\nSaved vocabulary to:", OUTPUT_FILE)


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    try:
        build_vocabulary()

    except Exception as error:
        print("\nERROR:", error)
