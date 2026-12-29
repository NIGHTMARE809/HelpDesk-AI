
import os
import json
import pandas as pd

# ==========================================
# CONFIGURATION
# ==========================================

TRAIN_FILE = "dataset/processed/train.csv"
VALIDATION_FILE = "dataset/processed/validation.csv"
VOCAB_FILE = "dataset/processed/vocab.json"

OUTPUT_DIR = "dataset/encoded"

MAX_WORDS = 15

PAD_TOKEN = "<PAD>"
SOS_TOKEN = "<SOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"


# ==========================================
# LOAD VOCABULARY
# ==========================================

def load_vocabulary():

    with open(VOCAB_FILE, "r", encoding="utf-8") as file:
        vocabulary = json.load(file)

    word_to_index = vocabulary["word_to_index"]

    print("Vocabulary loaded:", len(word_to_index), "words")

    return word_to_index


# ==========================================
# CONVERT WORDS INTO NUMBERS
# ==========================================

def text_to_indices(text, word_to_index):

    words = str(text).split()

    # Keep the sentence within the word limit
    words = words[:MAX_WORDS]

    # Convert words into numerical IDs
    indices = [
        word_to_index.get(word, word_to_index[UNK_TOKEN])
        for word in words
    ]

    return indices


# ==========================================
# ENCODE INPUT AND TARGET
# ==========================================

def encode_input(text, word_to_index):

    indices = text_to_indices(text, word_to_index)

    # Add end-of-sentence token
    indices.append(word_to_index[EOS_TOKEN])

    return indices


def encode_target(text, word_to_index):

    indices = text_to_indices(text, word_to_index)

    # Decoder receives SOS and must predict EOS
    indices.insert(0, word_to_index[SOS_TOKEN])
    indices.append(word_to_index[EOS_TOKEN])

    return indices


# ==========================================
# PADDING
# ==========================================

def pad_sequence(sequence, max_length, pad_index):

    sequence = sequence[:max_length]

    padding_length = max_length - len(sequence)

    sequence.extend([pad_index] * padding_length)

    return sequence


# ==========================================
# PROCESS DATASET
# ==========================================

def process_file(input_file, output_file, word_to_index):

    if not os.path.exists(input_file):
        raise FileNotFoundError(
            f"Dataset file not found: {input_file}"
        )

    df = pd.read_csv(input_file)

    encoded_data = []

    pad_index = word_to_index[PAD_TOKEN]

    # Allow 15 words plus SOS and EOS
    max_sequence_length = MAX_WORDS + 2

    print("\nEncoding:", input_file)

    for _, row in df.iterrows():

        input_ids = encode_input(
            row["input"],
            word_to_index
        )

        target_ids = encode_target(
            row["target"],
            word_to_index
        )

        input_ids = pad_sequence(
            input_ids,
            max_sequence_length,
            pad_index
        )

        target_ids = pad_sequence(
            target_ids,
            max_sequence_length,
            pad_index
        )

        encoded_data.append({
            "input_ids": input_ids,
            "target_ids": target_ids
        })

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    pd.DataFrame(encoded_data).to_csv(
        output_file,
        index=False
    )

    print("Examples encoded:", len(encoded_data))
    print("Saved to:", output_file)

    if encoded_data:
        print("\nSample encoded input:")
        print(encoded_data[0]["input_ids"])

        print("\nSample encoded target:")
        print(encoded_data[0]["target_ids"])


# ==========================================
# MAIN
# ==========================================

def main():

    word_to_index = load_vocabulary()

    process_file(
        TRAIN_FILE,
        os.path.join(OUTPUT_DIR, "train_encoded.csv"),
        word_to_index
    )

    process_file(
        VALIDATION_FILE,
        os.path.join(OUTPUT_DIR, "validation_encoded.csv"),
        word_to_index
    )

    print("\n================================")
    print("NUMERICAL ENCODING COMPLETE")
    print("================================")


if __name__ == "__main__":

    try:
        main()

    except Exception as error:
        print("\nERROR:", error)
