
import os
import ast
import re
import random
import pandas as pd

# ==========================================
# CONFIGURATION
# ==========================================

DATASET_PATH = r"C:\Users\Admin\Chatbot\cornell_movie_dialogs_corpus\cornell movie-dialogs corpus"

OUTPUT_PATH = "dataset/processed"

MAX_LENGTH = 15
RANDOM_SEED = 42

# Correct Cornell dataset separator
SEPARATOR = " +++$+++ "


# ==========================================
# TEXT CLEANING
# ==========================================

def clean_text(text):

    text = text.lower()

    text = re.sub(r"[^a-z0-9\s]", "", text)

    text = re.sub(r"\s+", " ", text).strip()

    words = text.split()
    words = words[:MAX_LENGTH]

    return " ".join(words)


# ==========================================
# LOAD MOVIE LINES
# ==========================================

def load_movie_lines():

    lines = {}

    file_path = os.path.join(
        DATASET_PATH,
        "movie_lines.txt"
    )

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Cannot find dataset file: {file_path}"
        )

    print("Loading movie dialogue lines...")

    with open(file_path, "r", encoding="iso-8859-1") as file:

        for line in file:

            parts = line.rstrip("\n").split(SEPARATOR)

            if len(parts) == 5:

                line_id = parts[0]
                dialogue = clean_text(parts[4])

                if dialogue:
                    lines[line_id] = dialogue

    print("Total dialogue lines loaded:", len(lines))

    return lines


# ==========================================
# CREATE QUESTION-ANSWER PAIRS
# ==========================================

def load_conversations():

    lines = load_movie_lines()

    conversations = []

    file_path = os.path.join(
        DATASET_PATH,
        "movie_conversations.txt"
    )

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Cannot find dataset file: {file_path}"
        )

    print("\nCreating conversation pairs...")

    with open(file_path, "r", encoding="iso-8859-1") as file:

        for line in file:

            parts = line.rstrip("\n").split(SEPARATOR)

            if len(parts) != 4:
                continue

            line_ids = ast.literal_eval(parts[3])

            for i in range(len(line_ids) - 1):

                question = lines.get(line_ids[i], "")
                answer = lines.get(line_ids[i + 1], "")

                if question and answer:

                    conversations.append({
                        "input": question,
                        "target": answer
                    })

    print("Total question-answer pairs:", len(conversations))

    return conversations


# ==========================================
# SPLIT AND SAVE DATASET
# ==========================================

def save_dataset():

    random.seed(RANDOM_SEED)

    conversations = load_conversations()

    if not conversations:
        print("ERROR: No conversation pairs were created.")
        return

    random.shuffle(conversations)

    split_index = int(len(conversations) * 0.9)

    train_data = conversations[:split_index]
    validation_data = conversations[split_index:]

    os.makedirs(OUTPUT_PATH, exist_ok=True)

    train_file = os.path.join(OUTPUT_PATH, "train.csv")
    validation_file = os.path.join(OUTPUT_PATH, "validation.csv")

    pd.DataFrame(train_data).to_csv(
        train_file,
        index=False
    )

    pd.DataFrame(validation_data).to_csv(
        validation_file,
        index=False
    )

    print("\n================================")
    print("DATASET PREPARATION COMPLETE")
    print("================================")

    print("Training examples:", len(train_data))
    print("Validation examples:", len(validation_data))

    print("\nSample conversation:")

    print("Input :", train_data[0]["input"])
    print("Target:", train_data[0]["target"])

    print("\nSaved files:")
    print(train_file)
    print(validation_file)


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    try:
        save_dataset()

    except Exception as error:
        print("\nERROR:", error)
