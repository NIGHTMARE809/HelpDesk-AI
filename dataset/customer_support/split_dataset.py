
import pandas as pd
import random
from pathlib import Path

# Configuration
random.seed(42)

ROOT = Path(__file__).resolve().parent
INPUT_FILE = ROOT / "customer_support.csv"

TRAIN_FILE = ROOT / "train.csv"
VALIDATION_FILE = ROOT / "validation.csv"
TEST_FILE = ROOT / "test.csv"

# Load dataset
df = pd.read_csv(INPUT_FILE)

required_columns = {"intent_id", "category", "question", "answer"}

if not required_columns.issubset(df.columns):
    raise ValueError("Dataset is missing required columns.")

# Get unique intent IDs
intent_ids = df["intent_id"].unique().tolist()

if len(intent_ids) != 80:
    raise ValueError(f"Expected 80 intents, found {len(intent_ids)}.")

random.shuffle(intent_ids)

# Split intents
train_intents = intent_ids[:64]
validation_intents = intent_ids[64:72]
test_intents = intent_ids[72:80]

# Create datasets
train_df = df[df["intent_id"].isin(train_intents)].copy()
validation_df = df[df["intent_id"].isin(validation_intents)].copy()
test_df = df[df["intent_id"].isin(test_intents)].copy()

# Verify sizes
assert len(train_df) == 640
assert len(validation_df) == 80
assert len(test_df) == 80

# Verify no intent overlap
assert set(train_intents).isdisjoint(validation_intents)
assert set(train_intents).isdisjoint(test_intents)
assert set(validation_intents).isdisjoint(test_intents)

# Save datasets
train_df.to_csv(TRAIN_FILE, index=False)
validation_df.to_csv(VALIDATION_FILE, index=False)
test_df.to_csv(TEST_FILE, index=False)

# Summary
print("\nIntent-based dataset split completed!")
print("-------------------------------------")

for name, split_df in [
    ("Training", train_df),
    ("Validation", validation_df),
    ("Testing", test_df)
]:
    print(f"{name}: {len(split_df)} examples")
    print(f"Unique intents: {split_df['intent_id'].nunique()}")

print("\nNo intent overlap between splits.")
print("-------------------------------------")
