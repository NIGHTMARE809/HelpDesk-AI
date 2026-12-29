
import os
import ast
import torch
import pandas as pd

from torch.utils.data import Dataset, DataLoader


class ChatbotDataset(Dataset):

    def __init__(self, csv_file, vocab_size=None):

        if not os.path.exists(csv_file):
            raise FileNotFoundError(
                f"Dataset not found: {csv_file}"
            )

        print(f"\nLoading {csv_file}...")

        df = pd.read_csv(csv_file)

        required_columns = ["input_ids", "target_ids"]

        for column in required_columns:
            if column not in df.columns:
                raise ValueError(
                    f"Missing column '{column}' in {csv_file}"
                )

        self.inputs = []
        self.targets = []

        expected_input_length = None
        expected_target_length = None

        for index, row in df.iterrows():

            try:
                input_ids = ast.literal_eval(row["input_ids"])
                target_ids = ast.literal_eval(row["target_ids"])

            except (ValueError, SyntaxError, TypeError) as error:
                raise ValueError(
                    f"Invalid sequence at row {index + 2} "
                    f"in {csv_file}: {error}"
                )

            if not isinstance(input_ids, list):
                raise ValueError(
                    f"Input at row {index + 2} must be a list."
                )

            if not isinstance(target_ids, list):
                raise ValueError(
                    f"Target at row {index + 2} must be a list."
                )

            if not input_ids or not target_ids:
                raise ValueError(
                    f"Empty sequence found at row {index + 2}."
                )

            for sequence_name, sequence in (
                ("input", input_ids),
                ("target", target_ids)
            ):

                for token_id in sequence:

                    if isinstance(token_id, bool) or not isinstance(token_id, int):
                        raise TypeError(
                            f"Non-integer token ID in {sequence_name} "
                            f"at row {index + 2}: {token_id}"
                        )

                    if token_id < 0:
                        raise ValueError(
                            f"Negative token ID in {sequence_name} "
                            f"at row {index + 2}: {token_id}"
                        )

                    if vocab_size is not None and token_id >= vocab_size:
                        raise ValueError(
                            f"Vocabulary mismatch in {csv_file}!\n"
                            f"Row: {index + 2}\n"
                            f"Sequence: {sequence_name}\n"
                            f"Invalid token ID: {token_id}\n"
                            f"Vocabulary size: {vocab_size}\n"
                            f"Maximum valid token ID: {vocab_size - 1}\n"
                            f"Your encoded dataset and vocab.json "
                            f"may not match."
                        )

            if expected_input_length is None:
                expected_input_length = len(input_ids)

            if expected_target_length is None:
                expected_target_length = len(target_ids)

            if len(input_ids) != expected_input_length:
                raise ValueError(
                    f"Inconsistent input sequence length at row {index + 2}."
                )

            if len(target_ids) != expected_target_length:
                raise ValueError(
                    f"Inconsistent target sequence length at row {index + 2}."
                )

            self.inputs.append(input_ids)
            self.targets.append(target_ids)

        if not self.inputs:
            raise ValueError(
                f"No training examples found in {csv_file}"
            )

        print("Loaded examples:", len(self.inputs))
        print("Input sequence length:", expected_input_length)
        print("Target sequence length:", expected_target_length)

        if vocab_size is not None:
            print("Vocabulary validation passed!")

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):

        input_tensor = torch.tensor(
            self.inputs[index],
            dtype=torch.long
        )

        target_tensor = torch.tensor(
            self.targets[index],
            dtype=torch.long
        )

        return input_tensor, target_tensor


def create_customer_support_dataloaders(
    batch_size=4,
    vocab_size=None
):

    train_dataset = ChatbotDataset(
        "dataset/customer_support/encoded/train_encoded.csv",
        vocab_size=vocab_size
    )

    validation_dataset = ChatbotDataset(
        "dataset/customer_support/encoded/validation_encoded.csv",
        vocab_size=vocab_size
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return train_loader, validation_loader
