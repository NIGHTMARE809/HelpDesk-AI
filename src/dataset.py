
import os
import ast
import torch
from torch.utils.data import Dataset


class ChatbotDataset(Dataset):

    def __init__(self, csv_file):

        if not os.path.exists(csv_file):
            raise FileNotFoundError(
                f"Dataset file not found: {csv_file}"
            )

        print(f"\nLoading {csv_file}...")

        import pandas as pd
        df = pd.read_csv(csv_file)

        self.inputs = []
        self.targets = []

        for _, row in df.iterrows():

            input_ids = ast.literal_eval(row["input_ids"])
            target_ids = ast.literal_eval(row["target_ids"])

            self.inputs.append(input_ids)
            self.targets.append(target_ids)

        print("Loaded examples:", len(self.inputs))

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
