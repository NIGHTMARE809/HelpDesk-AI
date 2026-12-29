
import json
import re
from pathlib import Path

import torch

from .seq2seq import Seq2Seq


PROJECT_ROOT = Path(__file__).resolve().parent.parent

VOCAB_FILE = (
    PROJECT_ROOT
    / "dataset"
    / "customer_support"
    / "processed"
    / "vocab.json"
)

MODEL_FILE = (
    PROJECT_ROOT
    / "models"
    / "customer_support"
    / "best_model_v2.pth"
)

MAX_LENGTH = 30


class HelpDeskBot:

    def __init__(self):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print("Loading HelpDesk AI...")
        print("Device:", self.device)

        # Load vocabulary
        with VOCAB_FILE.open("r", encoding="utf-8") as file:
            self.vocab = json.load(file)

        self.word_to_index = self.vocab["word_to_index"]
        self.index_to_word = self.vocab["index_to_word"]

        self.vocab_size = self.vocab["vocab_size"]

        self.PAD_ID = self.word_to_index["<PAD>"]
        self.SOS_ID = self.word_to_index["<SOS>"]
        self.EOS_ID = self.word_to_index["<EOS>"]
        self.UNK_ID = self.word_to_index["<UNK>"]

        if len(self.word_to_index) != self.vocab_size:
            raise ValueError("Vocabulary size mismatch!")

        # Load trained checkpoint
        if not MODEL_FILE.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found: {MODEL_FILE}"
            )

        try:
            checkpoint = torch.load(
                MODEL_FILE,
                map_location=self.device,
                weights_only=False
            )
        except TypeError:
            checkpoint = torch.load(
                MODEL_FILE,
                map_location=self.device
            )

        if checkpoint["vocab_size"] != self.vocab_size:
            raise ValueError(
                "The model and vocabulary sizes do not match!"
            )

        # Recreate the exact trained architecture
        self.model = Seq2Seq(
            vocab_size=checkpoint["vocab_size"],
            embedding_dim=checkpoint["embedding_dim"],
            hidden_dim=checkpoint["hidden_dim"],
            num_layers=checkpoint["num_layers"],
            dropout=checkpoint["dropout"]
        ).to(self.device)

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        print("Model loaded successfully!")
        print("Vocabulary size:", self.vocab_size)
        print("Ready to chat!\n")

    # ----------------------------------
    # TOKENIZATION
    # ----------------------------------

    def tokenize(self, sentence):

        return re.findall(
            r"\b\w+\b|[^\w\s]",
            sentence.lower()
        )

    # ----------------------------------
    # ENCODE CUSTOMER QUESTION
    # ----------------------------------

    def encode_input(self, sentence):

        tokens = self.tokenize(sentence)

        token_ids = [
            self.word_to_index.get(token, self.UNK_ID)
            for token in tokens
        ]

        # Reserve one position for EOS
        token_ids = token_ids[:MAX_LENGTH - 1]

        token_ids.append(self.EOS_ID)

        while len(token_ids) < MAX_LENGTH:
            token_ids.append(self.PAD_ID)

        return torch.tensor(
            [token_ids],
            dtype=torch.long,
            device=self.device
        )

    # ----------------------------------
    # GENERATE RESPONSE
    # ----------------------------------

    def generate_response(self, sentence):

        if not sentence.strip():
            return "Please enter a question."

        source = self.encode_input(sentence)

        source_mask = source != self.PAD_ID

        generated_words = []

        with torch.no_grad():

            # Encode input
            encoder_outputs, hidden, cell = self.model.encoder(
                source
            )

            # Decoder starts with SOS
            input_token = torch.tensor(
                [self.SOS_ID],
                dtype=torch.long,
                device=self.device
            )

            # Greedy decoding
            for _ in range(MAX_LENGTH - 1):

                logits, hidden, cell, attention_weights = (
                    self.model.decoder(
                        input_token,
                        hidden,
                        cell,
                        encoder_outputs,
                        source_mask
                    )
                )

                predicted_id = logits.argmax(dim=1).item()

                # Stop at EOS
                if predicted_id == self.EOS_ID:
                    break

                # Ignore padding and SOS
                if predicted_id == self.PAD_ID:
                    break

                if predicted_id != self.SOS_ID:

                    word = self.index_to_word.get(
                        str(predicted_id),
                        "<UNK>"
                    )

                    generated_words.append(word)

                input_token = torch.tensor(
                    [predicted_id],
                    dtype=torch.long,
                    device=self.device
                )

        if not generated_words:
            return "I'm sorry, I couldn't generate a response."

        # Convert tokens into readable text
        response = " ".join(generated_words)

        # Remove unnecessary spaces before punctuation
        response = re.sub(
            r"\s+([?.!,;:])",
            r"\1",
            response
        )

        return response.strip()
