
import torch
import torch.nn as nn


class Encoder(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        hidden_dim=256,
        num_layers=2,
        dropout=0.2
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Word embedding layer
        self.embedding = nn.Embedding(
            num_embeddings=self.vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0
        )

        # LSTM encoder
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

    def forward(self, input_ids):

        # Validate input
        if input_ids.dim() != 2:
            raise ValueError(
                "Encoder input must have shape [batch_size, sequence_length]"
            )

        if input_ids.dtype != torch.long:
            raise TypeError(
                "Encoder input must have dtype torch.long"
            )

        # Check token IDs
        if input_ids.numel() > 0:

            min_id = input_ids.min().item()
            max_id = input_ids.max().item()

            if min_id < 0 or max_id >= self.vocab_size:
                raise ValueError(
                    f"Token ID out of range! "
                    f"Expected 0 to {self.vocab_size - 1}, "
                    f"received {min_id} to {max_id}."
                )

        # Embedding
        embedded = self.embedding(input_ids)

        # LSTM
        outputs, (hidden, cell) = self.lstm(embedded)

        return outputs, hidden, cell


# ==========================================
# TEST ENCODER
# ==========================================

if __name__ == "__main__":

    vocab_size = 337

    encoder = Encoder(vocab_size)

    sample_input = torch.randint(
        1,
        vocab_size,
        (4, 30)
    )

    outputs, hidden, cell = encoder(sample_input)

    print("ENCODER TEST")
    print("==============================")

    print("Input shape:", sample_input.shape)
    print("Embedding size:", encoder.embedding.num_embeddings)
    print("Encoder output shape:", outputs.shape)
    print("Hidden state shape:", hidden.shape)
    print("Cell state shape:", cell.shape)

    print("\nEncoder is working successfully!")
