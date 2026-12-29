
import torch
import torch.nn as nn

from src.attention import BahdanauAttention


class Decoder(nn.Module):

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
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Token embedding
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0
        )

        self.dropout = nn.Dropout(dropout)

        # Bahdanau Attention
        self.attention = BahdanauAttention(hidden_dim)

        # LSTM decoder
        self.lstm = nn.LSTM(
            input_size=embedding_dim + hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # Output prediction layer
        self.output_layer = nn.Linear(
            embedding_dim + hidden_dim * 2,
            vocab_size
        )

    def forward(
        self,
        input_token,
        hidden,
        cell,
        encoder_outputs,
        mask
    ):

        # Validate token IDs
        if input_token.dtype != torch.long:
            raise TypeError("Input tokens must have dtype torch.long.")

        if input_token.numel() > 0:
            min_id = input_token.min().item()
            max_id = input_token.max().item()

            if min_id < 0 or max_id >= self.vocab_size:
                raise ValueError(
                    f"Decoder token ID out of range. "
                    f"Expected 0-{self.vocab_size - 1}, "
                    f"received {min_id}-{max_id}."
                )

        # Embedding
        embedded = self.embedding(input_token)

        embedded = self.dropout(embedded)

        # Attention context
        context, attention_weights = self.attention(
            hidden,
            encoder_outputs,
            mask
        )

        # Combine embedding and context
        lstm_input = torch.cat(
            (embedded, context),
            dim=1
        ).unsqueeze(1)

        # LSTM step
        lstm_output, (hidden, cell) = self.lstm(
            lstm_input,
            (hidden, cell)
        )

        lstm_output = lstm_output.squeeze(1)

        # Prediction
        prediction_input = torch.cat(
            (lstm_output, context, embedded),
            dim=1
        )

        logits = self.output_layer(prediction_input)

        return logits, hidden, cell, attention_weights


# ==========================================
# TEST DECODER
# ==========================================

if __name__ == "__main__":

    vocab_size = 337
    batch_size = 4
    sequence_length = 30
    hidden_dim = 128
    embedding_dim = 64
    num_layers = 1

    decoder = Decoder(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers
    )

    encoder_outputs = torch.randn(
        batch_size,
        sequence_length,
        hidden_dim
    )

    hidden = torch.randn(
        num_layers,
        batch_size,
        hidden_dim
    )

    cell = torch.randn(
        num_layers,
        batch_size,
        hidden_dim
    )

    input_token = torch.ones(
        batch_size,
        dtype=torch.long
    )

    sample_input = torch.randint(
        1,
        vocab_size,
        (batch_size, sequence_length)
    )

    sample_input[:, -3:] = 0

    mask = sample_input != 0

    logits, hidden, cell, attention_weights = decoder(
        input_token,
        hidden,
        cell,
        encoder_outputs,
        mask
    )

    print("DECODER TEST")
    print("==============================")

    print("Vocabulary size:", vocab_size)
    print("Embedding size:", decoder.embedding.num_embeddings)
    print("Input token shape:", input_token.shape)
    print("Logits shape:", logits.shape)
    print("Hidden state shape:", hidden.shape)
    print("Cell state shape:", cell.shape)
    print("Attention weights shape:", attention_weights.shape)

    print("\nDecoder is working successfully!")
