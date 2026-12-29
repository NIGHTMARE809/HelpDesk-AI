
import torch
import torch.nn as nn


class BahdanauAttention(nn.Module):

    def __init__(self, hidden_dim=512):

        super(BahdanauAttention, self).__init__()

        # Transform encoder outputs
        self.encoder_projection = nn.Linear(
            hidden_dim,
            hidden_dim,
            bias=False
        )

        # Transform decoder hidden state
        self.decoder_projection = nn.Linear(
            hidden_dim,
            hidden_dim,
            bias=False
        )

        # Calculate attention scores
        self.attention_score = nn.Linear(
            hidden_dim,
            1,
            bias=False
        )

    def forward(
        self,
        decoder_hidden,
        encoder_outputs,
        mask
    ):

        # Take the final decoder layer's hidden state
        # Shape: [batch_size, hidden_dim]
        decoder_hidden = decoder_hidden[-1]

        # Project encoder outputs
        # Shape: [batch_size, sequence_length, hidden_dim]
        encoder_features = self.encoder_projection(
            encoder_outputs
        )

        # Project decoder hidden state
        # Shape: [batch_size, hidden_dim]
        decoder_features = self.decoder_projection(
            decoder_hidden
        )

        # Add a sequence dimension
        # Shape: [batch_size, 1, hidden_dim]
        decoder_features = decoder_features.unsqueeze(1)

        # Calculate additive attention energy
        energy = torch.tanh(
            encoder_features + decoder_features
        )

        # Calculate attention scores
        # Shape: [batch_size, sequence_length]
        scores = self.attention_score(energy).squeeze(-1)

        # Ignore PAD positions
        scores = scores.masked_fill(
            ~mask,
            float("-inf")
        )

        # Convert scores into probabilities
        attention_weights = torch.softmax(
            scores,
            dim=1
        )

        # Calculate weighted context vector
        # Shape: [batch_size, hidden_dim]
        context = torch.bmm(
            attention_weights.unsqueeze(1),
            encoder_outputs
        ).squeeze(1)

        return context, attention_weights


# ==========================================
# TEST ATTENTION
# ==========================================

if __name__ == "__main__":

    batch_size = 64
    sequence_length = 17
    hidden_dim = 512

    attention = BahdanauAttention(hidden_dim)

    # Simulated encoder outputs
    encoder_outputs = torch.randn(
        batch_size,
        sequence_length,
        hidden_dim
    )

    # Simulated decoder hidden state
    decoder_hidden = torch.randn(
        2,
        batch_size,
        hidden_dim
    )

    # Simulated padding mask
    sample_input = torch.randint(
        1,
        100,
        (batch_size, sequence_length)
    )

    # Add padding to some positions
    sample_input[:, -3:] = 0

    mask = sample_input != 0

    # Forward pass
    context, weights = attention(
        decoder_hidden,
        encoder_outputs,
        mask
    )

    print("BAHDANAU ATTENTION TEST")
    print("==============================")

    print("Encoder outputs:", encoder_outputs.shape)
    print("Decoder hidden:", decoder_hidden.shape)

    print("Context vector:", context.shape)
    print("Attention weights:", weights.shape)

    print("\nAttention weight sum for first example:")
    print(weights[0].sum().item())

    print("\nAttention weights on padding:")
    print(weights[0, -3:])

    print("\nAttention is working successfully!")
