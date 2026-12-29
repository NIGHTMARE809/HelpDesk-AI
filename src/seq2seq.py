
import torch
import torch.nn as nn

from src.encoder import Encoder
from src.decoder import Decoder


class Seq2Seq(nn.Module):

    def __init__(
        self,
        vocab_size,
        sos_index=1,
        eos_index=2,
        embedding_dim=128,
        hidden_dim=256,
        num_layers=2,
        dropout=0.2
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.sos_index = sos_index
        self.eos_index = eos_index

        # Encoder
        self.encoder = Encoder(
            vocab_size,
            embedding_dim,
            hidden_dim,
            num_layers,
            dropout
        )

        # Decoder
        self.decoder = Decoder(
            vocab_size,
            embedding_dim,
            hidden_dim,
            num_layers,
            dropout
        )

    def forward(
        self,
        source,
        target,
        teacher_forcing_ratio=0.5
    ):

        # Input validation
        if source.dim() != 2 or target.dim() != 2:
            raise ValueError(
                "Source and target must have shape [batch_size, sequence_length]"
            )

        if source.size(0) != target.size(0):
            raise ValueError(
                "Source and target batch sizes must match."
            )

        if source.numel() > 0:
            if source.min().item() < 0 or source.max().item() >= self.vocab_size:
                raise ValueError(
                    f"Source token ID out of range. "
                    f"Expected 0 to {self.vocab_size - 1}, "
                    f"got range {source.min().item()} to {source.max().item()}."
                )

        if target.numel() > 0:
            if target.min().item() < 0 or target.max().item() >= self.vocab_size:
                raise ValueError(
                    f"Target token ID out of range. "
                    f"Expected 0 to {self.vocab_size - 1}, "
                    f"got range {target.min().item()} to {target.max().item()}."
                )

        if not 0.0 <= teacher_forcing_ratio <= 1.0:
            raise ValueError(
                "teacher_forcing_ratio must be between 0 and 1."
            )

        batch_size = source.size(0)
        target_length = target.size(1)

        device = source.device

        # Source padding mask
        source_mask = source != 0

        # Encode source sequence
        encoder_outputs, hidden, cell = self.encoder(source)

        # Prepare output tensor
        outputs = torch.zeros(
            batch_size,
            target_length,
            self.vocab_size,
            device=device
        )

        # First decoder input: Start Of Sequence
        input_token = target[:, 0]

        # Decoder loop
        for t in range(1, target_length):

            logits, hidden, cell, attention_weights = self.decoder(
                input_token,
                hidden,
                cell,
                encoder_outputs,
                source_mask
            )

            outputs[:, t, :] = logits

            # Teacher forcing
            if torch.rand((), device=device).item() < teacher_forcing_ratio:
                input_token = target[:, t]
            else:
                input_token = logits.argmax(dim=1)

        return outputs
