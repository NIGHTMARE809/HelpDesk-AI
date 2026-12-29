
import os
import json
import torch
import torch.nn as nn
import pandas as pd

from src.customer_support_dataset import create_customer_support_dataloaders
from src.seq2seq import Seq2Seq


# ==========================================
# CONFIGURATION
# ==========================================

VOCAB_FILE = "dataset/customer_support/processed/vocab.json"

MODEL_DIR = "models/customer_support"

# Keep the original model safe
BEST_MODEL_PATH = os.path.join(
    MODEL_DIR, "best_model_v2.pth"
)

HISTORY_PATH = os.path.join(
    MODEL_DIR, "training_history_v2.csv"
)

BATCH_SIZE = 8
EPOCHS = 30

LEARNING_RATE = 0.0003
WEIGHT_DECAY = 0.0001

EMBEDDING_DIM = 64
HIDDEN_DIM = 128
NUM_LAYERS = 1
DROPOUT = 0.4

TRAIN_TEACHER_FORCING = 0.5
VALIDATION_TEACHER_FORCING = 1.0

EARLY_STOPPING_PATIENCE = 5
MIN_IMPROVEMENT = 0.01

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# VALIDATE VOCABULARY
# ==========================================

def validate_vocabulary(vocab):

    word_to_index = vocab["word_to_index"]
    index_to_word = vocab["index_to_word"]
    vocab_size = vocab["vocab_size"]

    if vocab_size != len(word_to_index):
        raise ValueError("Vocabulary size mismatch!")

    if vocab_size != len(index_to_word):
        raise ValueError("Reverse vocabulary size mismatch!")

    if set(word_to_index.values()) != set(range(vocab_size)):
        raise ValueError("Vocabulary IDs are not continuous!")

    for token, index in word_to_index.items():

        if index_to_word.get(str(index)) != token:
            raise ValueError(
                f"Vocabulary mapping mismatch for token: {token}"
            )

    print("Vocabulary validation passed:", vocab_size)

    return vocab_size


# ==========================================
# VALIDATE DATASET
# ==========================================

def validate_dataset(loader, vocab_size, name):

    print(f"\nValidating {name}...")

    for source, target in loader:

        if source.dtype != torch.long:
            raise TypeError("Source IDs must be torch.long")

        if target.dtype != torch.long:
            raise TypeError("Target IDs must be torch.long")

        if source.min().item() < 0 or source.max().item() >= vocab_size:
            raise ValueError("Invalid source token ID!")

        if target.min().item() < 0 or target.max().item() >= vocab_size:
            raise ValueError("Invalid target token ID!")

    print(name, "validation passed!")


# ==========================================
# TRAIN ONE EPOCH
# ==========================================

def train_epoch(model, loader, optimizer, criterion):

    model.train()

    total_loss = 0.0
    batches = 0

    for batch_index, (source, target) in enumerate(loader):

        source = source.to(DEVICE)
        target = target.to(DEVICE)

        optimizer.zero_grad()

        output = model(
            source,
            target,
            teacher_forcing_ratio=TRAIN_TEACHER_FORCING
        )

        predictions = output[:, 1:, :]
        expected = target[:, 1:]

        loss = criterion(
            predictions.reshape(-1, predictions.size(-1)),
            expected.reshape(-1)
        )

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss detected!")

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_loss += loss.item()
        batches += 1

        if (batch_index + 1) % 20 == 0:
            print(
                f"  Training batch {batch_index + 1}/{len(loader)}"
            )

    return total_loss / max(batches, 1)


# ==========================================
# VALIDATION
# ==========================================

def validate_epoch(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    batches = 0

    with torch.no_grad():

        for source, target in loader:

            source = source.to(DEVICE)
            target = target.to(DEVICE)

            output = model(
                source,
                target,
                teacher_forcing_ratio=VALIDATION_TEACHER_FORCING
            )

            predictions = output[:, 1:, :]
            expected = target[:, 1:]

            loss = criterion(
                predictions.reshape(-1, predictions.size(-1)),
                expected.reshape(-1)
            )

            total_loss += loss.item()
            batches += 1

    return total_loss / max(batches, 1)


# ==========================================
# MAIN
# ==========================================

def main():

    os.makedirs(MODEL_DIR, exist_ok=True)

    print("=" * 45)
    print("       HELPDESK AI TRAINING V2")
    print("=" * 45)

    print("Device:", DEVICE)

    # Load vocabulary
    with open(VOCAB_FILE, "r", encoding="utf-8") as file:
        vocab = json.load(file)

    vocab_size = validate_vocabulary(vocab)

    # Load datasets
    print("\nLoading datasets...")

    train_loader, validation_loader = (
        create_customer_support_dataloaders(
            batch_size=BATCH_SIZE,
            vocab_size=vocab_size
        )
    )

    print("Training examples:", len(train_loader.dataset))
    print("Validation examples:", len(validation_loader.dataset))
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(validation_loader))

    validate_dataset(
        train_loader,
        vocab_size,
        "Training dataset"
    )

    validate_dataset(
        validation_loader,
        vocab_size,
        "Validation dataset"
    )

    # Create model
    print("\nInitializing model...")

    model = Seq2Seq(
        vocab_size=vocab_size,
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    ).to(DEVICE)

    # Optimizer with weight decay
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # Reduce learning rate when validation stops improving
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
        min_lr=0.00001
    )

    criterion = nn.CrossEntropyLoss(ignore_index=0)

    best_validation_loss = float("inf")
    epochs_without_improvement = 0

    history = []

    print("\nStarting training...")
    print("Maximum epochs:", EPOCHS)
    print("Early stopping patience:", EARLY_STOPPING_PATIENCE)
    print("-" * 45)

    # Training loop
    for epoch in range(EPOCHS):

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion
        )

        validation_loss = validate_epoch(
            model,
            validation_loader,
            criterion
        )

        scheduler.step(validation_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        print(f"Training loss:   {train_loss:.4f}")
        print(f"Validation loss: {validation_loss:.4f}")
        print(f"Learning rate:   {current_lr:.6f}")

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "learning_rate": current_lr
        })

        # Save best checkpoint
        if validation_loss < best_validation_loss - MIN_IMPROVEMENT:

            best_validation_loss = validation_loss
            epochs_without_improvement = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "vocab_size": vocab_size,
                "embedding_dim": EMBEDDING_DIM,
                "hidden_dim": HIDDEN_DIM,
                "num_layers": NUM_LAYERS,
                "dropout": DROPOUT,
                "best_validation_loss": best_validation_loss,
                "epoch": epoch + 1
            }, BEST_MODEL_PATH)

            print("New best model saved!")

        else:

            epochs_without_improvement += 1

            print(
                "No significant improvement:",
                epochs_without_improvement,
                "/",
                EARLY_STOPPING_PATIENCE
            )

        # Save history after every epoch
        pd.DataFrame(history).to_csv(
            HISTORY_PATH,
            index=False
        )

        print("-" * 45)

        # Early stopping
        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:

            print("\nEarly stopping activated.")
            print("Validation loss stopped improving.")
            break

    print("\n" + "=" * 45)
    print("TRAINING COMPLETE")
    print("=" * 45)

    print("Best validation loss:", best_validation_loss)
    print("Best model:", BEST_MODEL_PATH)
    print("Training history:", HISTORY_PATH)


if __name__ == "__main__":
    main()
