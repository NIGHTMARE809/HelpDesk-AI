
import os
import csv
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import ChatbotDataset
from seq2seq import Seq2Seq


# ==========================================
# CONFIGURATION
# ==========================================

VOCAB_SIZE = 36834

BATCH_SIZE = 4
EPOCHS = 5

LEARNING_RATE = 0.001
TEACHER_FORCING_RATIO = 0.5
GRADIENT_CLIP = 1.0

EMBEDDING_DIM = 128
HIDDEN_DIM = 256
NUM_LAYERS = 2
DROPOUT = 0.2

TRAIN_FILE = "dataset/encoded/train_encoded.csv"
VALIDATION_FILE = "dataset/encoded/validation_encoded.csv"

MODEL_DIR = "models"
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pth")
LAST_CHECKPOINT_PATH = os.path.join(MODEL_DIR, "last_checkpoint.pth")
HISTORY_PATH = os.path.join(MODEL_DIR, "training_history.csv")

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# BENCHMARK MODE:
# Initially process only 200 training batches and 50 validation batches.
# After benchmarking, change both values to None for full training.

MAX_TRAIN_BATCHES = 200
MAX_VALIDATION_BATCHES = 50

RESUME_TRAINING = True


# ==========================================
# LOAD DATA
# ==========================================

def load_data():

    print("\nLoading datasets...")

    train_dataset = ChatbotDataset(TRAIN_FILE)
    validation_dataset = ChatbotDataset(VALIDATION_FILE)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Training examples:", len(train_dataset))
    print("Validation examples:", len(validation_dataset))

    return train_loader, validation_loader


# ==========================================
# TRAIN ONE EPOCH
# ==========================================

def train_epoch(model, loader, optimizer, criterion):

    model.train()

    total_loss = 0
    batches_processed = 0

    start_time = time.time()

    for batch_number, (source, target) in enumerate(loader):

        if (
            MAX_TRAIN_BATCHES is not None
            and batch_number >= MAX_TRAIN_BATCHES
        ):
            break

        source = source.to(DEVICE)
        target = target.to(DEVICE)

        optimizer.zero_grad()

        predictions = model(
            source,
            target,
            teacher_forcing_ratio=TEACHER_FORCING_RATIO
        )

        predictions = predictions[:, 1:, :].contiguous()
        expected = target[:, 1:].contiguous()

        loss = criterion(
            predictions.reshape(-1, VOCAB_SIZE),
            expected.reshape(-1)
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRADIENT_CLIP
        )

        optimizer.step()

        total_loss += loss.item()
        batches_processed += 1

        if batches_processed % 25 == 0:
            elapsed = time.time() - start_time

            print(
                f"  Batch {batches_processed} "
                f"| Loss: {loss.item():.4f} "
                f"| Elapsed: {elapsed:.1f}s"
            )

    elapsed = time.time() - start_time

    if batches_processed == 0:
        raise RuntimeError("No training batches were processed.")

    return total_loss / batches_processed, elapsed


# ==========================================
# VALIDATION
# ==========================================

def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0
    batches_processed = 0

    with torch.no_grad():

        for batch_number, (source, target) in enumerate(loader):

            if (
                MAX_VALIDATION_BATCHES is not None
                and batch_number >= MAX_VALIDATION_BATCHES
            ):
                break

            source = source.to(DEVICE)
            target = target.to(DEVICE)

            predictions = model(
                source,
                target,
                teacher_forcing_ratio=0.0
            )

            predictions = predictions[:, 1:, :].contiguous()
            expected = target[:, 1:].contiguous()

            loss = criterion(
                predictions.reshape(-1, VOCAB_SIZE),
                expected.reshape(-1)
            )

            total_loss += loss.item()
            batches_processed += 1

    if batches_processed == 0:
        raise RuntimeError("No validation batches were processed.")

    return total_loss / batches_processed


# ==========================================
# SAVE CHECKPOINT
# ==========================================

def save_checkpoint(
    model,
    optimizer,
    epoch,
    best_validation_loss
):

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_validation_loss": best_validation_loss
    }

    torch.save(checkpoint, LAST_CHECKPOINT_PATH)


# ==========================================
# MAIN TRAINING FUNCTION
# ==========================================

def main():

    os.makedirs(MODEL_DIR, exist_ok=True)

    print("================================")
    print("HELPDESK AI - MODEL TRAINING")
    print("================================")

    print("Device:", DEVICE)
    print("Batch size:", BATCH_SIZE)
    print("Epochs:", EPOCHS)
    print("Learning rate:", LEARNING_RATE)
    print("Training batch limit:", MAX_TRAIN_BATCHES)
    print("Validation batch limit:", MAX_VALIDATION_BATCHES)

    train_loader, validation_loader = load_data()

    model = Seq2Seq(
        vocab_size=VOCAB_SIZE,
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    criterion = nn.CrossEntropyLoss(ignore_index=0)

    start_epoch = 0
    best_validation_loss = float("inf")

    # Resume from the latest checkpoint if available.

    if RESUME_TRAINING and os.path.exists(LAST_CHECKPOINT_PATH):

        print("\nLoading previous checkpoint...")

        checkpoint = torch.load(
            LAST_CHECKPOINT_PATH,
            map_location=DEVICE
        )

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        start_epoch = checkpoint["epoch"]
        best_validation_loss = checkpoint["best_validation_loss"]

        print("Resuming after epoch:", start_epoch)

    # Create history file if it does not exist.

    if not os.path.exists(HISTORY_PATH):

        with open(HISTORY_PATH, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([
                "epoch",
                "training_loss",
                "validation_loss",
                "training_seconds"
            ])

    overall_start = time.time()

    for epoch in range(start_epoch, EPOCHS):

        print(
            f"\n========== EPOCH {epoch + 1}/{EPOCHS} =========="
        )

        train_loss, training_seconds = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion
        )

        validation_loss = evaluate(
            model,
            validation_loader,
            criterion
        )

        print("\nTraining loss:", round(train_loss, 4))
        print("Validation loss:", round(validation_loss, 4))
        print("Training time:", round(training_seconds, 2), "seconds")

        # Record results.

        with open(HISTORY_PATH, "a", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([
                epoch + 1,
                train_loss,
                validation_loss,
                training_seconds
            ])

        # Save the best model separately.

        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss

            torch.save(
                model.state_dict(),
                BEST_MODEL_PATH
            )

            print("Best model saved!")

        # Save latest checkpoint after every epoch.

        save_checkpoint(
            model,
            optimizer,
            epoch + 1,
            best_validation_loss
        )

        print("Latest checkpoint saved.")

    overall_seconds = time.time() - overall_start

    print("\n================================")
    print("TRAINING FINISHED")
    print("================================")

    print("Best validation loss:", best_validation_loss)
    print("Best model:", BEST_MODEL_PATH)
    print("Latest checkpoint:", LAST_CHECKPOINT_PATH)
    print("Loss history:", HISTORY_PATH)
    print("Total time:", round(overall_seconds, 2), "seconds")


if __name__ == "__main__":
    main()
