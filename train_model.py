"""
train_model.py
Step 2: Train the ASL classifier on your collected data.

HOW TO USE:
  python train_model.py

- Loads dataset/landmarks.pkl
- Trains on GPU (RTX 4060) with mixed precision — fast
- Saves best model to models/asl_model.pth
- Prints accuracy per letter at the end
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torch.cuda.amp import GradScaler, autocast
import numpy as np
import pickle
import os
import time
from model import ASLClassifier, get_device

# ── Config ────────────────────────────────────────────────────────────────────
DATASET_FILE = "dataset/landmarks.pkl"
MODEL_DIR    = "models"
MODEL_FILE   = os.path.join(MODEL_DIR, "asl_model.pth")
LETTERS      = [chr(i) for i in range(ord('A'), ord('Z') + 1)]

EPOCHS       = 80
BATCH_SIZE   = 256      # large batch = faster GPU training
LR           = 1e-3
WEIGHT_DECAY = 1e-4
VAL_SPLIT    = 0.15
PATIENCE     = 12       # early stopping patience

os.makedirs(MODEL_DIR, exist_ok=True)


# ── Dataset ───────────────────────────────────────────────────────────────────

class ASLDataset(Dataset):
    def __init__(self, features, labels):
        self.X = torch.tensor(features, dtype=torch.float32)
        self.y = torch.tensor(labels,   dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def load_dataset():
    with open(DATASET_FILE, 'rb') as f:
        data = pickle.load(f)

    features, labels = [], []
    class_counts = {}

    for letter, samples in data.items():
        if not samples:
            continue
        idx = ord(letter) - ord('A')
        class_counts[letter] = len(samples)
        for s in samples:
            features.append(s)
            labels.append(idx)

    print("\n[DATASET] Samples per class:")
    for l, c in sorted(class_counts.items()):
        bar = "█" * (c // 5)
        print(f"  {l}: {bar} {c}")

    return np.array(features, dtype=np.float32), np.array(labels, dtype=np.int64)


# ── Training ──────────────────────────────────────────────────────────────────

def train():
    device = get_device()

    # Load data
    X, y = load_dataset()
    dataset = ASLDataset(X, y)

    val_size   = int(len(dataset) * VAL_SPLIT)
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size],
                                     generator=torch.Generator().manual_seed(42))

    # pin_memory + persistent_workers = faster GPU data transfer
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=4, pin_memory=(device.type == 'cuda'),
        persistent_workers=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE * 2, shuffle=False,
        num_workers=2, pin_memory=(device.type == 'cuda'),
        persistent_workers=True
    )

    print(f"\n[TRAINING] {train_size} train | {val_size} val | {len(LETTERS)} classes")
    print(f"[TRAINING] Batch: {BATCH_SIZE} | LR: {LR} | Epochs: {EPOCHS}\n")

    model     = ASLClassifier().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, epochs=EPOCHS,
        steps_per_epoch=len(train_loader), pct_start=0.1
    )

    # Mixed precision — 2x faster on RTX 4060, half memory
    scaler = GradScaler(enabled=(device.type == 'cuda'))

    best_val_acc = 0.0
    patience_ctr = 0
    start_time   = time.time()

    for epoch in range(1, EPOCHS + 1):
        # ── Train ──
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=(device.type == 'cuda')):
                logits = model(X_batch)
                loss   = criterion(logits, y_batch)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            train_loss    += loss.item() * X_batch.size(0)
            preds          = logits.argmax(dim=1)
            train_correct += (preds == y_batch).sum().item()
            train_total   += X_batch.size(0)

        # ── Validate ──
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device, non_blocking=True)
                y_batch = y_batch.to(device, non_blocking=True)
                with autocast(enabled=(device.type == 'cuda')):
                    logits = model(X_batch)
                preds       = logits.argmax(dim=1)
                val_correct += (preds == y_batch).sum().item()
                val_total   += X_batch.size(0)

        train_acc = 100 * train_correct / train_total
        val_acc   = 100 * val_correct   / val_total
        avg_loss  = train_loss / train_total
        elapsed   = time.time() - start_time

        print(f"Epoch {epoch:3d}/{EPOCHS} | "
              f"Loss: {avg_loss:.4f} | "
              f"Train: {train_acc:.1f}% | "
              f"Val: {val_acc:.1f}% | "
              f"{elapsed:.0f}s")

        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_ctr = 0
            torch.save({
                'epoch':            epoch,
                'model_state_dict': model.state_dict(),
                'val_acc':          val_acc,
                'letters':          LETTERS,
            }, MODEL_FILE)
            print(f"  ✓ Saved best model ({val_acc:.1f}%)")
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                print(f"\n[EARLY STOP] No improvement for {PATIENCE} epochs.")
                break

    print(f"\n[DONE] Best val accuracy: {best_val_acc:.1f}%")
    print(f"[DONE] Model saved to {MODEL_FILE}")

    # ── Per-class accuracy ──
    print("\n[PER-CLASS ACCURACY]")
    checkpoint = torch.load(MODEL_FILE, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    class_correct = {l: 0 for l in LETTERS}
    class_total   = {l: 0 for l in LETTERS}

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            logits  = model(X_batch)
            preds   = logits.argmax(dim=1)
            for pred, true in zip(preds.cpu(), y_batch.cpu()):
                letter = LETTERS[true.item()]
                class_total[letter]   += 1
                if pred.item() == true.item():
                    class_correct[letter] += 1

    for letter in LETTERS:
        if class_total[letter] > 0:
            acc = 100 * class_correct[letter] / class_total[letter]
            bar = "█" * int(acc // 5)
            print(f"  {letter}: {bar:<20} {acc:.0f}%")


if __name__ == "__main__":
    train()
