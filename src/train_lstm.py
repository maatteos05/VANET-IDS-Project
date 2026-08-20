#!/usr/bin/env python3
"""
train_lstm_binary.py
--------------------
Train a Bi-LSTM model for binary classification (normal vs. attack) with early stopping.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from pathlib import Path
from tqdm import tqdm
import copy

# ─── Hyperparameters ──────────────────────────────────────────────────────────
VEC_DIR      = Path("vectors")
SEQ_LEN      = 20
INPUT_DIM    = 3
MSG_EMBED    = 8
HIDDEN_DIM   = 64
NUM_LAYERS   = 2
DROPOUT      = 0.2
BATCH_SIZE   = 128
LR           = 1e-3
EPOCHS       = 30
PATIENCE     = 3
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── Model ────────────────────────────────────────────────────────────────────

class BiLSTM(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, msg_vocab=10, msg_embed=MSG_EMBED, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.embedding = nn.Embedding(msg_vocab, msg_embed)
        self.lstm = nn.LSTM(
            input_size=input_dim + msg_embed,
            hidden_size=hidden_dim,
            num_layers=NUM_LAYERS,
            batch_first=True,
            dropout=DROPOUT,
            bidirectional=True,
        )
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x_num, x_msg):
        x_msg = self.embedding(x_msg)
        x = torch.cat([x_num, x_msg], dim=2)
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.fc(last).squeeze(1)

# ─── Data Loading ─────────────────────────────────────────────────────────────

def load_data(vec_dir: Path, split: str, batch_size=BATCH_SIZE):
    data = np.load(vec_dir / f"{split}_small.npz")
    Xn = torch.tensor(data["X_num"], dtype=torch.float32)
    Xm = torch.tensor(data["X_msg"], dtype=torch.long)
    y  = torch.tensor(data["y"], dtype=torch.float32)
    ds = TensorDataset(Xn, Xm, y)
    return DataLoader(ds, batch_size=batch_size, shuffle=(split=="train"))

# ─── Training ─────────────────────────────────────────────────────────────────

def train_epoch(model, loader, loss_fn, optimizer, epoch):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    loop = tqdm(loader, desc=f"📊 Epoch {epoch}", leave=False)

    for xb, mb, yb in loop:
        xb, mb, yb = xb.to(DEVICE), mb.to(DEVICE), yb.to(DEVICE)
        logits = model(xb, mb)
        loss = loss_fn(logits, yb)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        preds = (torch.sigmoid(logits) > 0.5).long()
        correct += (preds == yb.long()).sum().item()
        total_loss += loss.item() * len(yb)
        total += len(yb)

        loop.set_postfix(loss=loss.item(), acc=correct / total)

    return total_loss / total, correct / total

def evaluate(model, loader, loss_fn):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for xb, mb, yb in loader:
            xb, mb, yb = xb.to(DEVICE), mb.to(DEVICE), yb.to(DEVICE)
            logits = model(xb, mb)
            loss = loss_fn(logits, yb)

            preds = (torch.sigmoid(logits) > 0.5).long()
            correct += (preds == yb.long()).sum().item()
            total_loss += loss.item() * len(yb)
            total += len(yb)

    return total_loss / total, correct / total

# ─── Main ─────────────────────────────────────────────────────────────────────

def main():

    train_loader = load_data(VEC_DIR, "train")
    val_loader   = load_data(VEC_DIR, "val")
    test_loader  = load_data(VEC_DIR, "test")

    vocab_size = int(np.max(np.load(VEC_DIR / "train_small.npz")["X_msg"])) + 1
    model = BiLSTM(msg_vocab=vocab_size).to(DEVICE)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    print("🚀 Starting training...\n")
    best_val_loss = float('inf')
    best_model = None
    patience_counter = 0

    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, loss_fn, optimizer, epoch)
        va_loss, va_acc = evaluate(model, val_loader, loss_fn)
        print(f"✅ Epoch {epoch:2} | Train Loss: {tr_loss:.4f} Acc: {tr_acc:.4f} | Val Loss: {va_loss:.4f} Acc: {va_acc:.4f}")

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_model = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"⏳ No improvement. Patience: {patience_counter}/{PATIENCE}")
            if patience_counter >= PATIENCE:
                print("🛑 Early stopping triggered.")
                break

    if best_model:
        model.load_state_dict(best_model)
        model_save_dir = Path("models/bilstm")
        model_save_dir.mkdir(exist_ok=True, parents=True)
        model_save_path = model_save_dir / "bilstm_binary.pt"
        torch.save(model.state_dict(), model_save_path)
        print(f"\n💾 Best model saved to {model_save_path}")

    te_loss, te_acc = evaluate(model, test_loader, loss_fn)
    print(f"🧪 Test Accuracy: {te_acc:.4f}")

if __name__ == "__main__":
    main()
