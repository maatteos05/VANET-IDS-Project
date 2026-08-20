#!/usr/bin/env python3
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import sys
import os
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support


# ─── Hyperparameters ─────────────────────────────────────────────────────────
hparams = {
    "input_dim": 3,
    "msg_embed_dim": 4,
    "hidden_dim": 64,
    "dropout_rate": 0.2,
    "learning_rate": 1e-3,
    "batch_size": 64,
    "num_epochs": 30
}


# ─── Model Definition ────────────────────────────────────────────────────────
class BiLSTM_IDS(nn.Module):
    def __init__(self, input_dim, msg_vocab_size, msg_embed_dim, hidden_dim, num_classes, dropout_rate=0.2):
        super(BiLSTM_IDS, self).__init__()
        self.msg_embed = nn.Embedding(num_embeddings=msg_vocab_size, embedding_dim=msg_embed_dim)
        self.lstm = nn.LSTM(
            input_size=input_dim + msg_embed_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            dropout=dropout_rate,
            batch_first=True,
            bidirectional=True
        )
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x_num, x_msg):
        x_msg_emb = self.msg_embed(x_msg)
        x = torch.cat([x_num, x_msg_emb], dim=2)
        lstm_out, _ = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        out = self.fc(last_output)
        return out

# ─── Utilities ───────────────────────────────────────────────────────────────
def load_data(path):
    data = np.load(path)
    X_num = torch.tensor(data["X_num"], dtype=torch.float32)
    X_msg = torch.tensor(data["X_msg"], dtype=torch.long)
    y = torch.tensor(data["y"], dtype=torch.long)
    return TensorDataset(X_num, X_msg, y)

def evaluate(model, loader, device):
    model.eval()
    correct, total, loss_sum = 0, 0, 0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for X_num, X_msg, y in loader:
            X_num, X_msg, y = X_num.to(device), X_msg.to(device), y.to(device)
            outputs = model(X_num, X_msg)
            loss = criterion(outputs, y)
            preds = outputs.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
            loss_sum += loss.item() * y.size(0)
    return loss_sum / total, correct / total

# ─── Training Script ─────────────────────────────────────────────────────────
# def train():
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     print("📦 Loading data...")
#     train_ds = load_data("vectors/train_small.npz")
#     val_ds = load_data("vectors/val_small.npz")

#     train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
#     val_loader = DataLoader(val_ds, batch_size=64)

#     num_classes = len(set(train_ds.tensors[2].numpy()))
#     msg_vocab_size = int(train_ds.tensors[1].max().item()) + 1

#     model = BiLSTM_IDS(
#         input_dim=3,
#         msg_vocab_size=msg_vocab_size,
#         msg_embed_dim=4,
#         hidden_dim=64,
#         num_classes=num_classes,
#         dropout_rate=0.2
#     ).to(device)

#     optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
#     criterion = nn.CrossEntropyLoss()

#     train_accs = []
#     val_accs = []
#     train_losses = []
#     val_losses = []

#     print("🚀 Starting training...\n")
#     for epoch in range(1, 11):
#         model.train()
#         total_loss, correct, total = 0, 0, 0

#         for i, (X_num, X_msg, y) in enumerate(train_loader, 1):
#             X_num, X_msg, y = X_num.to(device), X_msg.to(device), y.to(device)
#             optimizer.zero_grad()
#             outputs = model(X_num, X_msg)
#             loss = criterion(outputs, y)
#             loss.backward()
#             optimizer.step()

#             total_loss += loss.item() * y.size(0)
#             correct += (outputs.argmax(dim=1) == y).sum().item()
#             total += y.size(0)

#             # Print batch progress
#             sys.stdout.write(f"\r📊 Epoch {epoch} | Batch {i}/{len(train_loader)} "
#                              f"| Loss: {total_loss/total:.4f} | Acc: {correct/total:.4f}")
#             sys.stdout.flush()

#         epoch_loss = total_loss / total
#         epoch_acc = correct / total

#         val_loss, val_acc = evaluate(model, val_loader, device)

#         train_losses.append(epoch_loss)
#         train_accs.append(epoch_acc)
#         val_losses.append(val_loss)
#         val_accs.append(val_acc)

#         print(f"\n✅ Epoch {epoch} completed | Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f} "
#               f"| Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}\n")

#     torch.save(model.state_dict(), "bilstm_model.pt")
#     print("💾 Model saved to bilstm_model.pt")

def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        nn.init.constant_(m.bias, 0)

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("📦 Loading data...")
    train_ds = load_data("vectors/train_small.npz")
    val_ds = load_data("vectors/val_small.npz")

    train_loader = DataLoader(train_ds, batch_size=hparams["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=hparams["batch_size"])

    num_classes = len(set(train_ds.tensors[2].numpy()))
    msg_vocab_size = int(train_ds.tensors[1].max().item()) + 1

    model = BiLSTM_IDS(
        input_dim=hparams["input_dim"],
        msg_vocab_size=msg_vocab_size,
        msg_embed_dim=hparams["msg_embed_dim"],
        hidden_dim=hparams["hidden_dim"],
        num_classes=num_classes,
        dropout_rate=hparams["dropout_rate"]
    ).to(device)

    model.apply(init_weights)

    optimizer = torch.optim.Adam(model.parameters(), lr=hparams["learning_rate"], weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    train_accs, val_accs = [], []
    train_losses, val_losses = [], []

    print("🚀 Starting training...\n")
    for epoch in range(1, hparams["num_epochs"] + 1):
        model.train()
        total_loss, correct, total = 0, 0, 0

        for i, (X_num, X_msg, y) in enumerate(train_loader, 1):
            X_num, X_msg, y = X_num.to(device), X_msg.to(device), y.to(device)
            optimizer.zero_grad()
            outputs = model(X_num, X_msg)
            loss = criterion(outputs, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += loss.item() * y.size(0)
            correct += (outputs.argmax(dim=1) == y).sum().item()
            total += y.size(0)

            sys.stdout.write(f"\r📊 Epoch {epoch} | Batch {i}/{len(train_loader)} "
                             f"| Loss: {total_loss/total:.4f} | Acc: {correct/total:.4f}")
            sys.stdout.flush()

        scheduler.step()  # Adjust learning rate

        epoch_loss = total_loss / total
        epoch_acc = correct / total
        val_loss, val_acc = evaluate(model, val_loader, device)

        train_losses.append(epoch_loss)
        train_accs.append(epoch_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print(f"\n✅ Epoch {epoch} | Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f} "
              f"| Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | LR: {scheduler.get_last_lr()[0]:.5f}\n")

    Path("models/bilstm").mkdir(exist_ok=True, parents=True)
    torch.save(model.state_dict(), "models/bilstm/bilstm_model.pt")
    print("💾 Model saved to models/bilstm/bilstm_model.pt")

    # Plot accuracy & loss
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_accs, label="Train Acc", color='blue')
    plt.plot(val_accs, label="Val Acc", color='red')
    plt.title("Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(train_losses, label="Train Loss", color='blue')
    plt.plot(val_losses, label="Val Loss", color='red')
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("models/bilstm/accuracy_loss_plot.png")
    plt.show()


def run_test_evaluation():
    vec_path = Path("vectors/test_small.npz")
    model_path = Path("models/bilstm/bilstm_model.pt")
    output_path = Path("models/bilstm/bilstm_evaluation_report.txt")

    if not model_path.exists():
        raise FileNotFoundError("❌ Trained model not found. Make sure models/bilstm/bilstm_model.pt exists.")
    
    print("📦 Loading test data...")
    test_ds = load_data(vec_path)
    test_loader = DataLoader(test_ds, batch_size=64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = len(set(test_ds.tensors[2].numpy()))
    msg_vocab_size = int(test_ds.tensors[1].max().item()) + 1

    model = BiLSTM_IDS(
        input_dim=3,
        msg_vocab_size=msg_vocab_size,
        msg_embed_dim=4,
        hidden_dim=64,
        num_classes=num_classes,
        dropout_rate=0.2
    ).to(device)

    model.load_state_dict(torch.load(model_path, map_location=device))
    print("✅ Model loaded.")

    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for X_num, X_msg, y in test_loader:
            X_num, X_msg = X_num.to(device), X_msg.to(device)
            outputs = model(X_num, X_msg)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y.numpy())

    acc = accuracy_score(all_labels, all_preds)
    report = classification_report(all_labels, all_preds)

    # Print results
    print(f"\n🧪 Test Accuracy: {acc:.4f}")
    print("📊 Classification Report:\n")
    print(report)

    # Save to file
    with open(output_path, "w") as f:
        f.write(f"BiLSTM Test Accuracy: {acc:.4f}\n\n")
        f.write(report)
    print(f"💾 Evaluation report saved to {output_path}")

    # Optional: Plot per-class metrics
    print("📈 Plotting per-class metrics...")
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, zero_division=0)
    labels = [f"Class {i}" for i in range(num_classes)]

    x = range(num_classes)
    plt.figure(figsize=(10, 6))
    plt.bar(x, precision, width=0.25, label="Precision", align='center')
    plt.bar([i + 0.25 for i in x], recall, width=0.25, label="Recall", align='center')
    plt.bar([i + 0.50 for i in x], f1, width=0.25, label="F1-score", align='center')

    plt.xlabel("Class")
    plt.ylabel("Score")
    plt.title("Per-Class Precision, Recall, and F1 Score")
    plt.xticks([i + 0.25 for i in x], labels)
    plt.legend()
    plt.tight_layout()
    plt.savefig("models/bilstm/bilstm_class_metrics.png")
    plt.show()
    print("✅ Plot saved as models/bilstm/bilstm_class_metrics.png")







if __name__ == "__main__":
    #train()
    run_test_evaluation()







