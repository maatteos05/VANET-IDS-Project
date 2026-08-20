import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from itertools import product

from train_bilstm_multiclass import BiLSTM_IDS, evaluate  # reuse your existing model + eval

# ─── Hyperparameter Search Space ─────────────────────────────────────────────
HYPERPARAMS = {
    "hidden_dim": [32, 64],
    "msg_embed_dim": [4, 8],
    "dropout_rate": [0.1, 0.2],
    "lr": [1e-3, 5e-4],
    "batch_size": [64],
}

# ─── Data Loading ────────────────────────────────────────────────────────────
def load_data(path, batch_size):
    data = np.load(path)
    X_num = torch.tensor(data["X_num"], dtype=torch.float32)
    X_msg = torch.tensor(data["X_msg"], dtype=torch.long)
    y = torch.tensor(data["y"], dtype=torch.long)
    ds = TensorDataset(X_num, X_msg, y)
    return DataLoader(ds, batch_size=batch_size, shuffle=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
train_ds = load_data("vectors/train_small.npz", 64)
val_ds   = load_data("vectors/val_small.npz", 64)

msg_vocab_size = int(np.max(np.load("vectors/train_small.npz")["X_msg"])) + 1
num_classes = len(set(np.load("vectors/train_small.npz")["y"]))

# ─── Training Function ───────────────────────────────────────────────────────
def train_one_run(params):
    model = BiLSTM_IDS(
        input_dim=3,
        msg_vocab_size=msg_vocab_size,
        msg_embed_dim=params['msg_embed_dim'],
        hidden_dim=params['hidden_dim'],
        num_classes=num_classes,
        dropout_rate=params['dropout_rate']
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=params['lr'])
    criterion = nn.CrossEntropyLoss()

    train_loader = load_data("vectors/train_small.npz", params['batch_size'])
    val_loader   = load_data("vectors/val_small.npz", params['batch_size'])

    for epoch in range(5):  # Keep it short
        model.train()
        for X_num, X_msg, y in train_loader:
            X_num, X_msg, y = X_num.to(device), X_msg.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(X_num, X_msg)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

    _, val_acc = evaluate(model, val_loader, device)
    return val_acc

# ─── Grid Search ─────────────────────────────────────────────────────────────
combinations = list(product(*HYPERPARAMS.values()))
keys = list(HYPERPARAMS.keys())

print(f"\n🔍 Starting hyperparameter tuning: {len(combinations)} combinations\n")

best_acc = 0
best_params = {}

for combo in combinations:
    params = dict(zip(keys, combo))
    val_acc = train_one_run(params)
    print(f"→ Val Acc: {val_acc:.4f} | Params: {params}")

    if val_acc > best_acc:
        best_acc = val_acc
        best_params = params

print("\n🏁 Best Run:")
print(f"Accuracy: {best_acc:.4f}")
print(f"Params:   {best_params}")
