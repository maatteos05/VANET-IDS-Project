#!/usr/bin/env python3
"""
fuse_dst.py
-----------
Fuses predictions from BiLSTM and LightGBM using Dempster-Shafer Theory (DST).
"""

import numpy as np
import torch
import lightgbm as lgb
from pathlib import Path
from train_bilstm_multiclass import BiLSTM_IDS, load_data

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_bilstm_predictions(vec_path, model_path, batch_size=128):
    dataset = load_data(vec_path)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size)
    
    num_classes = len(set(dataset.tensors[2].numpy()))
    msg_vocab_size = int(dataset.tensors[1].max().item()) + 1

    model = BiLSTM_IDS(
        input_dim=3,
        msg_vocab_size=msg_vocab_size,
        msg_embed_dim=4,
        hidden_dim=64,
        num_classes=num_classes,
        dropout_rate=0.2
    ).to(DEVICE)

    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    all_probs = []
    with torch.no_grad():
        for x_num, x_msg, _ in loader:
            x_num, x_msg = x_num.to(DEVICE), x_msg.to(DEVICE)
            outputs = model(x_num, x_msg)
            probs = torch.softmax(outputs, dim=1)
            all_probs.append(probs.cpu().numpy())

    return np.vstack(all_probs)

def load_lightgbm_predictions(vec_path, model_path):
    data = np.load(vec_path)
    X = np.concatenate([data["X_num"].reshape(data["X_num"].shape[0], -1), data["X_msg"].reshape(data["X_msg"].shape[0], -1)], axis=1)

    booster = lgb.Booster(model_file=model_path)
    preds = booster.predict(X, raw_score=False)
    
    if preds.ndim == 1:  # binary
        preds = np.stack([1 - preds, preds], axis=1)
    return preds

def dst_fusion(probs1, probs2):
    """ Fuse class probabilities using DST rule. """
    assert probs1.shape == probs2.shape
    fused = []
    for p1, p2 in zip(probs1, probs2):
        m1 = p1 / p1.sum()
        m2 = p2 / p2.sum()

        fused_m = np.zeros_like(m1)
        conflict = 0.0
        for i in range(len(m1)):
            for j in range(len(m2)):
                if i == j:
                    fused_m[i] += m1[i] * m2[j]
                else:
                    conflict += m1[i] * m2[j]

        if conflict < 1:
            fused_m /= (1 - conflict)
        else:
            fused_m = (m1 + m2) / 2  # fallback to averaging

        fused.append(fused_m)
    return np.array(fused)

def evaluate_fused(fused_probs, true_labels):
    preds = fused_probs.argmax(axis=1)
    acc = (preds == true_labels).mean()
    print(f"\n🎯 Fused Accuracy: {acc:.4f}")
    return acc

def main():
    vec_path = Path("vectors/test_small.npz")
    bilstm_model_path = Path("models/bilstm/bilstm_model.pt")
    lgb_model_path = Path("models/lightgbm/lightgbm_model.txt")

    print("📦 Loading BiLSTM predictions...")
    bilstm_probs = load_bilstm_predictions(vec_path, bilstm_model_path)

    print("🌲 Loading LightGBM predictions...")
    lgb_probs = load_lightgbm_predictions(vec_path, lgb_model_path)

    print("🔁 Performing DST fusion...")
    fused_probs = dst_fusion(bilstm_probs, lgb_probs)

    true_labels = np.load(vec_path)["y"]
    evaluate_fused(fused_probs, true_labels)

if __name__ == "__main__":
    main()

