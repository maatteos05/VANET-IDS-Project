#!/usr/bin/env python3
"""
train_lightgbm.py
-----------------
Train a LightGBM model for multi-class classification using flattened vectorized VANET data.

Inputs:
- vectors/train_small.npz
- vectors/val_small.npz
- vectors/test_small.npz

Saves:
- models/lightgbm_model.txt
- models/lightgbm_metrics.txt
- models/lightgbm_feature_importance.png
"""

import numpy as np
import lightgbm as lgb
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import os
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support


# ─── Hyperparameters ─────────────────────────────────────────────────────────
NUM_BOOST_ROUND = 100
EARLY_STOPPING_ROUNDS = 10
VERBOSE_EVAL = 10

# ─── Feature Mapping ─────────────────────────────────────────────────────────
# These are the features used in X_num (3 numerical features per timestep)
num_feature_names = ["posX", "posY", "speed"]

# ─── Utilities ───────────────────────────────────────────────────────────────
def load_flattened(path: Path):
    data = np.load(path)
    X_num = data["X_num"].reshape((len(data["X_num"]), -1))  # [N, seq_len * 3]
    X_msg = data["X_msg"].reshape((len(data["X_msg"]), -1))  # [N, seq_len]
    X = np.hstack([X_num, X_msg])
    y = data["y"]

    # Infer seq_len
    seq_len = X_num.shape[1] // len(num_feature_names)

    # Build feature names
    num_features = [f"{feat}_t{i}" for i in range(seq_len) for feat in num_feature_names]
    msg_features = [f"msg_t{i}" for i in range(seq_len)]
    feature_names = num_features + msg_features

    return X, y, feature_names

def save_metrics(y_true, y_pred, out_path):
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred)
    with open(out_path, "w") as f:
        f.write(f"Accuracy: {acc:.4f}\n\n")
        f.write(report)
    print(f"📄 Metrics saved to {out_path}")

# ─── Main Training Script ─────────────────────────────────────────────────────
def main():
    vec_dir = Path("vectors")
    model_dir = Path("models/lightgbm")
    model_dir.mkdir(exist_ok=True, parents=True)

    print("📦 Loading datasets...")
    X_train, y_train, feature_names = load_flattened(vec_dir / "train_small.npz")
    X_val, y_val, _ = load_flattened(vec_dir / "val_small.npz")
    X_test, y_test, _ = load_flattened(vec_dir / "test_small.npz")

    num_classes = len(np.unique(y_train))
    print(f"🔢 Detected {num_classes} classes")

    print("🚀 Training LightGBM...")
    train_data = lgb.Dataset(X_train, label=y_train, feature_name=feature_names)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    params = {
        "objective": "multiclass",
        "num_class": num_classes,
        "metric": "multi_logloss",
        "learning_rate": 0.1,
        "num_leaves": 31,
        "max_depth": -1,
        "verbosity": -1,
        "seed": 42,
    }

    model = lgb.train(
        params,
        train_data,
        num_boost_round=NUM_BOOST_ROUND,
        valid_sets=[train_data, val_data],
        valid_names=["train", "val"],
        callbacks=[
            lgb.early_stopping(EARLY_STOPPING_ROUNDS),
            lgb.log_evaluation(VERBOSE_EVAL)
        ]
    )

    # Save model
    model_path = model_dir / "lightgbm_model.txt"
    model.save_model(str(model_path))
    print(f"💾 Model saved to {model_path}")

    # ─── Evaluation ──────────────────────────────────────────────────────────
    

    model_path = model_dir / "lightgbm_model.txt"
    test_path="vectors/test_small.npz"
    print("📦 Loading test data for LightGBM...")
    data = np.load(test_path)
    X_num = data["X_num"].reshape((len(data["X_num"]), -1))  # [N, seq_len * 3]
    X_msg = data["X_msg"].reshape((len(data["X_msg"]), -1))  # [N, seq_len]
    X_test = np.hstack([X_num, X_msg])
    y_test = data["y"]

    print("🌲 Loading trained LightGBM model...")
    model = lgb.Booster(model_file=str(model_path))

    print("🔍 Making predictions...")
    y_pred_proba = model.predict(X_test)
    y_pred = np.argmax(y_pred_proba, axis=1)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    
    print(f"\n🧪 LightGBM Test Accuracy: {acc:.4f}")
    print("📊 Classification Report:\n")
    print(report)

    # Save report to file
    output_path = model_dir / "lightgbm_evaluation_report.txt"
    with open(output_path, "w") as f:
        f.write(f"LightGBM Test Accuracy: {acc:.4f}\n\n")
        f.write(report)
    print(f"💾 Evaluation report saved to {output_path}")

    # Optional: Plot per-class metrics
    print("📈 Plotting per-class metrics...")
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, zero_division=0)
    num_classes = len(np.unique(y_test))
    labels = [f"Class {i}" for i in range(num_classes)]

    x = range(num_classes)
    plt.figure(figsize=(10, 6))
    plt.bar(x, precision, width=0.25, label="Precision", align='center')
    plt.bar([i + 0.25 for i in x], recall, width=0.25, label="Recall", align='center')
    plt.bar([i + 0.50 for i in x], f1, width=0.25, label="F1-score", align='center')

    plt.xlabel("Class")
    plt.ylabel("Score")
    plt.title("Per-Class Precision, Recall, and F1 Score (LightGBM)")
    plt.xticks([i + 0.25 for i in x], labels)
    plt.legend()
    plt.tight_layout()
    class_metrics_path = model_dir / "lightgbm_class_metrics.png"
    plt.savefig(class_metrics_path)
    plt.show()
    print(f"✅ Plot saved as {class_metrics_path}")


    # ─── Feature Importance Plot ─────────────────────────────────────────────
    print("\n📊 Plotting feature importance...")
    lgb.plot_importance(model, max_num_features=20, importance_type='gain')
    plt.title("Top 20 Feature Importances (by Gain)")
    plt.tight_layout()
    plt.savefig(model_dir / "lightgbm_feature_importance.png")
    plt.show()

    # ─── Training Accuracy ─────────────────────────────────────────────
    y_pred_train = model.predict(X_train)
    y_pred_train_labels = np.argmax(y_pred_train, axis=1)
    train_acc = accuracy_score(y_train, y_pred_train_labels)
    print(f"\n🎯 Training Accuracy: {train_acc:.4f}")

if __name__ == "__main__":
    main()

