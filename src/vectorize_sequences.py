#!/usr/bin/env python3
"""
vectorize_sequences.py
-----------------------
Convert split CSVs into vector/tensor files for Bi-LSTM training.

Supports multi-class classification:
- Encodes `label` into integer class IDs
- msgType → int ID (shared vocab)
- z-score normalizes posX, posY, speed (using train stats)
- Generates fixed-length sequences with left-padding

Outputs:
- vectors/train.npz, val.npz, test.npz
- vectors/meta.pkl  (msg2id, label2id, mu, sigma, seq_len)
"""

import argparse, pickle, numpy as np, pandas as pd
from pathlib import Path

def build_dataset(df, seq_len, msg2id=None, label2id=None, mu=None, sigma=None, fit=False):
    if fit:
        mu = df[["posX", "posY", "speed"]].mean()
        sigma = df[["posX", "posY", "speed"]].std()
        msg2id = {t: i for i, t in enumerate(sorted(df["msgType"].unique()))}
        label2id = {label: i for i, label in enumerate(sorted(df["label"].unique()))}

    df["msgId"] = df["msgType"].map(msg2id)
    df["labelId"] = df["label"].map(label2id)
    df[["posX", "posY", "speed"]] = (df[["posX", "posY", "speed"]] - mu) / (sigma + 1e-6)

    Xnum, Xmsg, y = [], [], []
    for _sid, g in df.sort_values("timestamp").groupby("senderId"):
        arr = g[["posX", "posY", "speed", "msgId", "labelId"]].values
        for i in range(max(1, len(arr) - seq_len + 1)):
            seq = arr[i:i+seq_len]
            if len(seq) < seq_len:
                pad = np.zeros((seq_len - len(seq), seq.shape[1]))
                pad[:, -1] = seq[-1, -1]  # replicate label
                seq = np.vstack([pad, seq])
            Xnum.append(seq[:, :3])   # posX, posY, speed
            Xmsg.append(seq[:, 3])    # msgId
            y.append(seq[-1, 4])      # labelId
    return np.stack(Xnum), np.stack(Xmsg), np.array(y), msg2id, label2id, mu, sigma

def main(args):
    split_dir = Path(args.split_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True, parents=True)

    # Load train
    train = pd.read_csv(split_dir / "x_train.csv")
    y_train = pd.read_csv(split_dir / "y_train.csv")
    train["label"] = y_train.iloc[:, 0]

    Xn_tr, Xm_tr, y_tr, msg2id, label2id, mu, sigma = build_dataset(train, args.seq_len, fit=True)
    np.savez_compressed(out_dir / "train.npz", X_num=Xn_tr, X_msg=Xm_tr, y=y_tr)

    # Load val and test
    for split in ["val", "test"]:
        df = pd.read_csv(split_dir / f"x_{split}.csv")
        y = pd.read_csv(split_dir / f"y_{split}.csv")
        df["label"] = y.iloc[:, 0]

        Xn, Xm, y_out, *_ = build_dataset(df, args.seq_len, msg2id, label2id, mu, sigma)
        np.savez_compressed(out_dir / f"{split}.npz", X_num=Xn, X_msg=Xm, y=y_out)

    # Save meta
    with open(out_dir / "meta.pkl", "wb") as f:
        pickle.dump(dict(
            msg2id=msg2id,
            label2id=label2id,
            mu=mu,
            sigma=sigma,
            seq_len=args.seq_len
        ), f)

    print(f"✅ Vectors saved to {out_dir}")
    print(f" - Train: {len(y_tr)}")
    print(f" - Val:   {len(np.load(out_dir / 'val.npz')['y'])}")
    print(f" - Test:  {len(np.load(out_dir / 'test.npz')['y'])}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split_dir", default="splits")
    parser.add_argument("--out_dir", default="vectors")
    parser.add_argument("--seq_len", type=int, default=20)
    main(parser.parse_args())
