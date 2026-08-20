#!/usr/bin/env python3
"""
split_dataset.py
----------------
Stratified split of vanet_dataset.csv into x/y train/val/test CSVs for multi-class classification.

It uses the `attackType` column as the label:
- attackType if present
- "normal" if the message is not an attack

Saves:
- x_train.csv, y_train.csv
- x_val.csv, y_val.csv
- x_test.csv, y_test.csv

Usage:
python src/split_dataset.py \
       --csv data/vanet_dataset.csv \
       --out_dir splits \
       --train_frac 0.70 --val_frac 0.15 --seed 42
"""

import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

def save_xy(df, prefix, out_dir):
    X = df.drop(columns=["label"])
    y = df["label"]
    X.to_csv(out_dir / f"x_{prefix}.csv", index=False)
    y.to_csv(out_dir / f"y_{prefix}.csv", index=False, header=True)

def main(args):
    df = pd.read_csv(args.csv)

    # Define label: attackType or "normal"
    if "attackType" not in df.columns:
        raise ValueError("Missing required 'attackType' column.")

    df["label"] = df["attackType"].fillna("normal")

    # Stratified split: train vs (val + test)
    df_train, df_temp = train_test_split(
        df, test_size=(1 - args.train_frac), stratify=df["label"], random_state=args.seed
    )

    # Stratified split: val vs test
    val_frac_adjusted = args.val_frac / (1 - args.train_frac)
    df_val, df_test = train_test_split(
        df_temp, test_size=(1 - val_frac_adjusted), stratify=df_temp["label"], random_state=args.seed
    )

    # Save to disk
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    save_xy(df_train, "train", out_dir)
    save_xy(df_val,   "val",   out_dir)
    save_xy(df_test,  "test",  out_dir)

    print(f"\n✅ Saved multi-class splits to {out_dir}")
    print(f" - Train: {len(df_train)}")
    print(f" - Val:   {len(df_val)}")
    print(f" - Test:  {len(df_test)}")

    print("\n📊 Label Distribution in Train Set:")
    print(df_train["label"].value_counts())

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv",         required=True)
    p.add_argument("--out_dir",     default="splits")
    p.add_argument("--train_frac",  type=float, default=0.70)
    p.add_argument("--val_frac",    type=float, default=0.15)
    p.add_argument("--seed",        type=int,   default=42)
    main(p.parse_args())
