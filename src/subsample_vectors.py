#!/usr/bin/env python3
"""
subsample_vectors.py
---------------------
Randomly subsample vectorized datasets to speed up training.

Creates: train_small.npz, val_small.npz, test_small.npz
"""

import numpy as np
from pathlib import Path
import argparse

def subsample_npz(in_path, out_path, frac):
    data = np.load(in_path)
    n = len(data['y'])
    k = max(1, int(frac * n))
    idx = np.random.choice(n, size=k, replace=False)

    np.savez_compressed(out_path,
        X_num=data['X_num'][idx],
        X_msg=data['X_msg'][idx],
        y=data['y'][idx])
    
    print(f"✅ {out_path.name}: {k:,} samples (from {n:,})")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vec_dir", default="vectors")
    parser.add_argument("--frac", type=float, default=0.1, help="Fraction to keep (0 < frac ≤ 1)")
    args = parser.parse_args()

    vec_dir = Path(args.vec_dir)

    for split in ["train", "val", "test"]:
        in_path = vec_dir / f"{split}.npz"
        out_path = vec_dir / f"{split}_small.npz"
        subsample_npz(in_path, out_path, args.frac)

if __name__ == "__main__":
    main()
