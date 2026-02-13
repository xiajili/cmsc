from __future__ import annotations
import argparse
import numpy as np
from pathlib import Path

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inp', type=str, required=True)
    ap.add_argument('--out-train', type=str, required=True)
    ap.add_argument('--out-val', type=str, required=True)
    ap.add_argument('--val-ratio', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=42)
    return ap.parse_args()

def main():
    args = parse_args()
    d = np.load(args.inp, allow_pickle=True)
    x = d['x']
    y = d['y']
    n = len(y)
    rng = np.random.default_rng(args.seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    nv = int(n * args.val_ratio)
    val_idx = idx[:nv]
    tr_idx = idx[nv:]
    np.savez(args.out_train, x=x[tr_idx], y=y[tr_idx])
    np.savez(args.out_val, x=x[val_idx], y=y[val_idx])
    print(f"train={len(tr_idx)} val={len(val_idx)}")

if __name__ == '__main__':
    main()
