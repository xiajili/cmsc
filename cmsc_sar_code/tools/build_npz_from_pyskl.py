from __future__ import annotations
import argparse
from pathlib import Path
import pickle
import numpy as np
from tqdm import tqdm

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ann', type=str, required=True, help='pyskl/mmaction style annotation pkl')
    ap.add_argument('--out', type=str, required=True, help='output npz')
    ap.add_argument('--key', type=str, default='keypoint', help='key in data dict: keypoint / data / etc')
    ap.add_argument('--label-key', type=str, default='label', help='label field in ann item')
    ap.add_argument('--max-frames', type=int, default=0, help='0 means keep original')
    return ap.parse_args()

def main():
    args = parse_args()
    ann_path = Path(args.ann)
    with open(ann_path, 'rb') as f:
        ann = pickle.load(f)

    # Typical: list of dicts; each dict has 'keypoint' with shape (T,M,V,C) or (T,V,C)
    xs, ys = [], []
    for item in tqdm(ann, desc='Loading'):
        kp = item.get(args.key, None)
        if kp is None:
            # fallback common names
            kp = item.get('data', item.get('x'))
        if kp is None:
            raise KeyError(f"Cannot find key '{args.key}' in an item.")
        kp = np.asarray(kp).astype(np.float32)

        if args.max_frames and kp.shape[0] > args.max_frames:
            kp = kp[:args.max_frames]

        label = item.get(args.label_key, item.get('y'))
        if label is None:
            raise KeyError(f"Cannot find label key '{args.label_key}'.")
        xs.append(kp)
        ys.append(int(label))

    # pad to max length so we can pack into npz
    maxT = max(x.shape[0] for x in xs)
    # determine dims
    ex = xs[0]
    if ex.ndim == 3:  # (T,V,C)
        V, C = ex.shape[1], ex.shape[2]
        packed = np.zeros((len(xs), maxT, V, C), dtype=np.float32)
        for i,x in enumerate(xs):
            packed[i, :x.shape[0]] = x
    elif ex.ndim == 4:  # (T,M,V,C)
        M, V, C = ex.shape[1], ex.shape[2], ex.shape[3]
        packed = np.zeros((len(xs), maxT, M, V, C), dtype=np.float32)
        for i,x in enumerate(xs):
            packed[i, :x.shape[0]] = x
    else:
        raise ValueError(f"Unexpected keypoint shape: {ex.shape}")

    y = np.asarray(ys, dtype=np.int64)
    np.savez(args.out, x=packed, y=y)
    print(f"Saved: {args.out} | x={packed.shape} y={y.shape}")

if __name__ == '__main__':
    main()
