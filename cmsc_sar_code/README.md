# CMSC-SAR (Reference Implementation)

This repo provides a clean, modular PyTorch implementation of the **core pipeline** described in the paper:
**"A cross-model spatiotemporal cooperative sports action recognition model based on structural alignment and semantic center constraints"**.

It implements:
- Three base skeleton models (lightweight but faithful to the paper-level operators):
  - PoseConv3D (heatmap-volume + 3D CNN)
  - MS-G3D (multi-scale graph conv + cross-spacetime)
  - DSTA-Net (decoupled spatial-temporal attention)
- Four CMSC-SAR collaboration stages:
  1) CSAF: Cross-model Structural Alignment Framework (projection + topology smoothing + cross-model alignment)
  2) CSME: Cross-model Spatiotemporal Mutual-Enhancement (key-frame attention sharing + multi-scale prior sharing + routing)
  3) SCC: Semantic-Center Constraint (center loss + separation)
  4) TSCF: Temporal-Semantic Collaborative Fusion (semantic gating + temporal consistency + adaptive weighting + reliability check)

## Install
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121  # example
pip install numpy tqdm
```

## Data format

Default loader expects `.npz` with:
- `x`: float32, shape (N, T, V, C)  (frames, joints, channels)
- `y`: int64, shape (N,)

Example:
```python
np.savez("train.npz", x=X, y=Y)
```

## Train
```bash
python tools/train.py \
  --train /path/train.npz \
  --val /path/val.npz \
  --num-classes 60 \
  --epochs 100 \
  --batch-size 32 \
  --seq-len 64
```

If you do not provide `--train/--val`, the script will run on a synthetic toy dataset for sanity-check.

## Notes
This is a **research-friendly** implementation (clear code, modular, easy to swap with official backbones).
If you want a strict reproduction with official MMSkeleton/MMACTION2 models, you can replace the backbones
under `cmsc_sar/models/backbones/` while keeping the collaboration logic in `cmsc_sar/models/cmsc/`.


## Dataset preprocessing helpers

- Convert PySKL/MMACTION2 style `*.pkl` annotations to `*.npz`:
```bash
python tools/build_npz_from_pyskl.py --ann train.pkl --out train_full.npz --key keypoint --label-key label
```
- Split an `npz` into train/val:
```bash
python tools/split_npz.py --inp train_full.npz --out-train train.npz --out-val val.npz --val-ratio 0.2
```
