from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Dict, Any
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

from .transforms import TransformConfig, build_transforms

@dataclass
class SkeletonBatch:
    x: torch.Tensor  # (B,T,V,C)
    y: torch.Tensor  # (B,)

@dataclass
class SkeletonSample:
    x: torch.Tensor  # (T,V,C)
    y: torch.Tensor  # ()

def _load_any(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    suf = p.suffix.lower()
    if suf == ".npz":
        d = np.load(str(p), allow_pickle=True)
        return {k: d[k] for k in d.files}
    if suf == ".npy":
        arr = np.load(str(p), allow_pickle=True)
        if isinstance(arr, np.ndarray) and arr.dtype == object and arr.shape == ():
            obj = arr.item()
            if isinstance(obj, dict):
                return obj
        return {"x": arr}
    if suf in (".pt", ".pth"):
        obj = torch.load(str(p), map_location="cpu")
        if isinstance(obj, dict):
            return obj
        return {"x": obj}
    raise ValueError(f"Unsupported file type: {suf}")

class SkeletonDataset(Dataset):
    """General skeleton dataset loader.

    Supported:
    - .npz with {x,y} or {data,label}:
        x/data: (N,T,V,C) or (N,T,M,V,C)  (multi-person)
        y/label: (N,)
    - .npy containing x only (labels optional via separate label file)
    - .pt/.pth dict with keys (x,y)

    Output is always a single-person tensor (T,V,C), by merging multi-person
    using either `max_energy` (default) or `mean`.
    """

    def __init__(
        self,
        data_path: str,
        label_path: str | None = None,
        cfg: TransformConfig = TransformConfig(),
        seed: int = 42,
        merge_person: str = "max_energy",  # or "mean"
    ):
        self.data_path = data_path
        self.label_path = label_path
        self.cfg = cfg
        self.merge_person = merge_person
        self.transform = build_transforms(cfg, seed=seed)

        d = _load_any(data_path)
        x = d.get("x", None)
        if x is None:
            x = d.get("data", None)
        if x is None:
            raise KeyError("Cannot find 'x' or 'data' in dataset file.")
        self.x = np.asarray(x)

        y = d.get("y", None)
        if y is None:
            y = d.get("label", None)
        if y is None and label_path:
            ld = _load_any(label_path)
            y = ld.get("y", ld.get("label"))
        self.y = None if y is None else np.asarray(y).astype(np.int64)

        assert self.x.ndim in (4, 5), f"Expected x ndim 4 or 5, got {self.x.shape}"
        if self.y is not None:
            assert len(self.y) == self.x.shape[0], "Label length mismatch."

    def __len__(self) -> int:
        return self.x.shape[0]

    def _merge_person(self, x: np.ndarray) -> np.ndarray:
        # x: (T,M,V,C) -> (T,V,C)
        if x.ndim != 4:
            return x
        if self.merge_person == "mean":
            return x.mean(axis=1)
        # max_energy: choose person with max motion energy
        v = np.zeros_like(x)
        v[1:] = x[1:] - x[:-1]
        e = (v ** 2).sum(axis=(0, 2, 3))  # (M,)
        m = int(e.argmax())
        return x[:, m]

    def __getitem__(self, idx: int) -> SkeletonSample:
        xi = self.x[idx]  # (T,V,C) or (T,M,V,C)
        if xi.ndim == 4:
            xi = self._merge_person(xi)
        xi = self.transform(xi)  # (T,V,C)
        yi = -1 if self.y is None else int(self.y[idx])
        return SkeletonSample(
            x=torch.from_numpy(xi),
            y=torch.tensor(yi, dtype=torch.long),
        )

def default_collate(batch):
    xs = torch.stack([b.x for b in batch], dim=0)
    ys = torch.stack([b.y for b in batch], dim=0)
    return SkeletonBatch(xs, ys)

class SyntheticSkeletonDataset(Dataset):
    """Toy dataset for sanity checks."""
    def __init__(self, n: int = 2048, num_classes: int = 60, T: int = 64, V: int = 25, C: int = 3, seed: int = 123):
        rng = np.random.default_rng(seed)
        self.x = rng.normal(size=(n, T, V, C)).astype(np.float32)
        self.y = rng.integers(0, num_classes, size=(n,), dtype=np.int64)
    def __len__(self): return len(self.y)
    def __getitem__(self, idx: int):
        return SkeletonSample(torch.from_numpy(self.x[idx]), torch.tensor(int(self.y[idx]), dtype=torch.long))
