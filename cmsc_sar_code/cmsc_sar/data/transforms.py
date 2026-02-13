from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any, Callable, List
import math
import numpy as np
import torch

@dataclass
class TransformConfig:
    seq_len: int = 64
    random_crop: bool = True
    random_shift: bool = True
    random_flip: bool = False
    random_rot: bool = True
    rot_deg: float = 15.0
    random_scale: bool = True
    scale_range: Tuple[float,float] = (0.9, 1.1)
    jitter_std: float = 0.0
    normalize: bool = True
    center_joint: int = 0  # typically spine-base / hip (dataset dependent)
    to_bone: bool = False
    to_velocity: bool = False

def _temporal_crop(x: np.ndarray, seq_len: int, rng: np.random.Generator, random_crop: bool) -> np.ndarray:
    # x: (T,V,C) or (T,M,V,C)
    T = x.shape[0]
    if T == seq_len:
        return x
    if T < seq_len:
        # pad last frame
        pad = np.repeat(x[-1:], seq_len - T, axis=0)
        return np.concatenate([x, pad], axis=0)
    if not random_crop:
        start = (T - seq_len) // 2
        return x[start:start+seq_len]
    start = int(rng.integers(0, T - seq_len + 1))
    return x[start:start+seq_len]

def _temporal_shift(x: np.ndarray, rng: np.random.Generator, enable: bool) -> np.ndarray:
    if not enable:
        return x
    T = x.shape[0]
    shift = int(rng.integers(-T//10, T//10 + 1))
    if shift == 0:
        return x
    if shift > 0:
        pad = np.repeat(x[:1], shift, axis=0)
        return np.concatenate([pad, x[:-shift]], axis=0)
    shift = -shift
    pad = np.repeat(x[-1:], shift, axis=0)
    return np.concatenate([x[shift:], pad], axis=0)

def _random_flip(x: np.ndarray, rng: np.random.Generator, enable: bool) -> np.ndarray:
    # simple left-right mirror on x-axis (assumes x is in channel 0)
    if not enable or x.shape[-1] < 1:
        return x
    if rng.random() < 0.5:
        x = x.copy()
        x[..., 0] = -x[..., 0]
    return x

def _random_rotation(x: np.ndarray, rng: np.random.Generator, enable: bool, rot_deg: float) -> np.ndarray:
    # 3D rotation around z-axis (or 2D if C==2)
    if not enable:
        return x
    C = x.shape[-1]
    if C < 2:
        return x
    theta = (rng.random() * 2 - 1) * math.radians(rot_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    R2 = np.array([[cos_t, -sin_t],
                   [sin_t,  cos_t]], dtype=np.float32)
    x2 = x.copy()
    xy = x2[..., :2].reshape(-1, 2) @ R2.T
    x2[..., :2] = xy.reshape(x2[..., :2].shape)
    return x2

def _random_scale(x: np.ndarray, rng: np.random.Generator, enable: bool, scale_range: Tuple[float,float]) -> np.ndarray:
    if not enable:
        return x
    s = float(rng.uniform(scale_range[0], scale_range[1]))
    return x * s

def _jitter(x: np.ndarray, rng: np.random.Generator, std: float) -> np.ndarray:
    if std <= 0:
        return x
    return x + rng.normal(0, std, size=x.shape).astype(np.float32)

def _normalize(x: np.ndarray, center_joint: int = 0) -> np.ndarray:
    # center by a reference joint and scale to unit std
    # Supports (T,V,C) or (T,M,V,C)
    x2 = x.copy()
    if x2.ndim == 3:
        ref = x2[:, center_joint:center_joint+1, :]
        x2 = x2 - ref
    elif x2.ndim == 4:
        ref = x2[:, :, center_joint:center_joint+1, :]
        x2 = x2 - ref
    # scale
    std = x2.std()
    if std > 1e-6:
        x2 = x2 / std
    return x2

# Common NTU 25-joint bones (0-based) used in many repos (approx)
NTU_BONES = [
    (1, 0), (2, 1), (3, 2), (4, 3),
    (5, 0), (6, 5), (7, 6), (8, 7),
    (9, 8), (10, 9), (11, 10), (12, 11),
    (13, 0), (14, 13), (15, 14), (16, 15),
    (17, 0), (18, 17), (19, 18), (20, 19),
    (21, 2), (22, 21), (23, 22), (24, 23),
]

def to_bone(x: np.ndarray, bones=NTU_BONES) -> np.ndarray:
    # x: (T,V,C) or (T,M,V,C)
    x2 = x.copy()
    if x2.ndim == 3:
        out = np.zeros_like(x2)
        for v1, v2 in bones:
            if v1 < x2.shape[1] and v2 < x2.shape[1]:
                out[:, v1, :] = x2[:, v1, :] - x2[:, v2, :]
        return out
    elif x2.ndim == 4:
        out = np.zeros_like(x2)
        for v1, v2 in bones:
            if v1 < x2.shape[2] and v2 < x2.shape[2]:
                out[:, :, v1, :] = x2[:, :, v1, :] - x2[:, :, v2, :]
        return out
    return x2

def to_velocity(x: np.ndarray) -> np.ndarray:
    # x: (T,V,C) or (T,M,V,C)
    x2 = x.copy()
    v = np.zeros_like(x2)
    v[1:] = x2[1:] - x2[:-1]
    return v

class Compose:
    def __init__(self, tfms: List[Callable[[np.ndarray], np.ndarray]]):
        self.tfms = tfms
    def __call__(self, x: np.ndarray) -> np.ndarray:
        for t in self.tfms:
            x = t(x)
        return x

def build_transforms(cfg: TransformConfig, seed: int | None = None):
    rng = np.random.default_rng(seed)
    def _t(x: np.ndarray) -> np.ndarray:
        x = _temporal_crop(x, cfg.seq_len, rng, cfg.random_crop)
        x = _temporal_shift(x, rng, cfg.random_shift)
        x = _random_flip(x, rng, cfg.random_flip)
        x = _random_rotation(x, rng, cfg.random_rot, cfg.rot_deg)
        x = _random_scale(x, rng, cfg.random_scale, cfg.scale_range)
        x = _jitter(x, rng, cfg.jitter_std)
        if cfg.normalize:
            x = _normalize(x, cfg.center_joint)
        if cfg.to_bone:
            x = to_bone(x)
        if cfg.to_velocity:
            x = to_velocity(x)
        return x.astype(np.float32)
    return _t
