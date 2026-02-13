from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..layers.attention import TransformerBlock

def sinusoidal_positional_encoding(L: int, dim: int, device: torch.device):
    pe = torch.zeros(L, dim, device=device)
    position = torch.arange(0, L, device=device).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2, device=device) * (-math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe

class DSTA_Net(nn.Module):
    """Decoupled Spatial-Temporal Attention Net.

    - Spatial: per-frame joint tokens (V) -> Transformer
    - Temporal: frame tokens (T) -> Transformer
    - Keyframe weights: derived from temporal tokens
    """
    def __init__(self, V: int = 25, in_c: int = 3, dim: int = 192, depth_s: int = 2, depth_t: int = 2, heads: int = 8, feat_dim: int = 256):
        super().__init__()
        self.V = V
        self.embed = nn.Sequential(nn.Linear(in_c, dim), nn.LayerNorm(dim))
        self.spatial_blocks = nn.ModuleList([TransformerBlock(dim, heads=heads) for _ in range(depth_s)])
        self.temporal_blocks = nn.ModuleList([TransformerBlock(dim, heads=heads) for _ in range(depth_t)])
        self.key_score = nn.Linear(dim, 1)
        self.out = nn.Sequential(nn.Linear(dim, feat_dim), nn.LayerNorm(feat_dim))

    def forward(self, x: torch.Tensor):
        # x: (B,T,V,C)
        B,T,V,C = x.shape
        xt = self.embed(x)  # (B,T,V,dim)

        # spatial transformer per frame
        xs = xt.reshape(B*T, V, -1)
        xs = xs + sinusoidal_positional_encoding(V, xs.shape[-1], xs.device)[None,:,:]
        for blk in self.spatial_blocks:
            xs = blk(xs)
        xs = xs.reshape(B, T, V, -1)

        # temporal transformer on per-frame pooled token
        tkn = xs.mean(dim=2)  # (B,T,dim)
        tkn = tkn + sinusoidal_positional_encoding(T, tkn.shape[-1], tkn.device)[None,:,:]
        for blk in self.temporal_blocks:
            tkn = blk(tkn)

        score = self.key_score(tkn).squeeze(-1)  # (B,T)
        w = torch.softmax(score, dim=1)

        feat = (tkn * w.unsqueeze(-1)).sum(dim=1)  # (B,dim)
        feat = self.out(feat)
        return feat, w
