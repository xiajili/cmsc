from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..layers.graph import GraphConv, build_ntu_adjacency

class MSG3DBlock(nn.Module):
    """Multi-scale graph conv (k-hop) + temporal conv + residual."""
    def __init__(self, cin: int, cout: int, V: int = 25, ks: tuple[int,...] = (1,2,3)):
        super().__init__()
        self.V = V
        self.ks = ks
        self.gconvs = nn.ModuleList([GraphConv(cin, cout) for _ in ks])

        # temporal modeling: depthwise conv over time + pointwise
        self.temp_dw = nn.Conv2d(cout, cout, kernel_size=(5,1), padding=(2,0), groups=cout)
        self.temp_pw = nn.Conv2d(cout, cout, kernel_size=(1,1))
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.LeakyReLU(0.1, inplace=True)

        self.res = nn.Identity() if cin == cout else nn.Sequential(nn.Conv2d(cin, cout, 1), nn.BatchNorm2d(cout))
        self.A = build_ntu_adjacency(V)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,T,V,C)
        B,T,V,C = x.shape
        A = self.A.to(x.device, x.dtype)
        outs = []
        for i,k in enumerate(self.ks):
            Ak = torch.matrix_power(A + torch.eye(V, device=x.device, dtype=x.dtype), k)
            Ak = (Ak > 0).to(x.dtype)
            outs.append(self.gconvs[i](x, Ak))
        y = torch.stack(outs, dim=0).mean(dim=0)  # (B,T,V,cout)

        # temporal conv: (B,cout,T,V)
        y2 = y.permute(0,3,1,2)
        res = self.res(x.permute(0,3,1,2))
        y2 = self.temp_pw(self.temp_dw(y2))
        y2 = self.bn(y2)
        y2 = self.act(y2 + res)
        return y2.permute(0,2,3,1)

class MSG3D(nn.Module):
    """Stacked MSG3D blocks -> global pooling -> feature vector."""
    def __init__(self, V: int = 25, in_c: int = 3, feat_dim: int = 256, depth: int = 4):
        super().__init__()
        dims = [in_c, 64, 128, 256, 256]
        self.blocks = nn.ModuleList([MSG3DBlock(dims[i], dims[i+1], V=V) for i in range(depth)])
        self.proj = nn.Sequential(nn.Linear(dims[depth], feat_dim), nn.LayerNorm(feat_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for b in self.blocks:
            x = b(x)
        feat = x.mean(dim=(1,2))  # (B,C)
        return self.proj(feat)
