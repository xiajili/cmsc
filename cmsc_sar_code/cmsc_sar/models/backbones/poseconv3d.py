from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

class HeatmapBuilder(nn.Module):
    """Vectorized gaussian heatmap volume builder.

    Input:
      x: (B,T,V,C) where channels contain at least (x,y) and optionally conf in c2.
    Output:
      hm: (B,V,T,H,W)

    Notes:
      - This is still lighter than full PoseC3D but matches the paper's idea:
        joint coordinates -> gaussian heatmaps -> 3D conv.
    """
    def __init__(self, V: int, H: int = 56, W: int = 56, sigma: float = 2.0):
        super().__init__()
        self.V, self.H, self.W = V, H, W
        self.sigma = float(sigma)

        yy, xx = torch.meshgrid(
            torch.arange(H, dtype=torch.float32),
            torch.arange(W, dtype=torch.float32),
            indexing="ij"
        )
        self.register_buffer("grid_x", xx[None,None,None,:,:])  # (1,1,1,H,W)
        self.register_buffer("grid_y", yy[None,None,None,:,:])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B,T,V,C = x.shape
        assert V == self.V
        xy = x[..., :2]  # (B,T,V,2)

        # Normalize to [0,1] per-sample (robust to pixel or meter coordinates)
        xy_min = xy.amin(dim=(1,2), keepdim=True)
        xy_max = xy.amax(dim=(1,2), keepdim=True)
        xy = (xy - xy_min) / (xy_max - xy_min + 1e-6)

        px = xy[..., 0] * (self.W - 1)  # (B,T,V)
        py = xy[..., 1] * (self.H - 1)

        conf = x[...,2] if C >= 3 else torch.ones((B,T,V), device=x.device, dtype=x.dtype)
        conf = conf.clamp(min=0.0, max=1.0)

        # Build gaussian: exp(-((x-x0)^2+(y-y0)^2)/(2*sigma^2))
        gx = self.grid_x.to(x.device, x.dtype)
        gy = self.grid_y.to(x.device, x.dtype)

        px = px.permute(0,2,1)[:, :, :, None, None]  # (B,V,T,1,1)
        py = py.permute(0,2,1)[:, :, :, None, None]
        conf = conf.permute(0,2,1)[:, :, :, None, None]

        dist2 = (gx - px).pow(2) + (gy - py).pow(2)
        hm = torch.exp(-dist2 / (2.0 * (self.sigma ** 2)))
        hm = hm * conf
        return hm  # (B,V,T,H,W)

class PoseConv3D(nn.Module):
    """PoseConv3D backbone: gaussian heatmap volume -> 3D CNN -> feature vector."""
    def __init__(self, num_joints: int = 25, feat_dim: int = 256, H: int = 56, W: int = 56, sigma: float = 2.0):
        super().__init__()
        self.hm = HeatmapBuilder(num_joints, H=H, W=W, sigma=sigma)
        cin = num_joints
        self.cnn = nn.Sequential(
            nn.Conv3d(cin, 64, kernel_size=3, padding=1),
            nn.BatchNorm3d(64),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool3d((1,2,2)),
            nn.Conv3d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm3d(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool3d((2,2,2)),
            nn.Conv3d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm3d(256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv3d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm3d(256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.AdaptiveAvgPool3d((1,1,1)),
        )
        self.proj = nn.Sequential(
            nn.Linear(256, feat_dim),
            nn.LayerNorm(feat_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hm = self.hm(x)         # (B,V,T,H,W)
        feat = self.cnn(hm).flatten(1)
        return self.proj(feat)
