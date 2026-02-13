from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(out_dim, out_dim),
        )
    def forward(self, x): return self.net(x)

def topology_smoothing_loss(z: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    """
    Topological consistency term (paper Eq.10 style):
      z: (B, T, V, D) in joint-level space
      A: (V,V) adjacency
    We penalize feature differences across connected joints.
    """
    B,T,V,D = z.shape
    A = A.to(z.device, z.dtype)
    A_hat = (A + torch.eye(V, device=z.device, dtype=z.dtype)).clamp(max=1.0)
    deg = A_hat.sum(dim=1).clamp(min=1.0)
    A_norm = A_hat / deg[:,None]
    z_sm = torch.einsum('vw,btwd->btvd', A_norm, z)
    return F.mse_loss(z_sm, z)

def cross_model_alignment_loss(z1: torch.Tensor, z2: torch.Tensor, z3: torch.Tensor) -> torch.Tensor:
    """Encourage style-aligned structural features (paper Eq.11)."""
    return (F.mse_loss(z1, z2) + F.mse_loss(z1, z3) + F.mse_loss(z2, z3)) / 3.0

class CSAF(nn.Module):
    """
    Cross-model Structural Alignment Framework:
      - projects each model's mid-level joint token into unified space
      - adds topology smoothing loss
      - adds cross-model alignment loss
    """
    def __init__(self, in_dims: dict[str,int], uni_dim: int):
        super().__init__()
        self.proj = nn.ModuleDict({k: ProjectionHead(v, uni_dim) for k,v in in_dims.items()})

    def forward(self, feats: dict[str, torch.Tensor], A: torch.Tensor):
        # feats: name -> (B,T,V,Dm)
        z = {k: self.proj[k](v) for k,v in feats.items()}  # (B,T,V,Du)
        l_topo = sum(topology_smoothing_loss(zk, A) for zk in z.values()) / max(1, len(z))
        keys = list(z.keys())
        l_align = cross_model_alignment_loss(z[keys[0]], z[keys[1]], z[keys[2]])
        return z, l_topo, l_align
