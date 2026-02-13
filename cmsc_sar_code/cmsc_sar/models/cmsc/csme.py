from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

class CSME(nn.Module):
    """
    Cross-model Spatiotemporal Mutual-Enhancement (paper Section 3.3):
      1) key-frame attention sharing (from DSTA to others)
      2) multi-scale topology prior sharing (from MS-G3D)
      3) cross-model routing (learnable feature mixing)
    Inputs:
      z: dict name -> (B,T,V,D) unified structural space
      attn_t: (B,T) temporal weights from DSTA
      A_multi: list[Tensor] of (V,V) multi-scale adjacency priors
    Output:
      z_out: dict name -> (B,T,V,D)
      l_route: regularization term to avoid degenerate routing
    """
    def __init__(self, names=("pc3d","msg3d","dsta"), temperature: float = 1.0):
        super().__init__()
        self.names = list(names)
        self.temperature = temperature
        n = len(self.names)
        self.route_logits = nn.Parameter(torch.zeros(n, n))  # n->m

    def _apply_keyframe(self, z: torch.Tensor, attn_t: torch.Tensor) -> torch.Tensor:
        return z * attn_t[:, :, None, None]

    def _apply_topology_priors(self, z: torch.Tensor, A_multi: list[torch.Tensor]) -> torch.Tensor:
        # simple multi-scale propagation: average of A_k normalized
        B,T,V,D = z.shape
        outs = []
        for A in A_multi:
            A = A.to(z.device, z.dtype)
            A_hat = (A + torch.eye(V, device=z.device, dtype=z.dtype)).clamp(max=1.0)
            deg = A_hat.sum(dim=1).clamp(min=1.0)
            A_norm = A_hat / deg[:,None]
            outs.append(torch.einsum('vw,btwd->btvd', A_norm, z))
        return torch.stack(outs, dim=0).mean(dim=0)

    def forward(self, z: dict[str, torch.Tensor], attn_t: torch.Tensor, A_multi: list[torch.Tensor]):
        # 1) share key-frame attention (from DSTA) to all
        z1 = {k: self._apply_keyframe(v, attn_t) for k,v in z.items()}
        # 2) share multi-scale topology priors (from MS-G3D) to all
        z2 = {k: self._apply_topology_priors(v, A_multi) for k,v in z1.items()}

        # 3) routing: learn how much to mix features from others
        logits = self.route_logits / self.temperature
        W = torch.softmax(logits, dim=0)  # contributions from source n to target m (over sources)
        # W[n,m], sum_n W[n,m]=1
        zs = torch.stack([z2[name] for name in self.names], dim=0)  # (N,B,T,V,D)
        out = {}
        for m, name_m in enumerate(self.names):
            mix = sum(W[n,m] * zs[n] for n in range(len(self.names)))
            out[name_m] = mix

        # regularize routing to encourage complementarity (avoid all equal)
        l_route = (W * torch.log(W + 1e-8)).sum() * (-1.0)  # entropy (maximize) -> minimize negative entropy
        return out, l_route
