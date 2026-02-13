from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

class GraphConv(nn.Module):
    """
    Basic graph convolution:
      X: (B, T, V, Cin)
      A: (V, V) adjacency (with self loops recommended)
    Y = A_norm @ X @ W
    """
    def __init__(self, cin: int, cout: int, bias: bool = True):
        super().__init__()
        self.lin = nn.Linear(cin, cout, bias=bias)

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        # x: (B,T,V,Cin)
        B, T, V, Cin = x.shape
        # Normalize A
        A = A.to(x.device)
        A_hat = A + torch.eye(V, device=x.device, dtype=x.dtype)
        D = A_hat.sum(dim=1).clamp(min=1.0)
        D_inv_sqrt = torch.diag(D.pow(-0.5))
        A_norm = D_inv_sqrt @ A_hat @ D_inv_sqrt  # (V,V)
        x2 = torch.einsum('vw,btwc->btvc', A_norm, x)
        y = self.lin(x2)
        return y

def build_ntu_adjacency(V: int = 25) -> torch.Tensor:
    """A commonly used NTU-like skeleton adjacency (25 joints)."""
    edges = [
        (1,2),(2,21),(3,21),(4,3),(5,21),(6,5),(7,6),(8,7),
        (9,21),(10,9),(11,10),(12,11),(13,1),(14,13),(15,14),
        (16,15),(17,1),(18,17),(19,18),(20,19),(22,23),(23,8),
        (24,25),(25,12)
    ]
    # convert to 0-based
    edges = [(a-1,b-1) for a,b in edges if a<=V and b<=V]
    A = torch.zeros((V,V), dtype=torch.float32)
    for a,b in edges:
        A[a,b] = 1
        A[b,a] = 1
    return A
