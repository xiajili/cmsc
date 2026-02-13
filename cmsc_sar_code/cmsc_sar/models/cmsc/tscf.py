from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

class SemanticGate(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.wg = nn.Linear(dim, dim)
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.wg(z))
        return z * g

def temporal_consistency_score(r1: torch.Tensor, r2: torch.Tensor, r3: torch.Tensor) -> torch.Tensor:
    """Eq.22-like rhythm consistency: cosine similarity between rhythm vectors."""
    def cos(a,b): return F.cosine_similarity(a, b, dim=-1)  # (B,)
    return (cos(r1,r2) + cos(r1,r3) + cos(r2,r3)) / 3.0

class TSCF(nn.Module):
    """
    Temporal-Semantic Collaborative Fusion.
    Inputs:
      feats: dict name->(B,D)
      probs: dict name->(B,C) per-model probs
      centers: (C,D) semantic centers from SCC (optional)
    Output:
      fused_logits: (B,C)
      weights: (B,3)
    """
    def __init__(self, feat_dim: int, num_classes: int, tau_s: float = 0.2):
        super().__init__()
        self.num_classes = num_classes
        self.gate = SemanticGate(feat_dim)
        self.tau_s = tau_s

    def forward(self, feats: dict[str, torch.Tensor], probs: dict[str, torch.Tensor], centers: torch.Tensor | None = None):
        names = list(feats.keys())
        z = [self.gate(feats[n]) for n in names]   # gated
        p = [probs[n] for n in names]

        # semantic affinity d(k): if centers provided, compare to predicted class center
        if centers is not None:
            pred = [pi.argmax(dim=1) for pi in p]
            ck = [centers[pr] for pr in pred]  # (B,D)
            d = [F.cosine_similarity(zi, cki, dim=-1) for zi,cki in zip(z,ck)]  # (B,)
        else:
            d = [torch.ones((z[0].shape[0],), device=z[0].device, dtype=z[0].dtype) for _ in z]

        # confidence q(k): max prob
        q = [pi.max(dim=1).values for pi in p]

        # complementarity r(k): encourage diversity (1 - average cosine to others)
        Z = [F.normalize(zi, dim=1) for zi in z]
        r = []
        for i in range(len(Z)):
            others = [Z[j] for j in range(len(Z)) if j != i]
            sim = sum((Z[i] * o).sum(dim=1) for o in others) / max(1, len(others))
            r.append(1.0 - sim)

        score = [d[i] * q[i] * r[i] for i in range(len(z))]  # (B,)
        S = torch.stack(score, dim=1)  # (B,3)
        w = torch.softmax(S, dim=1)

        # semantic reliability check (Eq.25-like)
        if centers is not None:
            # if semantic affinity too low, downweight
            mask = torch.stack([d[i] >= self.tau_s for i in range(len(z))], dim=1).to(w.dtype)
            w = w * mask
            w = w / (w.sum(dim=1, keepdim=True) + 1e-8)

        # fuse probabilities then return logits
        P = sum(w[:,i:i+1] * p[i] for i in range(len(p)))
        fused_logits = torch.log(P + 1e-8)
        return fused_logits, w
