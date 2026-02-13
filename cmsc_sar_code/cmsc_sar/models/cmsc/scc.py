from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

class SemanticCenterLoss(nn.Module):
    """
    Semantic-center constraint (paper Eq.17-20 style).
    Maintain learnable class centers in feature space.
    - center loss pulls features towards their class center
    - separation loss pushes centers apart with margin delta
    """
    def __init__(self, num_classes: int, feat_dim: int, delta: float = 1.0, w_center: float = 1.0, w_sep: float = 1.0):
        super().__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.delta = delta
        self.w_center = w_center
        self.w_sep = w_sep
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim) * 0.02)

    def forward(self, feat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # feat: (B,D)  y: (B,)
        c = self.centers[y]  # (B,D)
        l_center = F.mse_loss(feat, c)

        # separation between centers
        C = F.normalize(self.centers, dim=1)
        sim = C @ C.t()  # cosine
        # want off-diagonal sim <= 1 - delta' -> equivalently distance >= delta
        # use hinge on similarity
        eye = torch.eye(self.num_classes, device=feat.device, dtype=feat.dtype)
        off = sim - eye
        margin = 1.0 - (self.delta / (self.delta + 1.0))  # map delta to a cosine margin
        l_sep = F.relu(off - margin).mean()
        return self.w_center * l_center + self.w_sep * l_sep
