from __future__ import annotations
from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..backbones.poseconv3d import PoseConv3D
from ..backbones.msg3d import MSG3D
from ..backbones.dstanet import DSTA_Net
from ..layers.graph import build_ntu_adjacency

from .csaf import CSAF
from .csme import CSME
from .scc import SemanticCenterLoss
from .tscf import TSCF

class CMSCSAR(nn.Module):
    """End-to-end CMSC-SAR model (paper Fig.1 pipeline)."""
    def __init__(
        self,
        num_classes: int,
        V: int = 25,
        in_c: int = 3,
        feat_dim: int = 256,
        uni_dim: int = 128,
        csme_layers: int = 2,
        lambda_topo: float = 1e-3,
        lambda_align: float = 1e-3,
        lambda_route: float = 1e-4,
        lambda_scc: float = 1e-3,
        delta_sep: float = 1.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.V = V
        self.A = build_ntu_adjacency(V)

        # base backbones
        self.pc3d = PoseConv3D(num_joints=V, feat_dim=feat_dim)
        self.msg3d = MSG3D(V=V, in_c=in_c, feat_dim=feat_dim)
        self.dsta = DSTA_Net(V=V, in_c=in_c, feat_dim=feat_dim)

        # classifiers (per model)
        self.cls = nn.ModuleDict({
            "pc3d": nn.Linear(feat_dim, num_classes),
            "msg3d": nn.Linear(feat_dim, num_classes),
            "dsta": nn.Linear(feat_dim, num_classes),
        })

        # To run CSAF/CSME we need joint-level mid-features (B,T,V,Dm).
        # For simplicity, we build mid-feature extractors as lightweight linear projections from input joints.
        # If you replace backbones with official implementations, connect their intermediate feature maps here.
        self.mid_dim = 64
        self.mid_proj = nn.ModuleDict({
            "pc3d": nn.Linear(in_c, self.mid_dim),
            "msg3d": nn.Linear(in_c, self.mid_dim),
            "dsta": nn.Linear(in_c, self.mid_dim),
        })
        self.csaf = CSAF({"pc3d": self.mid_dim, "msg3d": self.mid_dim, "dsta": self.mid_dim}, uni_dim=uni_dim)
        self.csme = nn.ModuleList([CSME(names=("pc3d","msg3d","dsta")) for _ in range(csme_layers)])

        self.scc = SemanticCenterLoss(num_classes=num_classes, feat_dim=feat_dim, delta=delta_sep, w_center=1.0, w_sep=1.0)
        self.tscf = TSCF(feat_dim=feat_dim, num_classes=num_classes)

        self.lambda_topo = lambda_topo
        self.lambda_align = lambda_align
        self.lambda_route = lambda_route
        self.lambda_scc = lambda_scc

    def forward(self, x: torch.Tensor, y: torch.Tensor | None = None):
        # x: (B,T,V,C)
        B,T,V,C = x.shape

        # ---- Base model features ----
        f_pc3d = self.pc3d(x)                # (B,feat)
        f_msg3d = self.msg3d(x)
        f_dsta, attn_t = self.dsta(x)        # attn_t: (B,T)

        logits = {
            "pc3d": self.cls["pc3d"](f_pc3d),
            "msg3d": self.cls["msg3d"](f_msg3d),
            "dsta": self.cls["dsta"](f_dsta),
        }
        probs = {k: torch.softmax(v, dim=1) for k,v in logits.items()}

        # ---- CSAF / CSME for collaboration losses (paper stages 1&2) ----
        # mid-level tokens from input (proxy). Shape (B,T,V,mid_dim)
        feats_mid = {k: self.mid_proj[k](x) for k in ["pc3d","msg3d","dsta"]}
        z, l_topo, l_align = self.csaf(feats_mid, self.A)

        # multi-scale adjacency priors from MS-G3D idea: A^1, A^2, A^3
        A = self.A.to(x.device, x.dtype)
        A_multi = []
        for k in [1,2,3]:
            Ak = torch.matrix_power(A + torch.eye(V, device=x.device, dtype=x.dtype), k)
            Ak = (Ak > 0).to(x.dtype)
            A_multi.append(Ak)

        l_route_total = 0.0
        for layer in self.csme:
            z, l_route = layer(z, attn_t, A_multi)
            l_route_total = l_route_total + l_route

        # ---- SCC loss (paper stage 3) on final per-model features ----
        l_scc = torch.tensor(0.0, device=x.device)
        if y is not None:
            l_scc = (self.scc(f_pc3d, y) + self.scc(f_msg3d, y) + self.scc(f_dsta, y)) / 3.0

        # ---- TSCF fusion (paper stage 4) ----
        fused_logits, w = self.tscf(
            feats={"pc3d": f_pc3d, "msg3d": f_msg3d, "dsta": f_dsta},
            probs=probs,
            centers=self.scc.centers.detach(),  # use current centers as semantic reference
        )

        out = {
            "logits": logits,
            "fused_logits": fused_logits,
            "weights": w,
            "losses": {
                "topology": l_topo,
                "align": l_align,
                "route": l_route_total / max(1, len(self.csme)),
                "scc": l_scc,
            }
        }
        return out

    def compute_loss(self, out: dict, y: torch.Tensor) -> torch.Tensor:
        ce = 0.0
        for k, lg in out["logits"].items():
            ce = ce + F.cross_entropy(lg, y)
        ce = ce / len(out["logits"])
        ce_fuse = F.cross_entropy(out["fused_logits"], y)

        l = ce + ce_fuse
        l = l + self.lambda_topo * out["losses"]["topology"]
        l = l + self.lambda_align * out["losses"]["align"]
        l = l + self.lambda_route * out["losses"]["route"]
        l = l + self.lambda_scc * out["losses"]["scc"]
        return l
