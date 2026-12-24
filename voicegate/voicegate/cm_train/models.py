"""AASIST (official code) and XLS-R 300M + AASIST back end. All return logits [spoof, bona fide].

The back end for XLS-R features is a plain PyTorch port of the AASIST variant used by Tak et al. (2022): it reuses
the graph layers and residual block of github.com/clovaai/aasist (MIT, pinned in third_party/aasist).
"""

import json
import sys

import torch
import torch.nn.functional as F
from torch import nn

from voicegate.config import REPO, project_root

sys.path.insert(0, str(REPO / "third_party/aasist"))
from models.AASIST import GraphAttentionLayer, GraphPool, HtrgGraphAttentionLayer, Residual_block
from models.AASIST import Model as AASISTModel


class AASIST(nn.Module):
    def __init__(self, weights: "str | None" = None):
        super().__init__()
        conf = json.loads((project_root() / "models/cm/aasist/AASIST.conf").read_text())
        self.net = AASISTModel(conf["model_config"])
        if weights:
            self.net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)[1]


class GraphBackend(nn.Module):
    """AASIST graph attention back end on a (batch, frames, 1024) feature sequence."""

    def __init__(
        self,
        in_dim: int = 1024,
        gat_dims=(64, 32),
        pool_ratios=(0.5, 0.5, 0.5, 0.5),
        temperatures=(2.0, 2.0, 100.0, 100.0),
    ):
        super().__init__()
        filts = [[1, 32], [32, 32], [32, 64], [64, 64]]
        self.proj = nn.Linear(in_dim, 128)
        self.first_bn = nn.BatchNorm2d(1)
        self.first_bn1 = nn.BatchNorm2d(64)
        blocks = [
            Residual_block(nb_filts=filts[0], first=True),
            *(Residual_block(nb_filts=f) for f in (filts[1], filts[2], filts[3], filts[3], filts[3])),
        ]
        for block in blocks:
            block.mp = nn.Identity()  # no temporal pooling: the SSL features are already downsampled
        self.encoder = nn.Sequential(*blocks)
        self.attention = nn.Sequential(nn.Conv2d(64, 128, 1), nn.SELU(), nn.BatchNorm2d(128), nn.Conv2d(128, 64, 1))
        self.pos_S = nn.Parameter(torch.randn(1, 128 // 3, filts[-1][-1]))
        self.master1 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))
        self.master2 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))
        d0, d1 = gat_dims
        self.gat_S = GraphAttentionLayer(filts[-1][-1], d0, temperature=temperatures[0])
        self.gat_T = GraphAttentionLayer(filts[-1][-1], d0, temperature=temperatures[1])
        self.pool_S = GraphPool(pool_ratios[0], d0, 0.3)
        self.pool_T = GraphPool(pool_ratios[1], d0, 0.3)
        self.het11 = HtrgGraphAttentionLayer(d0, d1, temperature=temperatures[2])
        self.het12 = HtrgGraphAttentionLayer(d1, d1, temperature=temperatures[2])
        self.het21 = HtrgGraphAttentionLayer(d0, d1, temperature=temperatures[2])
        self.het22 = HtrgGraphAttentionLayer(d1, d1, temperature=temperatures[2])
        self.pools = nn.ModuleList([GraphPool(pool_ratios[2], d1, 0.3) for _ in range(4)])
        self.drop = nn.Dropout(0.5)
        self.drop_way = nn.Dropout(0.2)
        self.out = nn.Linear(5 * d1, 2)

    def _branch(self, t, s, master, first, second, pool_s, pool_t):
        t1, s1, m = first(t, s, master=master)
        s1, t1 = pool_s(s1), pool_t(t1)
        t_aug, s_aug, m_aug = second(t1, s1, master=m)
        return t1 + t_aug, s1 + s_aug, m + m_aug

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.proj(features).transpose(1, 2).unsqueeze(1)  # (B, 1, 128, T)
        x = F.selu(self.first_bn(F.max_pool2d(x, (3, 3))))
        x = F.selu(self.first_bn1(self.encoder(x)))  # (B, 64, F, T)
        w = self.attention(x)
        e_S = torch.sum(x * F.softmax(w, dim=-1), dim=-1).transpose(1, 2) + self.pos_S
        e_T = torch.sum(x * F.softmax(w, dim=-2), dim=-2).transpose(1, 2)
        out_S, out_T = self.pool_S(self.gat_S(e_S)), self.pool_T(self.gat_T(e_T))
        batch = len(x)
        t1, s1, m1 = self._branch(
            out_T, out_S, self.master1.expand(batch, -1, -1), self.het11, self.het12, self.pools[0], self.pools[1]
        )
        t2, s2, m2 = self._branch(
            out_T, out_S, self.master2.expand(batch, -1, -1), self.het21, self.het22, self.pools[2], self.pools[3]
        )
        t = torch.max(self.drop_way(t1), self.drop_way(t2))
        s = torch.max(self.drop_way(s1), self.drop_way(s2))
        m = torch.max(self.drop_way(m1), self.drop_way(m2))
        hidden = torch.cat([t.abs().amax(1), t.mean(1), s.abs().amax(1), s.mean(1), m.squeeze(1)], dim=1)
        return self.out(self.drop(hidden))


class XLSRAASIST(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        from transformers import Wav2Vec2Config, Wav2Vec2Model

        path = str(project_root() / "models/cm/xlsr-300m")
        overrides = {"apply_spec_augment": False, "layerdrop": 0.0}
        self.ssl = (
            Wav2Vec2Model.from_pretrained(path, **overrides)
            if pretrained
            else Wav2Vec2Model(Wav2Vec2Config.from_pretrained(path, **overrides))
        )
        self.backend = GraphBackend(self.ssl.config.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - x.mean(1, keepdim=True)) / torch.sqrt(x.var(1, keepdim=True) + 1e-7)  # XLS-R input normalisation
        h = self.ssl(x).last_hidden_state
        with torch.autocast("cuda", enabled=False):  # fp32 back end: bf16 logits tie heavily and bias the EER
            return self.backend(h.float())


def build(name: str, weights: "str | None" = None, pretrained: bool = True) -> nn.Module:
    """name: aasist | xlsr_aasist. `weights`: released AASIST weights or one of our checkpoints."""
    if weights and weights.endswith(".pt"):
        model = build(name, pretrained=False)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["model"])
        return model
    if name == "aasist":
        return AASIST(weights)
    if name == "xlsr_aasist":
        return XLSRAASIST(pretrained)
    raise ValueError(f"unknown CM model {name}")
