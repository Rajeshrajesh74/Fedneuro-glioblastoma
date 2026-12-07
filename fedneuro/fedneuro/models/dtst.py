"""Discrete-Time Survival Transformer + full prognosis model."""
import math
import torch
import torch.nn as nn
from .ucgncde import UCGNCDE


class DTST(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.model_dim
        self.clin = nn.Linear(cfg.clin_dim, d)
        self.time = nn.Linear(1, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, 0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Linear(d, cfg.n_bins)

    def forward(self, vis, times, vmask, clin):
        B = vis.shape[0]
        tok = vis + self.time(times[..., None] / 12.)
        seq = torch.cat([self.cls.expand(B, -1, -1) + self.clin(clin)[:, None], tok], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=vis.device), vmask < 0.5], 1)
        return self.head(self.enc(seq, src_key_padding_mask=pad)[:, 0])    # hazard logits [B,K]


class FedNeuroPrognosis(nn.Module):
    def __init__(self, in_dim, cfg):
        super().__init__()
        self.cde, self.dtst = UCGNCDE(in_dim, cfg), DTST(cfg)

    def forward(self, b):
        vis = self.cde(b["feats"], b["unc"], b["times"], b["vmask"])
        return self.dtst(vis, b["times"], b["vmask"], b["clin"])


def survival_nll(logits, bin_, event, eps=1e-7):
    h = torch.sigmoid(logits)
    idx = torch.arange(h.shape[1], device=h.device)[None]
    before = (idx < bin_[:, None]).float()
    ll_before = (torch.log(1 - h + eps) * before).sum(1)
    hb = h.gather(1, bin_[:, None]).squeeze(1)
    return -(ll_before + event * torch.log(hb + eps) + (1 - event) * torch.log(1 - hb + eps)).mean()


def risk_score(logits):
    S = torch.cumprod(1 - torch.sigmoid(logits), 1)
    return -S.sum(1)                                        # higher = worse prognosis


def c_index(risk, time, event):
    risk, time, event = [torch.as_tensor(a).cpu().numpy() for a in (risk, time, event)]
    num = den = 0.0
    for i in range(len(risk)):
        for j in range(len(risk)):
            if event[i] == 1 and time[i] < time[j]:
                den += 1
                num += 1.0 if risk[i] > risk[j] else 0.5 if risk[i] == risk[j] else 0.0
    return num / den if den else float("nan")
