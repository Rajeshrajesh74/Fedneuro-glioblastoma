"""HMS3-UNet: Hybrid Multi-scale State-Space U-Net (CNN + VSSM, modality-adaptive gating, boundary-aware fusion)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(i, o):
    return nn.Sequential(nn.Conv3d(i, o, 3, padding=1), nn.InstanceNorm3d(o, affine=True), nn.LeakyReLU(0.1, True),
                         nn.Conv3d(o, o, 3, padding=1), nn.InstanceNorm3d(o, affine=True), nn.LeakyReLU(0.1, True))


class SelectiveSSM(nn.Module):
    """Mamba-style selective state-space layer (pure PyTorch, bidirectional scan)."""

    def __init__(self, dim, d_state=8):
        super().__init__()
        self.N = d_state
        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, 2 * dim)
        self.dw = nn.Conv1d(dim, dim, 3, padding=1, groups=dim)
        self.x_proj = nn.Linear(dim, 1 + 2 * d_state)
        self.dt_proj = nn.Linear(1, dim)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1).float()).repeat(dim, 1))
        self.D = nn.Parameter(torch.ones(dim))
        self.out = nn.Linear(dim, dim)

    def scan(self, u):                                   # u [B,L,D]
        B, L, D = u.shape
        dt, Bm, Cm = self.x_proj(u).split([1, self.N, self.N], -1)
        dt = F.softplus(self.dt_proj(dt))                # [B,L,D]
        A = -torch.exp(self.A_log)                       # [D,N]
        dA = torch.exp(dt[..., None] * A)                # [B,L,D,N]
        dBu = dt[..., None] * Bm[:, :, None, :] * u[..., None]
        h, ys = u.new_zeros(B, D, self.N), []
        for i in range(L):
            h = dA[:, i] * h + dBu[:, i]
            ys.append((h * Cm[:, i, None, :]).sum(-1))
        return torch.stack(ys, 1) + u * self.D

    def forward(self, x):                                # x [B,L,D]
        h = self.norm(x)
        a, z = self.in_proj(h).chunk(2, -1)
        a = F.silu(self.dw(a.transpose(1, 2)).transpose(1, 2))
        y = 0.5 * (self.scan(a) + self.scan(a.flip(1)).flip(1))
        return x + self.out(y * F.silu(z))


class VSSM3D(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ssm = SelectiveSSM(c)

    def forward(self, x):
        B, C, D, H, W = x.shape
        t = self.ssm(x.flatten(2).transpose(1, 2))
        return t.transpose(1, 2).reshape(B, C, D, H, W)


class HybridBlock(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.conv, self.vssm = conv_block(i, o), VSSM3D(o)

    def forward(self, x):
        return self.vssm(self.conv(x))


class ModalityAdaptiveFusion(nn.Module):
    """Per-modality stems; channel gates conditioned on features + modality reliability (0 = missing)."""

    def __init__(self, M, c):
        super().__init__()
        self.stems = nn.ModuleList([nn.Sequential(nn.Conv3d(1, c, 3, padding=1), nn.InstanceNorm3d(c, affine=True),
                                                  nn.LeakyReLU(0.1, True)) for _ in range(M)])
        self.gate = nn.Sequential(nn.Linear(c + 1, c), nn.ReLU(), nn.Linear(c, c))

    def forward(self, x, w):                             # x [B,M,S,S,S], w [B,M]
        fs = [s(x[:, m:m + 1]) for m, s in enumerate(self.stems)]
        G = torch.stack([torch.sigmoid(self.gate(torch.cat([f.mean((2, 3, 4)), w[:, m:m + 1]], 1))) * w[:, m:m + 1]
                         for m, f in enumerate(fs)], 1)  # [B,M,c]
        Fm = torch.stack(fs, 1)
        return (Fm * G[..., None, None, None]).sum(1) / (G.sum(1)[..., None, None, None] + 1e-4)


class BoundaryFusion(nn.Module):
    def __init__(self, up_c, skip_c, out_c):
        super().__init__()
        self.att = nn.Conv3d(skip_c, 1, 1)
        self.conv = conv_block(up_c + skip_c, out_c)

    def forward(self, up, skip):
        edge = (skip - F.avg_pool3d(skip, 3, 1, 1)).abs()   # high-frequency / boundary response
        a = torch.sigmoid(self.att(edge))
        return self.conv(torch.cat([up, skip * (1 + a)], 1))


class HMS3UNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        c = cfg.base_ch
        self.fuse = ModalityAdaptiveFusion(cfg.n_mod, c)
        self.e0, self.d1 = conv_block(c, c), nn.Conv3d(c, 2 * c, 2, 2)
        self.e1, self.d2 = conv_block(2 * c, 2 * c), nn.Conv3d(2 * c, 4 * c, 2, 2)
        self.e2, self.d3 = HybridBlock(4 * c, 4 * c), nn.Conv3d(4 * c, 8 * c, 2, 2)
        self.e3 = HybridBlock(8 * c, 8 * c)
        self.u3, self.f2 = nn.ConvTranspose3d(8 * c, 4 * c, 2, 2), BoundaryFusion(4 * c, 4 * c, 4 * c)
        self.u2, self.f1 = nn.ConvTranspose3d(4 * c, 2 * c, 2, 2), BoundaryFusion(2 * c, 2 * c, 2 * c)
        self.u1, self.f0 = nn.ConvTranspose3d(2 * c, c, 2, 2), BoundaryFusion(c, c, c)
        self.head, self.bhead = nn.Conv3d(c, cfg.n_cls, 1), nn.Conv3d(c, 1, 1)

    def forward(self, x, w):
        s0 = self.e0(self.fuse(x, w))
        s1 = self.e1(self.d1(s0))
        s2 = self.e2(self.d2(s1))
        b = self.e3(self.d3(s2))
        y = self.f2(self.u3(b), s2)
        y = self.f1(self.u2(y), s1)
        y = self.f0(self.u1(y), s0)
        return dict(seg=self.head(y), boundary=self.bhead(y), feat=b.mean((2, 3, 4)))


def segmentation_loss(out, seg):
    """CE + soft Dice + boundary BCE. seg == -1 means unlabeled (ignored)."""
    valid = seg >= 0
    if not valid.any():
        return out["seg"].sum() * 0
    logits = out["seg"]
    ce = F.cross_entropy(logits, seg, ignore_index=-1)
    p = F.softmax(logits, 1)
    oh = F.one_hot(seg.clamp(min=0), logits.shape[1]).permute(0, 4, 1, 2, 3).float()
    v = valid[:, None].float()
    inter, den = (p * oh * v).sum((0, 2, 3, 4)), ((p + oh) * v).sum((0, 2, 3, 4))
    dice = 1 - ((2 * inter + 1) / (den + 1))[1:].mean()
    sf = seg.clamp(min=0).float()[:, None]
    gt_b = (F.max_pool3d(sf, 3, 1, 1) != -F.max_pool3d(-sf, 3, 1, 1)).float()
    bce = (F.binary_cross_entropy_with_logits(out["boundary"], gt_b, reduction="none") * v).sum() / (v.sum() + 1e-6)
    return ce + dice + 0.5 * bce
