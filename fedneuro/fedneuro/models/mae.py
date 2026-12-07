"""Self-supervised 3D masked autoencoder with cross-modal attention."""
import torch
import torch.nn as nn


class XBlock(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.n1, self.sa = nn.LayerNorm(d), nn.MultiheadAttention(d, heads, batch_first=True)
        self.n2, self.ca = nn.LayerNorm(d), nn.MultiheadAttention(d, heads, batch_first=True)
        self.n3, self.mlp = nn.LayerNorm(d), nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x, av):                              # x [B,M,N,d], av [B,M]
        B, M, N, d = x.shape
        h = self.n1(x).reshape(B * M, N, d)                # intra-modality attention
        x = x + self.sa(h, h, h, need_weights=False)[0].view(B, M, N, d)
        h = self.n2(x).permute(0, 2, 1, 3).reshape(B * N, M, d)   # cross-modal attention per spatial patch
        kpm = (av < 0.5)[:, None, :].expand(B, N, M).reshape(B * N, M)
        x = x + self.ca(h, h, h, key_padding_mask=kpm, need_weights=False)[0].view(B, N, M, d).permute(0, 2, 1, 3)
        return x + self.mlp(self.n3(x))


class CrossModalMAE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg, P, d, M = cfg, cfg.patch, cfg.mae_dim, cfg.n_mod
        self.g, self.P = cfg.size // P, P
        self.n = self.g ** 3
        self.embed = nn.Conv3d(1, d, P, P)
        self.mod = nn.Parameter(torch.randn(1, M, 1, d) * .02)
        self.pos = nn.Parameter(torch.randn(1, 1, self.n, d) * .02)
        self.mask_tok = nn.Parameter(torch.randn(d) * .02)
        self.blocks = nn.ModuleList([XBlock(d) for _ in range(cfg.mae_depth)])
        self.norm, self.dec = nn.LayerNorm(d), nn.Linear(d, P ** 3)

    def patchify(self, x):
        B, M, S = x.shape[:3]
        g, P = self.g, self.P
        x = x.reshape(B, M, g, P, g, P, g, P).permute(0, 1, 2, 4, 6, 3, 5, 7)
        return x.reshape(B, M, self.n, P ** 3)

    def forward(self, x, av, mask_ratio=None):
        mr = self.cfg.mask_ratio if mask_ratio is None else mask_ratio
        B, M = x.shape[:2]
        t = self.embed(x.flatten(0, 1)[:, None]).flatten(2).transpose(1, 2).reshape(B, M, self.n, -1)
        t = t + self.mod + self.pos
        mask = torch.rand(B, M, self.n, device=x.device) < mr
        t = torch.where(mask[..., None], self.mask_tok, t)
        for b in self.blocks:
            t = b(t, av)
        t = self.norm(t)
        w = mask.float() * av[:, :, None]
        loss = (((self.dec(t) - self.patchify(x)) ** 2).mean(-1) * w).sum() / (w.sum() + 1e-6)
        emb = (t * av[:, :, None, None]).sum((1, 2)) / (av.sum(1)[:, None] * self.n + 1e-6)
        return loss, emb

    @torch.no_grad()
    def embed_volume(self, x, av):
        return self(x, av, mask_ratio=0.0)[1]
