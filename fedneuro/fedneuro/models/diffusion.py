"""3D conditional latent diffusion for missing-modality reconstruction with voxel-level uncertainty."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def cosine_abar(T, s=0.008):
    t = torch.linspace(0, T, T + 1)
    f = torch.cos(((t / T) + s) / (1 + s) * math.pi / 2) ** 2
    return (f / f[0])[1:].clamp(1e-5, 0.9999)


def t_embed(t, dim=64):
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


class ResBlock(nn.Module):
    def __init__(self, ch, tdim):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(4, ch), nn.Conv3d(ch, ch, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(4, ch), nn.Conv3d(ch, ch, 3, padding=1)
        self.t = nn.Linear(tdim, ch)

    def forward(self, x, t):
        h = self.c1(F.silu(self.n1(x))) + self.t(t)[:, :, None, None, None]
        return x + self.c2(F.silu(self.n2(h)))


class Denoiser(nn.Module):
    def __init__(self, L, M, ch=48, tdim=64):
        super().__init__()
        self.tm = nn.Sequential(nn.Linear(64, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.inp = nn.Conv3d(L + M * L + 2 * M, ch, 3, padding=1)
        self.blocks = nn.ModuleList([ResBlock(ch, tdim) for _ in range(3)])
        self.out = nn.Conv3d(ch, L, 3, padding=1)

    def forward(self, zt, cond, t):
        te = self.tm(t_embed(t))
        h = self.inp(torch.cat([zt, cond], 1))
        for b in self.blocks:
            h = b(h, te)
        return self.out(F.silu(h))


class LatentDiffusion3D(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg, self.M, self.L = cfg, cfg.n_mod, cfg.latent_ch
        self.enc = nn.Sequential(nn.Conv3d(1, 16, 3, 2, 1), nn.SiLU(), nn.Conv3d(16, self.L, 3, 2, 1))
        self.dec = nn.Sequential(nn.ConvTranspose3d(self.L, 16, 4, 2, 1), nn.SiLU(),
                                 nn.ConvTranspose3d(16, 1, 4, 2, 1))
        self.den = Denoiser(self.L, self.M)
        self.register_buffer("abar", cosine_abar(cfg.diff_T))

    def encode(self, x):                       # x [B,M,S,S,S] -> [B,M,L,s,s,s]
        B, M = x.shape[:2]
        z = torch.tanh(self.enc(x.flatten(0, 1)[:, None]))
        return z.view(B, M, *z.shape[1:])

    def decode(self, z):
        B, M = z.shape[:2]
        x = self.dec(z.flatten(0, 1))
        return x.view(B, M, *x.shape[2:])

    def cond(self, z, av, tgt):
        B, M, L, d, h, w = z.shape
        keep = av.clone(); keep[torch.arange(B), tgt] = 0      # target modality is hidden
        c = (z * keep[:, :, None, None, None, None]).flatten(1, 2)
        mk = keep[:, :, None, None, None].expand(B, M, d, h, w)
        oh = F.one_hot(tgt, M).float()[:, :, None, None, None].expand(B, M, d, h, w)
        return torch.cat([c, mk, oh], 1)

    def loss(self, x, av):
        B = x.shape[0]
        z = self.encode(x)
        rec = self.decode(z)
        w = av[:, :, None, None, None]
        ae = (((rec - x) ** 2) * w).sum() / (w.sum() * x[0, 0].numel() + 1e-6)
        tgt = torch.multinomial(av + 1e-8, 1).squeeze(1)
        z0 = z[torch.arange(B), tgt].detach()
        t = torch.randint(0, self.cfg.diff_T, (B,), device=x.device)
        eps = torch.randn_like(z0)
        ab = self.abar[t][:, None, None, None, None]
        zt = ab.sqrt() * z0 + (1 - ab).sqrt() * eps
        pred = self.den(zt, self.cond(z.detach(), av, tgt), t)
        return ae + F.mse_loss(pred, eps)

    @torch.no_grad()
    def fill(self, x, av, n_samples=None, steps=None):
        """Returns filled volume, voxel-level uncertainty (std over DDIM samples), per-modality scalar uncertainty."""
        n_samples = n_samples or self.cfg.n_unc_samples
        steps = steps or self.cfg.ddim_steps
        B, M = av.shape
        z = self.encode(x)
        xf, unc = x.clone(), torch.zeros_like(x)
        u = torch.zeros(B, M, device=x.device)
        brain = (x != 0).any(1)
        ts = torch.linspace(self.cfg.diff_T - 1, 0, steps).long().tolist()
        for m in range(M):
            idx = (av[:, m] == 0).nonzero().flatten()
            if len(idx) == 0:
                continue
            tg = torch.full((len(idx),), m, device=x.device, dtype=torch.long)
            c = self.cond(z[idx], av[idx], tg)
            outs = []
            for _ in range(n_samples):
                zt = torch.randn(len(idx), self.L, *z.shape[-3:], device=x.device)
                for i, t in enumerate(ts):
                    eps = self.den(zt, c, torch.full((len(idx),), t, device=x.device))
                    ab = self.abar[t]
                    abp = self.abar[ts[i + 1]] if i + 1 < len(ts) else torch.ones((), device=x.device)
                    z0 = ((zt - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
                    zt = abp.sqrt() * z0 + (1 - abp).sqrt() * eps
                outs.append(self.dec(zt)[:, 0])
            o, br = torch.stack(outs), brain[idx]
            xf[idx, m] = o.mean(0) * br
            unc[idx, m] = o.std(0, unbiased=False) * br
            u[idx, m] = unc[idx, m].sum((1, 2, 3)) / (br.sum((1, 2, 3)) + 1)
        return xf, unc, u
