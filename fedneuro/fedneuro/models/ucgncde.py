"""Uncertainty-Conditioned Graph Neural Controlled Differential Equation (UC-GNCDE).
Nodes = tumour regions (WT, NCR, ED, ET). The control path is the piece-wise linear interpolation of per-visit node
features over irregular visit times; reconstruction uncertainty both enters the path and gates the vector field."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphLayer(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.w1, self.w2 = nn.Linear(h, h), nn.Linear(h, h)

    def forward(self, z, A):
        return torch.tanh(self.w1(z) + self.w2(torch.einsum("rs,bsh->brh", A, z)))


class UCGNCDE(nn.Module):
    def __init__(self, in_dim, cfg):
        super().__init__()
        R, H, E = cfg.n_regions, cfg.hidden, cfg.node_emb
        self.R, self.H, self.dx = R, H, E + 2
        self.embed = nn.Sequential(nn.Linear(in_dim, 2 * E), nn.GELU(), nn.Linear(2 * E, E))
        self.node_id = nn.Parameter(torch.randn(R, E) * .1)
        self.adj = nn.Parameter(torch.zeros(R, R))
        self.init = nn.Linear(self.dx, H)
        self.g1, self.g2 = GraphLayer(H), GraphLayer(H)
        self.out = nn.Linear(H, H * self.dx)
        self.unc_rate = nn.Parameter(torch.tensor(1.0))
        self.read = nn.Sequential(nn.Linear(R * H, cfg.model_dim), nn.GELU())

    def field(self, z, A, gate):
        B = z.shape[0]
        f = torch.tanh(self.out(self.g2(self.g1(z, A), A))).view(B, self.R, self.H, self.dx)
        return f * gate[:, None, None, None]

    def forward(self, feats, unc, times, vmask, n_sub=2):
        B, T, R, _ = feats.shape
        x = self.embed(feats) + self.node_id
        tn = (times / 12.)[:, :, None, None].expand(B, T, R, 1)
        u = unc[:, :, None, None].expand(B, T, R, 1)
        X = torch.cat([x, tn, u], -1)                       # control path knots [B,T,R,dx]
        A = F.softmax(self.adj, -1)
        z = self.init(X[:, 0])
        zs = [z]
        for k in range(T - 1):
            dX = (X[:, k + 1] - X[:, k]) * vmask[:, k + 1, None, None]   # padded visits -> no state change
            gate = torch.exp(-F.softplus(self.unc_rate) * 0.5 * (unc[:, k] + unc[:, k + 1]))
            step = dX / n_sub
            mv = lambda f: torch.einsum("brhd,brd->brh", f, step)
            for _ in range(n_sub):                          # RK4 on a linear control path
                k1 = mv(self.field(z, A, gate))
                k2 = mv(self.field(z + k1 / 2, A, gate))
                k3 = mv(self.field(z + k2 / 2, A, gate))
                k4 = mv(self.field(z + k3, A, gate))
                z = z + (k1 + 2 * k2 + 2 * k3 + k4) / 6
            zs.append(z)
        return self.read(torch.stack(zs, 1).flatten(2))     # [B,T,model_dim]
