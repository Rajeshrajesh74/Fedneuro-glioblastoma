"""FedNeuro end-to-end workflow (local script).

  python run_pipeline.py                       # synthetic 3-site demo
  python run_pipeline.py --data real --root /path/to/data --size 96 --rounds 20 --patients 0
"""
import argparse, json, os, random
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from fedneuro.config import Config
from fedneuro.data import SiteDataset, make_synthetic_records, load_real_site
from fedneuro.federated import fedprox
from fedneuro.models.diffusion import LatentDiffusion3D
from fedneuro.models.hms3unet import HMS3UNet, segmentation_loss
from fedneuro.models.mae import CrossModalMAE
from fedneuro.models.dtst import FedNeuroPrognosis, survival_nll, risk_score, c_index
from fedneuro.radiomics import extract_radiomics, radiomic_dim


def flat_visits(b, dev):
    vm = b["vmask"].to(dev).flatten() > 0
    x = b["vol"].to(dev).flatten(0, 1)[vm]
    av = b["avail"].to(dev).flatten(0, 1)[vm]
    seg = b["seg"].to(dev).flatten(0, 1)[vm]
    return x, av, seg


def to_dev(b, dev):
    return {k: v.to(dev) for k, v in b.items()}


def loaders_for(sites, idx, cfg, shuffle=True):
    return {s.name: DataLoader(Subset(s, idx[s.name]), batch_size=cfg.batch_size, shuffle=shuffle)
            for s in sites}


# ------------------------------------------------------------------ stage 5: feature extraction
@torch.no_grad()
def extract_features(cfg, ds, indices, diff, seg_net, mae, dev):
    diff.eval(); seg_net.eval(); mae.eval()
    out, Tm, R = [], cfg.max_visits, cfg.n_regions
    for i in indices:
        it = ds[i]
        T = int(it["vmask"].sum())
        x, av = it["vol"][:T].to(dev), it["avail"][:T].to(dev)
        xf, unc, u = diff.fill(x, av)                              # missing-modality reconstruction
        w = av + (1 - av) * torch.exp(-u)
        o = seg_net(xf, w)
        pred = o["seg"].argmax(1)
        deep = torch.cat([o["feat"], mae.embed_volume(x, av)], 1)  # deep imaging features [T,Dd]
        rad = np.stack([extract_radiomics(xf[t].cpu().numpy(), pred[t].cpu().numpy(), av[t].cpu().numpy())
                        for t in range(T)])                       # [T,R,Fr]
        feats = np.concatenate([rad, np.repeat(deep.cpu().numpy()[:, None], R, 1)], -1)
        pad = np.zeros((Tm, R, feats.shape[-1]), np.float32); pad[:T] = feats
        us = ((u * (1 - av)).sum(1) / ((1 - av).sum(1) + 1e-6)).cpu().numpy()
        up = np.zeros(Tm, np.float32); up[:T] = us
        out.append(dict(feats=torch.from_numpy(pad), unc=torch.from_numpy(up), times=it["times"],
                        vmask=it["vmask"], clin=it["clin"], bin=it["bin"], event=it["event"], os=it["os"]))
    return out


def main(a):
    cfg = Config(rounds=a.rounds, patients_per_site=a.patients, size=a.size, out_dir=a.out, seed=a.seed)
    if a.device:
        cfg.device = a.device
    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    os.makedirs(cfg.out_dir, exist_ok=True)
    dev, rng = cfg.device, np.random.default_rng(cfg.seed)
    print("device:", dev)

    # ---- 1. site data + physics-guided preprocessing
    sites = []
    for k, name in enumerate(cfg.sites):
        recs = (make_synthetic_records(cfg, rng, k, cfg.patients_per_site) if a.data == "synthetic"
                else load_real_site(cfg, name, a.root))
        sites.append(SiteDataset(cfg, name, recs))
        print(f"{name}: {len(sites[-1])} patients, missing-modality rate {sites[-1].missing_rate():.2f}")

    # ---- 2. federated Adaptive Intensity Harmonization (only landmark statistics are shared)
    stats = [s.local_landmarks() for s in sites]
    ref = sum(s[0] for s in stats) / np.maximum(sum(s[1] for s in stats), 1)[:, None]
    for s in sites:
        s.harmonize(ref)

    split = {}
    for s in sites:
        n = len(s); ntr = max(1, int(.75 * n)); split[s.name] = (list(range(ntr)), list(range(ntr, n)))
    tr = {k: v[0] for k, v in split.items()}
    train_loaders = loaders_for(sites, tr, cfg)
    rel_missing = {s.name: 1 - s.missing_rate() for s in sites}

    # ---- 3. federated 3D conditional latent diffusion (missing modality reconstruction)
    diff = LatentDiffusion3D(cfg).to(dev)
    fedprox(diff, train_loaders, lambda m, b: m.loss(*flat_visits(b, dev)[:2]), cfg, rel_missing, "diffusion")
    diff.eval()

    # ---- 4. federated HMS3-UNet segmentation (on reconstructed volumes)
    seg_net = HMS3UNet(cfg).to(dev)

    def seg_loss(m, b):
        x, av, seg = flat_visits(b, dev)
        with torch.no_grad():
            xf, _, u = diff.fill(x, av)
        w = av + (1 - av) * torch.exp(-u)
        return segmentation_loss(m(xf, w), seg)
    fedprox(seg_net, train_loaders, seg_loss, cfg, rel_missing, "segmentation")

    # ---- 5. federated self-supervised cross-modal 3D masked autoencoder
    mae = CrossModalMAE(cfg).to(dev)
    fedprox(mae, train_loaders, lambda m, b: m(*flat_visits(b, dev)[:2])[0], cfg, rel_missing, "mae")

    # ---- 6. radiomics + deep features per visit
    feats = {}
    for s in sites:
        feats[s.name] = (extract_features(cfg, s, split[s.name][0], diff, seg_net, mae, dev),
                         extract_features(cfg, s, split[s.name][1], diff, seg_net, mae, dev))
    allf = [d for tr_, va_ in feats.values() for d in tr_]
    F_all = torch.stack([d["feats"] for d in allf]); V = torch.stack([d["vmask"] for d in allf]) > 0
    flat = F_all[V]                                              # valid visits [n,R,F]
    mu, sd = flat.mean(0), flat.std(0) + 1e-6                    # (in practice: aggregate site statistics)
    for tr_, va_ in feats.values():
        for d in tr_ + va_:
            d["feats"] = ((d["feats"] - mu) / sd) * d["vmask"][:, None, None]
    in_dim = F_all.shape[-1]
    print("feature dim per node:", in_dim, f"(radiomic {radiomic_dim(cfg.n_mod)} + deep {in_dim - radiomic_dim(cfg.n_mod)})")

    # ---- 7. federated UC-GNCDE + DTST prognosis
    prog = FedNeuroPrognosis(in_dim, cfg).to(dev)
    pl = {k: DataLoader(v[0], batch_size=cfg.batch_size, shuffle=True) for k, v in feats.items()}
    unc_rel = {k: float(np.exp(-np.mean([d["unc"].mean().item() for d in v[0]])) * rel_missing[k])
               for k, v in feats.items()}
    fedprox(prog, pl, lambda m, b: survival_nll(m(to_dev(b, dev)), b["bin"].to(dev), b["event"].to(dev)),
            cfg, unc_rel, "prognosis", rounds=cfg.rounds * 2)

    # ---- 8. evaluation
    prog.eval()
    res = {}
    with torch.no_grad():
        allr, allt, alle = [], [], []
        for k, (_, va) in feats.items():
            if len(va) < 2:
                continue
            batch = {key: torch.stack([d[key] for d in va]) for key in va[0]}
            r = risk_score(prog(to_dev(batch, dev))).cpu()
            res[k] = c_index(r, batch["os"], batch["event"])
            allr.append(r); allt.append(batch["os"]); alle.append(batch["event"])
        if allr:
            res["pooled"] = c_index(torch.cat(allr), torch.cat(allt), torch.cat(alle))
    print("validation C-index:", json.dumps({k: round(v, 3) for k, v in res.items()}))
    torch.save(dict(diffusion=diff.state_dict(), seg=seg_net.state_dict(), mae=mae.state_dict(),
                    prognosis=prog.state_dict(), feat_mu=mu, feat_sd=sd, aih_ref=ref),
               os.path.join(cfg.out_dir, "fedneuro.pt"))
    json.dump(res, open(os.path.join(cfg.out_dir, "metrics.json"), "w"), indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", choices=["synthetic", "real"], default="synthetic")
    p.add_argument("--root", default="data")
    p.add_argument("--patients", type=int, default=16)
    p.add_argument("--size", type=int, default=32)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="outputs")
    main(p.parse_args())
