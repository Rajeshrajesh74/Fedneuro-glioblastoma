import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from .preprocessing import brain_mask, bias_correct, zscore, landmarks, harmonize, PCTS

MODS = ("t1", "t1ce", "t2", "flair")


# ----------------------------------------------------------------------------- synthetic
def make_synthetic_records(cfg, rng, site_idx, n):
    S, M = cfg.size, cfg.n_mod
    g = np.indices((S, S, S)).astype(np.float32)
    brain = ((g - (S - 1) / 2) ** 2).sum(0) < (0.45 * S) ** 2
    table = np.array([[.6, .4, .5, .55], [.6, .4, .55, 1.2], [.5, 1.0, 1.3, .9], [.5, .8, 1.4, .8]], np.float32)
    gain = [1.0, 1.4, 0.8][site_idx % 3]
    recs = []
    for _ in range(n):
        growth = rng.uniform(0.02, 0.3)
        r0 = rng.uniform(3, 5)
        centre = (S - 1) / 2 + rng.uniform(-3, 3, 3)
        T = int(rng.integers(2, cfg.max_visits + 1))
        times = np.sort(rng.uniform(0, 12, T)); times[0] = 0
        bias = np.exp(0.3 * (rng.normal(size=3)[:, None, None, None] * (g / S - 0.5)).sum(0))
        d = np.sqrt(((g - centre[:, None, None, None]) ** 2).sum(0))
        vols, segs = [], []
        for k in range(T):
            r = r0 * (1 + 2 * growth * times[k])
            seg = np.zeros((S, S, S), np.int64)
            seg[(d < r) & brain] = 2
            seg[(d < .65 * r) & brain] = 3
            seg[(d < .35 * r) & brain] = 1
            img = table[:, seg] * gain * bias[None] + rng.normal(0, .03, (M, S, S, S))
            vols.append((img * brain[None]).astype(np.float32)); segs.append(seg)
        avail = (rng.random((T, M)) > 0.25).astype(np.float32)
        for k in range(T):
            if avail[k].sum() == 0:
                avail[k, rng.integers(M)] = 1
        vol = np.stack(vols); vol[avail == 0] = 0
        os_m = float(np.clip(36 * np.exp(-growth * 6) * rng.lognormal(0, .2), 2, 60))
        recs.append(dict(vol=vol, seg=np.stack(segs), avail=avail, times=times.astype(np.float32),
                         clin=np.array([rng.normal(), rng.integers(0, 2), rng.normal(), rng.integers(0, 2)], np.float32),
                         os=os_m, event=int(rng.random() < .75)))
    return recs


# ----------------------------------------------------------------------------- real data
def _load(path, S, order):
    import nibabel as nib
    a = torch.tensor(nib.load(path).get_fdata(), dtype=torch.float32)[None, None]
    mode = "trilinear" if order else "nearest"
    kw = {"align_corners": False} if order else {}
    return F.interpolate(a, size=(S, S, S), mode=mode, **kw)[0, 0].numpy()


def load_real_site(cfg, name, root):
    """root/<name>/manifest.csv : patient_id,time_months,t1,t1ce,t2,flair,seg  (empty/missing path = absent)
       root/<name>/clinical.csv : patient_id,age,sex,kps,mgmt,os_months,event"""
    import pandas as pd
    man = pd.read_csv(os.path.join(root, name, "manifest.csv"))
    clin = pd.read_csv(os.path.join(root, name, "clinical.csv")).set_index("patient_id")
    S, M = cfg.size, cfg.n_mod
    recs = []
    for pid, g in man.groupby("patient_id"):
        if pid not in clin.index:
            continue
        g = g.sort_values("time_months").head(cfg.max_visits)
        vols, segs, avs, tms = [], [], [], []
        for _, r in g.iterrows():
            v = np.zeros((M, S, S, S), np.float32); a = np.zeros(M, np.float32)
            for m, key in enumerate(MODS):
                p = r.get(key)
                if isinstance(p, str) and os.path.exists(p):
                    v[m] = _load(p, S, 1); a[m] = 1
            if a.sum() == 0:
                continue
            seg = -np.ones((S, S, S), np.int64)
            p = r.get("seg")
            if isinstance(p, str) and os.path.exists(p):
                s = _load(p, S, 0).astype(np.int64); s[s == 4] = 3; seg = s
            vols.append(v); segs.append(seg); avs.append(a); tms.append(float(r["time_months"]))
        if not vols:
            continue
        c = clin.loc[pid]
        recs.append(dict(vol=np.stack(vols), seg=np.stack(segs), avail=np.stack(avs),
                         times=np.array(tms, np.float32) - min(tms),
                         clin=np.array([c.get(k, 0) for k in ("age", "sex", "kps", "mgmt")], np.float32),
                         os=float(c["os_months"]), event=int(c["event"])))
    return recs


# ----------------------------------------------------------------------------- dataset
class SiteDataset(Dataset):
    """One federated client (hospital / dataset)."""

    def __init__(self, cfg, name, records):
        self.cfg, self.name = cfg, name
        self.recs = []
        for r in records:
            if self._prep(r):
                self.recs.append(r)

    def _prep(self, r):
        keep = r["avail"].sum(1) > 0
        T, M = r["avail"].shape
        r["bm"] = np.zeros(r["vol"].shape, bool)
        for t in range(T):
            for m in range(M):
                if r["avail"][t, m] > 0:
                    mk = brain_mask(r["vol"][t, m])
                    if mk.sum() < 10:
                        r["avail"][t, m] = 0; r["vol"][t, m] = 0; continue
                    v = bias_correct(r["vol"][t, m], mk)            # physics-guided bias correction
                    r["vol"][t, m] = zscore(v, mk); r["bm"][t, m] = mk
        keep = r["avail"].sum(1) > 0
        if keep.sum() == 0:
            return False
        for k in ("vol", "seg", "avail", "times", "bm"):
            r[k] = r[k][keep]
        r["times"] = r["times"] - r["times"][0]
        return True

    def local_landmarks(self):
        """Only summary statistics leave the site (federated AIH)."""
        M = self.cfg.n_mod
        acc, cnt = np.zeros((M, len(PCTS))), np.zeros(M)
        for r in self.recs:
            for t in range(r["vol"].shape[0]):
                for m in range(M):
                    if r["avail"][t, m] > 0:
                        acc[m] += landmarks(r["vol"][t, m], r["bm"][t, m]); cnt[m] += 1
        return acc, cnt

    def harmonize(self, ref):
        for r in self.recs:
            for t in range(r["vol"].shape[0]):
                for m in range(self.cfg.n_mod):
                    if r["avail"][t, m] > 0:
                        r["vol"][t, m] = harmonize(r["vol"][t, m], r["bm"][t, m], ref[m])

    def missing_rate(self):
        return float(np.mean([1 - r["avail"].mean() for r in self.recs]))

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        c, r = self.cfg, self.recs[i]
        T, Tm, S, M = r["vol"].shape[0], self.cfg.max_visits, c.size, c.n_mod
        vol = np.zeros((Tm, M, S, S, S), np.float32); vol[:T] = r["vol"]
        seg = -np.ones((Tm, S, S, S), np.int64); seg[:T] = r["seg"]
        av = np.zeros((Tm, M), np.float32); av[:T] = r["avail"]
        vm = np.zeros(Tm, np.float32); vm[:T] = 1
        tm = np.zeros(Tm, np.float32); tm[:T] = r["times"]
        b = min(c.n_bins - 1, int(r["os"] / (c.max_os / c.n_bins)))
        return dict(vol=torch.from_numpy(vol), seg=torch.from_numpy(seg), avail=torch.from_numpy(av),
                    vmask=torch.from_numpy(vm), times=torch.from_numpy(tm), clin=torch.from_numpy(r["clin"]),
                    bin=torch.tensor(b), event=torch.tensor(float(r["event"])), os=torch.tensor(r["os"]))
