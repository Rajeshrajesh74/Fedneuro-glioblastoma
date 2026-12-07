"""Morphological, intensity and textural (GLCM) radiomic features per tumour sub-region (pure NumPy)."""
import numpy as np
from scipy import ndimage as ndi

PER_MOD = 13


def radiomic_dim(n_mod):
    return 3 + n_mod * PER_MOD


def _first_order(v):
    mu, sd = v.mean(), v.std() + 1e-8
    z = (v - mu) / sd
    hist, _ = np.histogram(v, bins=32)
    p = hist[hist > 0] / hist.sum()
    return [mu, sd, (z ** 3).mean(), (z ** 4).mean(), -(p * np.log2(p)).sum(),
            *np.percentile(v, [10, 50, 90]), v.min(), v.max()]


def _glcm(vol, mask, L=16):
    vals = vol[mask]
    lo, hi = vals.min(), vals.max()
    if hi - lo < 1e-6:
        return [0., 0., 0.]
    q = np.clip(((vol - lo) / (hi - lo) * (L - 1)).round().astype(int), 0, L - 1)
    tot = np.zeros((L, L))
    for ax in range(3):
        a, b = [slice(None)] * 3, [slice(None)] * 3
        a[ax], b[ax] = slice(0, -1), slice(1, None)
        ok = mask[tuple(a)] & mask[tuple(b)]
        if ok.sum() == 0:
            continue
        h = np.bincount(q[tuple(a)][ok] * L + q[tuple(b)][ok], minlength=L * L).reshape(L, L).astype(float)
        tot += h + h.T
    if tot.sum() == 0:
        return [0., 0., 0.]
    p = tot / tot.sum()
    i, j = np.indices((L, L))
    return [(p * (i - j) ** 2).sum(), (p / (1 + abs(i - j))).sum(), (p ** 2).sum()]


def region_features(vol, mask, avail):
    n_mod = vol.shape[0]
    out = np.zeros(radiomic_dim(n_mod), np.float32)
    V = int(mask.sum())
    if V < 8:
        return out
    A = int((mask & ~ndi.binary_erosion(mask)).sum())
    sph = (np.pi ** (1 / 3) * (6 * V) ** (2 / 3)) / max(A, 1)
    out[:3] = [np.log1p(V), np.log1p(A), sph]
    for m in range(n_mod):
        if avail[m] > 0:
            out[3 + m * PER_MOD: 3 + (m + 1) * PER_MOD] = _first_order(vol[m][mask]) + _glcm(vol[m], mask)
    return out


def extract_radiomics(vol, seg, avail):
    """vol [M,S,S,S], seg [S,S,S] (0..3), avail [M] -> [4 regions (WT,NCR,ED,ET), F]"""
    masks = [seg > 0, seg == 1, seg == 2, seg == 3]
    return np.stack([region_features(vol, m, avail) for m in masks])
