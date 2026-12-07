"""Physics-guided preprocessing + Adaptive Intensity Harmonization (AIH)."""
import numpy as np
from scipy import ndimage as ndi

PCTS = np.array([1, 25, 50, 75, 99], dtype=float)


def brain_mask(vol):
    thr = 0.15 * np.percentile(vol, 99)
    return ndi.binary_fill_holes(vol > thr)


def bias_correct(vol, mask, sigma=8.0, use_sitk=False):
    """Multiplicative bias-field model (MRI physics: I = true * B(x)).
    N4 via SimpleITK if requested/available, else log-domain low-pass estimate."""
    if use_sitk:
        try:
            import SimpleITK as sitk
            img = sitk.GetImageFromArray(vol.astype(np.float32))
            m = sitk.GetImageFromArray(mask.astype(np.uint8))
            return sitk.GetArrayFromImage(sitk.N4BiasFieldCorrection(img, m)).astype(np.float32)
        except Exception:
            pass
    m = mask.astype(np.float32)
    lg = np.log(np.clip(vol, 1e-3, None)) * m
    field = ndi.gaussian_filter(lg, sigma) / (ndi.gaussian_filter(m, sigma) + 1e-6)
    field = field - field[mask].mean()
    return (vol * np.exp(-field)).astype(np.float32)


def zscore(vol, mask, clip=5.0):
    v = vol[mask]
    out = (vol - v.mean()) / (v.std() + 1e-6)
    out = np.clip(out, -clip, clip)
    out[~mask] = 0
    return out.astype(np.float32)


def landmarks(vol, mask):
    return np.percentile(vol[mask], PCTS)


def harmonize(vol, mask, ref):
    """Piece-wise linear mapping of percentile landmarks onto a shared (federated) reference."""
    lm = landmarks(vol, mask) + np.arange(len(PCTS)) * 1e-4
    out = np.interp(vol, lm, ref).astype(np.float32)
    lo, hi = vol < lm[0], vol > lm[-1]
    out[lo] = ref[0] + (vol[lo] - lm[0])
    out[hi] = ref[-1] + (vol[hi] - lm[-1])
    out[~mask] = 0
    return out
