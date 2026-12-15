"""Feature extraction for filament segmentation (Track A).

All features are computed from a single 2D frame (uint16 or float). The same
function is used for training, validation, test, control and real data, so the
pipeline is fully deterministic and does not depend on sequence-level state.

Feature groups
--------------
- robust intensity normalisation and background subtraction (two scales);
- relative contrast (foreground / background);
- smoothed foreground at several scales;
- difference of Gaussians (DoG) and scale-normalised LoG;
- local texture (local std, gradient magnitude);
- multi-scale Hessian ridge strength and coherence (bright ridges on dark bg).

The output is a float32 array of shape (H, W, F); `feature_names(cfg)` returns
the F names in the same order.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_laplace

DEFAULT_FEATURE_CONFIG: Dict = {
    "background_sigma_medium": 16.0,
    "background_sigma_large": 32.0,
    "smooth_sigmas": [1.0, 2.0],
    "dog_pairs": [[1.0, 3.0], [2.0, 5.0]],
    "log_sigma": 2.0,
    "hessian_sigmas": [1.0, 1.5, 2.0, 3.0],
    "local_std_sigma": 2.0,
    "grad_sigma": 1.0,
    "eps": 1e-3,
}


def feature_names(cfg: Dict | None = None) -> List[str]:
    """Return feature names in the exact order produced by extract_features."""
    c = {**DEFAULT_FEATURE_CONFIG, **(cfg or {})}
    names: List[str] = [
        "raw_z",
        "sub_med_z",
        "sub_large_z",
        "ratio_med",
        "ratio_large",
    ]
    for s in c["smooth_sigmas"]:
        names.append(f"smooth_{s:g}_z")
    for s1, s2 in c["dog_pairs"]:
        names.append(f"dog_{s1:g}_{s2:g}_z")
    names.append(f"log_{c['log_sigma']:g}_z")
    names.append("local_std_z")
    names.append("grad_mag_z")
    for s in c["hessian_sigmas"]:
        names.append(f"hess_ridge_{s:g}_z")
        names.append(f"hess_coh_{s:g}")
    return names


def _robust_noise(sub: np.ndarray, eps: float) -> float:
    """Robust noise estimate (MAD) of a zero-centred residual image."""
    med = float(np.median(sub))
    mad = float(np.median(np.abs(sub - med)))
    return max(1.4826 * mad, eps)


def extract_features(image: np.ndarray, cfg: Dict | None = None) -> np.ndarray:
    """Extract per-pixel features from a single frame.

    Parameters
    ----------
    image : np.ndarray, shape (H, W)
        Raw frame (uint16, uint8 or float). NaN/inf are replaced by the median.
    cfg : dict, optional
        Overrides for DEFAULT_FEATURE_CONFIG.

    Returns
    -------
    np.ndarray, shape (H, W, F), dtype float32
        Feature stack. Finite by construction.
    """
    c = {**DEFAULT_FEATURE_CONFIG, **(cfg or {})}
    if image.ndim != 2:
        raise ValueError(f"Expected a 2D frame, got shape {image.shape}")

    img = np.asarray(image, dtype=np.float32)
    if not np.isfinite(img).all():
        finite = img[np.isfinite(img)]
        fill = float(np.median(finite)) if finite.size else 0.0
        img = np.nan_to_num(img, nan=fill, posinf=fill, neginf=fill)

    eps = float(c["eps"])
    sig_m = float(c["background_sigma_medium"])
    sig_l = float(c["background_sigma_large"])

    bg_m = gaussian_filter(img, sigma=sig_m, mode="reflect")
    bg_l = gaussian_filter(img, sigma=sig_l, mode="reflect")
    sub_m = img - bg_m
    sub_l = img - bg_l

    # Robust noise scale: use the medium-scale residual, which is dominated by
    # background noise because filaments occupy only a small fraction of pixels.
    noise = _robust_noise(sub_m, eps)
    med_raw = float(np.median(img))

    feats: List[np.ndarray] = []
    feats.append((img - med_raw) / noise)          # raw_z
    feats.append(sub_m / noise)                    # sub_med_z
    feats.append(sub_l / noise)                    # sub_large_z
    feats.append(sub_m / (np.maximum(bg_m, eps)))  # ratio_med
    feats.append(sub_l / (np.maximum(bg_l, eps)))  # ratio_large

    for s in c["smooth_sigmas"]:
        sm = gaussian_filter(sub_l, sigma=float(s), mode="reflect")
        feats.append(sm / noise)

    for s1, s2 in c["dog_pairs"]:
        g1 = gaussian_filter(img, sigma=float(s1), mode="reflect")
        g2 = gaussian_filter(img, sigma=float(s2), mode="reflect")
        feats.append((g1 - g2) / noise)

    log_sigma = float(c["log_sigma"])
    log_resp = -gaussian_laplace(img, sigma=log_sigma, mode="reflect") * (log_sigma ** 2)
    feats.append(log_resp / noise)

    ls = float(c["local_std_sigma"])
    local_var = gaussian_filter(sub_l * sub_l, sigma=ls, mode="reflect")
    feats.append(np.sqrt(np.maximum(local_var, 0.0)) / noise)

    gs = float(c["grad_sigma"])
    g_smooth = gaussian_filter(sub_l, sigma=gs, mode="reflect")
    gy, gx = np.gradient(g_smooth)
    feats.append(np.sqrt(gx * gx + gy * gy) / noise)

    # Multi-scale Hessian on the background-subtracted image. For a bright
    # ridge on dark background, the Hessian has one large negative eigenvalue
    # (across the ridge) and one near-zero eigenvalue (along the ridge).
    for s in c["hessian_sigmas"]:
        sigma = float(s)
        gxx = gaussian_filter(sub_l, sigma=sigma, order=(0, 2), mode="reflect") * (sigma ** 2)
        gyy = gaussian_filter(sub_l, sigma=sigma, order=(2, 0), mode="reflect") * (sigma ** 2)
        gxy = gaussian_filter(sub_l, sigma=sigma, order=(1, 1), mode="reflect") * (sigma ** 2)
        tr = gxx + gyy
        disc = np.sqrt(np.maximum((gxx - gyy) ** 2 + 4.0 * gxy * gxy, 0.0))
        lmin = 0.5 * (tr - disc)
        lmax = 0.5 * (tr + disc)
        ridge = np.maximum(-lmin, 0.0) / noise
        coh = (np.abs(lmin) - np.abs(lmax)) / (np.abs(lmin) + np.abs(lmax) + eps)
        feats.append(ridge.astype(np.float32))
        feats.append(coh.astype(np.float32))

    out = np.stack(feats, axis=-1).astype(np.float32, copy=False)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out


def extract_features_stack(stack: np.ndarray, cfg: Dict | None = None) -> np.ndarray:
    """Extract features for a (T, H, W) stack; returns (T, H, W, F) float32."""
    if stack.ndim != 3:
        raise ValueError(f"Expected a (T, H, W) stack, got shape {stack.shape}")
    return np.stack([extract_features(stack[t], cfg) for t in range(stack.shape[0])], axis=0)
