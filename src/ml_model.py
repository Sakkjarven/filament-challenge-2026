"""Pixel classifier and post-processing for filament segmentation (Track A).

The learned model is a HistGradientBoostingClassifier over the multi-scale
features from `features.py`. It is trained on pixels sampled from training
sequences only; validation sequences are used to choose the probability
threshold and morphological post-processing; test sequences are evaluated once.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import joblib
import numpy as np
from scipy.ndimage import binary_dilation
from skimage.morphology import closing, disk, remove_small_objects

try:  # package import (`python -m src.train`) and script import (`python src/train.py`)
    from .features import DEFAULT_FEATURE_CONFIG, extract_features
except ImportError:  # pragma: no cover
    from features import DEFAULT_FEATURE_CONFIG, extract_features

DEFAULT_MODEL_CONFIG: Dict = {
    "max_iter": 220,
    "learning_rate": 0.08,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 50,
    "l2_regularization": 1.0,
    "max_bins": 255,
    "early_stopping": False,
    "random_state": 42,
    "verbose": 0,
}

DEFAULT_POSTPROCESS: Dict = {
    "threshold": 0.5,
    "min_size": 20,
    "closing_radius": 1,
    "fill_holes": False,
    "fill_hole_area": 64,
}

DEFAULT_SAMPLING: Dict = {
    "frames_per_sequence": 15,
    "pos_per_frame": 120,
    "neg_per_frame": 240,
    "hard_neg_fraction": 0.5,
    "ring_radius": 4,
}


def sample_frame_pixels(
    feats: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    pos_per_frame: int = 120,
    neg_per_frame: int = 240,
    hard_neg_fraction: float = 0.5,
    ring_radius: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample positive and negative pixels from one frame.

    Positives are sampled uniformly from GT foreground. Negatives are split
    between "hard" pixels in a thin ring around the GT foreground (to teach
    the boundary) and uniformly random background pixels.
    """
    mask_b = np.asarray(mask).astype(bool)
    h, w, n_feat = feats.shape
    flat = feats.reshape(-1, n_feat)
    y_flat = mask_b.reshape(-1)

    pos_idx = np.flatnonzero(y_flat)
    if pos_idx.size:
        n_pos = min(int(pos_per_frame), pos_idx.size)
        pos_idx = rng.choice(pos_idx, size=n_pos, replace=False)
    else:
        pos_idx = np.empty(0, dtype=np.int64)

    neg_pool = np.flatnonzero(~y_flat)
    n_neg = int(neg_per_frame)
    if neg_pool.size == 0 or n_neg == 0:
        neg_idx = np.empty(0, dtype=np.int64)
    else:
        n_hard_target = int(round(n_neg * float(hard_neg_fraction)))
        hard_idx = np.empty(0, dtype=np.int64)
        if n_hard_target > 0 and y_flat.any():
            dil = binary_dilation(mask_b, iterations=max(1, int(ring_radius)))
            hard_flat = (dil & ~mask_b).reshape(-1)
            hard_idx = np.flatnonzero(hard_flat)
            if hard_idx.size > n_hard_target:
                hard_idx = rng.choice(hard_idx, size=n_hard_target, replace=False)
        n_rest = n_neg - hard_idx.size
        # Exclude hard pixels from the random pool to avoid duplicates.
        if hard_idx.size:
            hard_mask_flat = np.zeros(h * w, dtype=bool)
            hard_mask_flat[hard_idx] = True
            random_pool = neg_pool[~hard_mask_flat[neg_pool]]
        else:
            random_pool = neg_pool
        if random_pool.size:
            n_rest = min(n_rest, random_pool.size)
            rand_idx = rng.choice(random_pool, size=n_rest, replace=False)
        else:
            rand_idx = np.empty(0, dtype=np.int64)
        neg_idx = np.concatenate([hard_idx, rand_idx])

    idx = np.concatenate([pos_idx, neg_idx])
    y = np.concatenate(
        [np.ones(pos_idx.size, dtype=np.uint8), np.zeros(neg_idx.size, dtype=np.uint8)]
    )
    if idx.size:
        order = rng.permutation(idx.size)
        idx = idx[order]
        y = y[order]
    return flat[idx].astype(np.float32, copy=False), y


def make_classifier(model_cfg: Optional[Dict] = None):
    """Create an unfitted HistGradientBoostingClassifier."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    cfg = {**DEFAULT_MODEL_CONFIG, **(model_cfg or {})}
    return HistGradientBoostingClassifier(**cfg)


def predict_prob_frame(model, feats: np.ndarray) -> np.ndarray:
    """Predict foreground probability for one frame; returns (H, W) float32."""
    h, w, n_feat = feats.shape
    x = feats.reshape(-1, n_feat)
    prob = model.predict_proba(x)[:, 1]
    return prob.reshape(h, w).astype(np.float32, copy=False)


def postprocess_binary(
    mask: np.ndarray,
    min_size: int = 20,
    closing_radius: int = 1,
    fill_holes: bool = False,
    fill_hole_area: int = 64,
) -> np.ndarray:
    """Apply morphological post-processing to a binary mask."""
    mask = np.asarray(mask).astype(bool)
    if closing_radius and closing_radius > 0:
        mask = closing(mask, footprint=disk(int(closing_radius)))
    if min_size and min_size > 1:
        # skimage >= 0.26: max_size removes objects with size <= max_size.
        mask = remove_small_objects(mask, max_size=int(min_size) - 1, connectivity=2)
    if fill_holes and fill_hole_area and fill_hole_area > 0:
        try:
            from skimage.morphology import remove_small_holes

            # skimage >= 0.26: max_size removes holes with size <= max_size.
            mask = remove_small_holes(mask, max_size=max(1, int(fill_hole_area) - 1))
        except (ImportError, TypeError):
            from scipy.ndimage import binary_fill_holes

            mask = binary_fill_holes(mask)
    return mask.astype(np.uint8, copy=False)


def postprocess_mask(
    prob: np.ndarray,
    threshold: float = 0.5,
    min_size: int = 20,
    closing_radius: int = 1,
    fill_holes: bool = False,
    fill_hole_area: int = 64,
) -> np.ndarray:
    """Threshold a probability map and apply morphological post-processing.

    Parameters
    ----------
    prob : np.ndarray, shape (H, W)
        Foreground probability in [0, 1] (float).
    """
    mask = np.asarray(prob) >= float(threshold)
    return postprocess_binary(
        mask,
        min_size=min_size,
        closing_radius=closing_radius,
        fill_holes=fill_holes,
        fill_hole_area=fill_hole_area,
    )


def predict_stack(
    stack: np.ndarray,
    bundle: Dict,
    return_prob: bool = True,
    feature_config: Optional[Dict] = None,
    postprocess: Optional[Dict] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Run the learned segmenter on a (T, H, W) stack.

    Returns
    -------
    pred : np.ndarray, shape (T, H, W), uint8 (0/1)
    prob_u8 : np.ndarray or None, shape (T, H, W), uint8 (0..255)
    """
    if stack.ndim != 3:
        raise ValueError(f"Expected a (T, H, W) stack, got shape {stack.shape}")
    model = bundle["model"] if isinstance(bundle, dict) else bundle
    if isinstance(bundle, dict):
        base_feat = {**DEFAULT_FEATURE_CONFIG, **bundle.get("feature_config", {})}
        base_pp = {**DEFAULT_POSTPROCESS, **bundle.get("postprocess", {})}
    else:
        base_feat = dict(DEFAULT_FEATURE_CONFIG)
        base_pp = dict(DEFAULT_POSTPROCESS)
    feat_cfg = {**base_feat, **(feature_config or {})}
    pp = {**base_pp, **(postprocess or {})}

    t, h, w = stack.shape
    pred = np.zeros((t, h, w), dtype=np.uint8)
    prob_u8 = np.zeros((t, h, w), dtype=np.uint8) if return_prob else None
    for i in range(t):
        feats = extract_features(stack[i], feat_cfg)
        prob = predict_prob_frame(model, feats)
        pred[i] = postprocess_mask(prob, **pp)
        if prob_u8 is not None:
            prob_u8[i] = np.clip(np.rint(prob * 255.0), 0, 255).astype(np.uint8)
    return pred, prob_u8


def save_bundle(path: str | Path, bundle: Dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    return path


def load_bundle(path: str | Path) -> Dict:
    path = Path(path)
    obj = joblib.load(path)
    if not isinstance(obj, dict) or "model" not in obj:
        # Backward-compatible: a bare classifier.
        return {
            "model": obj,
            "feature_config": DEFAULT_FEATURE_CONFIG,
            "model_config": DEFAULT_MODEL_CONFIG,
            "postprocess": DEFAULT_POSTPROCESS,
            "meta": {},
        }
    return obj


def save_prob_tif(path: str | Path, prob_u8: np.ndarray) -> None:
    """Save a (T, H, W) uint8 probability stack as a multi-page TIFF."""
    import tifffile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(
        path,
        np.asarray(prob_u8, dtype=np.uint8),
        photometric="minisblack",
        compression="zlib",
    )


def save_mask_tif(path: str | Path, mask: np.ndarray) -> None:
    """Save a (T, H, W) binary stack as a multi-page uint8 TIFF (0/1)."""
    import tifffile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(
        path,
        (np.asarray(mask) > 0).astype(np.uint8),
        photometric="minisblack",
        compression="zlib",
    )
