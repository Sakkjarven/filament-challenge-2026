"""Tests for ``src.features`` (Track A, per-pixel feature extraction).

These tests only depend on numpy/scipy and the public API of ``src/features.py``.
They are intentionally fast: frames are small and every test uses a fixed seed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features import (  # noqa: E402  (path setup must happen first)
    DEFAULT_FEATURE_CONFIG,
    extract_features,
    extract_features_stack,
    feature_names,
)


def _noisy_frame(shape=(64, 80), seed=0, mean=800.0, std=12.0) -> np.ndarray:
    """Deterministic uint16 frame with positive camera-like noise."""
    rng = np.random.default_rng(seed)
    img = rng.normal(mean, std, shape)
    return np.clip(img, 0, 65535).astype(np.uint16)


def _bright_band_frame(
    shape=(96, 96),
    seed=1,
    rows=(44, 48),
    cols=(16, 80),
    background=500.0,
    contrast=400.0,
):
    """Frame with a horizontal bright band on a noisy background."""
    rng = np.random.default_rng(seed)
    img = rng.normal(background, 10.0, shape)
    mask = np.zeros(shape, dtype=bool)
    mask[rows[0]:rows[1], cols[0]:cols[1]] = True
    img[mask] += contrast
    return np.clip(img, 0, 65535).astype(np.uint16), mask


def test_feature_names_are_unique_and_match_output_width():
    names = feature_names()
    assert len(names) == len(set(names))
    assert names  # non-empty

    img = _noisy_frame((48, 64), seed=3)
    feats = extract_features(img)

    assert feats.shape == (48, 64, len(names))
    assert feats.dtype == np.float32
    # Features that the rest of the pipeline relies on must be present.
    for key in ("raw_z", "sub_med_z", "ratio_med", "log_2_z", "hess_ridge_2_z", "hess_coh_2"):
        assert key in names


def test_empty_config_equals_default_config():
    img = _noisy_frame((32, 40), seed=4)
    default = extract_features(img)
    np.testing.assert_array_equal(default, extract_features(img, {}))
    np.testing.assert_array_equal(default, extract_features(img, DEFAULT_FEATURE_CONFIG))


@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
def test_extract_features_shape_dtype_finite(dtype):
    rng = np.random.default_rng(5)
    img = rng.normal(600.0, 20.0, (48, 64)).astype(np.float32)
    if dtype is np.uint16:
        img = np.clip(img, 0, 65535).astype(np.uint16)

    feats = extract_features(img)

    assert feats.shape == (48, 64, len(feature_names()))
    assert feats.dtype == np.float32
    assert np.isfinite(feats).all()
    assert not np.isnan(feats).any()
    assert not np.isinf(feats).any()


def test_extract_features_replaces_nan_and_inf():
    rng = np.random.default_rng(6)
    img = rng.normal(500.0, 10.0, (48, 64)).astype(np.float32)
    img[0:4, :] = np.nan
    img[4:8, :] = np.inf
    img[8:12, :] = -np.inf

    feats = extract_features(img)

    assert feats.shape == (48, 64, len(feature_names()))
    assert feats.dtype == np.float32
    assert np.isfinite(feats).all()


def test_extract_features_all_nan_is_finite_and_zero():
    feats = extract_features(np.full((32, 40), np.nan, dtype=np.float64))
    assert np.isfinite(feats).all()
    # With no finite pixels the input is filled with 0, so every feature is 0.
    np.testing.assert_allclose(feats, 0.0)


@pytest.mark.parametrize("value,dtype", [(0, np.uint16), (1000, np.uint16), (250.0, np.float32)])
def test_extract_features_constant_image_is_finite(value, dtype):
    feats = extract_features(np.full((64, 64), value, dtype=dtype))
    assert feats.shape == (64, 64, len(feature_names()))
    assert feats.dtype == np.float32
    assert np.isfinite(feats).all()


def test_extract_features_is_deterministic():
    img = _noisy_frame((64, 72), seed=7)
    np.testing.assert_array_equal(extract_features(img), extract_features(img))


def test_extract_features_does_not_modify_input():
    img = _noisy_frame((32, 32), seed=8)
    before = img.copy()
    extract_features(img)
    np.testing.assert_array_equal(img, before)
    assert img.dtype == before.dtype


def test_extract_features_stack_matches_per_frame():
    rng = np.random.default_rng(9)
    stack = np.clip(rng.normal(600.0, 20.0, (4, 32, 48)), 0, 65535).astype(np.uint16)

    feats = extract_features_stack(stack)

    assert feats.shape == (4, 32, 48, len(feature_names()))
    assert feats.dtype == np.float32
    assert np.isfinite(feats).all()
    for t in range(stack.shape[0]):
        np.testing.assert_array_equal(feats[t], extract_features(stack[t]))


def test_extract_features_stack_handles_non_finite_frames():
    stack = np.zeros((3, 24, 24), dtype=np.float32)
    stack[0] = np.nan
    stack[1] = np.inf
    stack[2, 0, 0] = -np.inf

    feats = extract_features_stack(stack)

    assert feats.shape == (3, 24, 24, len(feature_names()))
    assert np.isfinite(feats).all()


def test_extract_features_rejects_non_2d_input():
    with pytest.raises(ValueError):
        extract_features(np.zeros((2, 8, 8), dtype=np.uint16))


def test_extract_features_stack_rejects_non_3d_input():
    with pytest.raises(ValueError):
        extract_features_stack(np.zeros((8, 8), dtype=np.uint16))
    with pytest.raises(ValueError):
        extract_features_stack(np.zeros((2, 2, 8, 8), dtype=np.uint16))


@pytest.mark.parametrize(
    "feature_name",
    ["hess_ridge_1_z", "hess_ridge_1.5_z", "hess_ridge_2_z", "hess_ridge_3_z"],
)
def test_bright_line_has_stronger_hess_ridge_than_background(feature_name):
    img, line_mask = _bright_band_frame()
    feats = extract_features(img)
    idx = feature_names().index(feature_name)

    line_mean = float(feats[line_mask][:, idx].mean())
    # Rows 70:96 are far away from the band (rows 44:48).
    background_mean = float(feats[70:, :, idx].mean())

    assert np.isfinite(line_mean) and np.isfinite(background_mean)
    assert line_mean > 1.0
    assert background_mean < 1.0
    assert line_mean > 10.0 * background_mean + 0.5


@pytest.mark.parametrize("feature_name", ["hess_coh_1", "hess_coh_2"])
def test_bright_line_has_positive_hess_coherence(feature_name):
    img, line_mask = _bright_band_frame(seed=2)
    feats = extract_features(img)
    idx = feature_names().index(feature_name)

    line_mean = float(feats[line_mask][:, idx].mean())
    background_mean = float(feats[70:, :, idx].mean())

    assert line_mean > 0.5
    assert line_mean > background_mean


def test_custom_feature_config_changes_output_width_and_names():
    cfg = {
        "hessian_sigmas": [1.5],
        "smooth_sigmas": [0.5, 3.0],
        "dog_pairs": [[1.0, 4.0]],
        "log_sigma": 1.5,
    }
    names = feature_names(cfg)
    assert "hess_ridge_1.5_z" in names
    assert "hess_coh_1.5" in names
    assert "smooth_0.5_z" in names
    assert "smooth_3_z" in names
    assert "dog_1_4_z" in names
    assert "log_1.5_z" in names
    assert "hess_ridge_2_z" not in names

    feats = extract_features(_noisy_frame((40, 48), seed=10), cfg)
    assert feats.shape == (40, 48, len(names))
    assert feats.dtype == np.float32
    assert np.isfinite(feats).all()
