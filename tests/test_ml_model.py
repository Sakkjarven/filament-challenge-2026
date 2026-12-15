"""Tests for ``src.ml_model`` (Track A, pixel classifier and post-processing).

The learned-model tests train a tiny gradient-boosting classifier on a small
fully synthetic dataset (bright lines on noisy background). Everything is
deterministic, and no files are written outside pytest's ``tmp_path``.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pytest
import tifffile
from scipy.ndimage import binary_dilation
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features import DEFAULT_FEATURE_CONFIG, extract_features  # noqa: E402
from src.ml_model import (  # noqa: E402
    DEFAULT_MODEL_CONFIG,
    DEFAULT_POSTPROCESS,
    load_bundle,
    make_classifier,
    postprocess_binary,
    postprocess_mask,
    predict_prob_frame,
    predict_stack,
    sample_frame_pixels,
    save_bundle,
    save_mask_tif,
    save_prob_tif,
)


# ---------------------------------------------------------------------------
# Helpers and fixtures
# ---------------------------------------------------------------------------


def _id_features(height=32, width=40, n_feat=3) -> np.ndarray:
    """Feature stack where channel 0 is the unique flat pixel index."""
    ids = np.arange(height * width, dtype=np.float32).reshape(height, width)
    feats = np.empty((height, width, n_feat), dtype=np.float32)
    feats[..., 0] = ids
    feats[..., 1] = ids * 0.5
    feats[..., 2] = -ids
    return feats


def _block_mask(height=32, width=40, rows=(8, 16), cols=(10, 18)) -> np.ndarray:
    mask = np.zeros((height, width), dtype=bool)
    mask[rows[0]:rows[1], cols[0]:cols[1]] = True
    return mask


def _make_synthetic_frame(
    seed,
    height=96,
    width=96,
    n_lines=3,
    noise=12.0,
    contrast=500.0,
    background=600.0,
):
    """Return ``(uint16 image, bool mask)`` with bright thin lines."""
    rng = np.random.default_rng(seed)
    img = rng.normal(background, noise, (height, width))
    mask = np.zeros((height, width), dtype=bool)
    for _ in range(n_lines):
        r0 = int(rng.integers(12, height - 12))
        c0 = int(rng.integers(12, width - 12))
        length = int(rng.integers(25, 40))
        angle = float(rng.uniform(0.0, np.pi))
        for s in np.linspace(0.0, length, length * 4):
            rr = int(round(r0 + s * np.sin(angle)))
            cc = int(round(c0 + s * np.cos(angle)))
            if 0 <= rr < height and 0 <= cc < width:
                mask[rr, cc] = True
    img = np.clip(img + contrast * mask, 0, 65535).astype(np.uint16)
    return img, mask


@pytest.fixture(scope="module")
def synthetic_data():
    frames = [_make_synthetic_frame(seed) for seed in (11, 12, 13)]
    feats = [extract_features(img) for img, _ in frames]
    return frames, feats


@pytest.fixture(scope="module")
def trained_bundle(synthetic_data):
    frames, feats = synthetic_data
    rng = np.random.default_rng(42)
    xs, ys = [], []
    for feat, (_, mask) in zip(feats, frames):
        x, y = sample_frame_pixels(
            feat, mask, rng, pos_per_frame=120, neg_per_frame=240
        )
        xs.append(x)
        ys.append(y)
    X = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)

    model_cfg = {
        **DEFAULT_MODEL_CONFIG,
        "max_iter": 60,
        "min_samples_leaf": 10,
        "early_stopping": False,
        "random_state": 42,
    }
    clf = make_classifier(model_cfg)
    clf.fit(X, y)

    postprocess = {
        **DEFAULT_POSTPROCESS,
        "threshold": 0.5,
        "min_size": 0,
        "closing_radius": 0,
        "fill_holes": False,
    }
    bundle = {
        "model": clf,
        "feature_config": dict(DEFAULT_FEATURE_CONFIG),
        "model_config": model_cfg,
        "postprocess": postprocess,
        "meta": {"synthetic": True, "n_samples": int(X.shape[0])},
    }
    return bundle, X, y


# ---------------------------------------------------------------------------
# sample_frame_pixels
# ---------------------------------------------------------------------------


def test_sample_frame_pixels_shapes_balance_and_values():
    feats = _id_features()
    mask = _block_mask()
    x, y = sample_frame_pixels(
        feats,
        mask,
        np.random.default_rng(0),
        pos_per_frame=20,
        neg_per_frame=40,
        hard_neg_fraction=0.5,
        ring_radius=4,
    )

    assert x.shape == (60, feats.shape[-1])
    assert y.shape == (60,)
    assert x.dtype == np.float32
    assert set(np.unique(y)).issubset({0, 1})
    assert int(y.sum()) == 20
    assert int((y == 0).sum()) == 40

    ids = x[:, 0].astype(np.int64)
    assert len(np.unique(ids)) == ids.size  # no duplicated pixels
    flat = feats.reshape(-1, feats.shape[-1])
    np.testing.assert_array_equal(x, flat[ids])

    mask_flat = mask.reshape(-1)
    assert mask_flat[ids[y == 1]].all()
    assert not mask_flat[ids[y == 0]].any()


def test_sample_frame_pixels_empty_mask_returns_only_negatives():
    feats = _id_features(24, 24)
    mask = np.zeros((24, 24), dtype=bool)

    x, y = sample_frame_pixels(
        feats, mask, np.random.default_rng(1), pos_per_frame=10, neg_per_frame=50
    )

    assert x.shape == (50, feats.shape[-1])
    assert y.shape == (50,)
    assert y.sum() == 0
    assert len(np.unique(x[:, 0])) == 50


def test_sample_frame_pixels_full_mask_returns_only_positives():
    feats = _id_features(8, 8)
    mask = np.ones((8, 8), dtype=bool)

    x, y = sample_frame_pixels(
        feats, mask, np.random.default_rng(2), pos_per_frame=100, neg_per_frame=50
    )

    assert x.shape == (64, feats.shape[-1])
    assert y.all()
    assert len(np.unique(x[:, 0])) == 64


def test_sample_frame_pixels_limits_positives_to_available_pixels():
    feats = _id_features(16, 16)
    mask = np.zeros((16, 16), dtype=bool)
    mask[4:7, 4:7] = True  # 9 positive pixels

    x, y = sample_frame_pixels(
        feats, mask, np.random.default_rng(3), pos_per_frame=120, neg_per_frame=20
    )

    assert int(y.sum()) == 9
    assert x.shape == (9 + 20, feats.shape[-1])


def test_sample_frame_pixels_oversampling_returns_each_pixel_once():
    feats = _id_features(10, 10)
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:6, 2:6] = True  # 16 positive pixels

    x, y = sample_frame_pixels(
        feats, mask, np.random.default_rng(4), pos_per_frame=1000, neg_per_frame=10000
    )

    assert x.shape == (10 * 10, feats.shape[-1])
    assert int(y.sum()) == 16
    assert len(np.unique(x[:, 0])) == 100


def test_sample_frame_pixels_hard_negatives_are_in_ring_and_not_duplicated():
    height, width = 40, 40
    feats = _id_features(height, width)
    mask = _block_mask(height, width, rows=(10, 18), cols=(12, 20))
    ring = (binary_dilation(mask, iterations=4) & ~mask).reshape(-1)

    # hard_neg_fraction=1.0: every negative must be a ring pixel.
    x, y = sample_frame_pixels(
        feats,
        mask,
        np.random.default_rng(5),
        pos_per_frame=20,
        neg_per_frame=30,
        hard_neg_fraction=1.0,
        ring_radius=4,
    )
    neg_ids = x[:, 0].astype(np.int64)[y == 0]
    assert neg_ids.size == 30
    assert ring[neg_ids].all()

    # hard_neg_fraction=0.5: at least round(30 * 0.5) = 15 ring pixels,
    # and still no duplicated indices anywhere.
    x2, y2 = sample_frame_pixels(
        feats,
        mask,
        np.random.default_rng(5),
        pos_per_frame=20,
        neg_per_frame=30,
        hard_neg_fraction=0.5,
        ring_radius=4,
    )
    ids2 = x2[:, 0].astype(np.int64)
    neg2 = ids2[y2 == 0]
    assert ring[neg2].sum() >= 15
    assert len(np.unique(neg2)) == neg2.size
    assert len(np.unique(ids2)) == ids2.size
    assert not set(ids2[y2 == 1]).intersection(neg2)


def test_sample_frame_pixels_same_seed_is_deterministic():
    feats = _id_features()
    mask = _block_mask()
    a = sample_frame_pixels(feats, mask, np.random.default_rng(7), 15, 30)
    b = sample_frame_pixels(feats, mask, np.random.default_rng(7), 15, 30)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])

    c = sample_frame_pixels(feats, mask, np.random.default_rng(8), 15, 30)
    assert not (np.array_equal(a[0], c[0]) and np.array_equal(a[1], c[1]))


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------


def test_postprocess_mask_threshold_is_inclusive():
    prob = np.zeros((10, 10), dtype=np.float32)
    prob[1:3, 1:3] = 0.5  # 4 px, exactly at the threshold
    prob[5:7, 5:7] = 0.49  # 4 px, below the threshold
    prob[8, 8] = 0.8

    mask = postprocess_mask(prob, threshold=0.5, min_size=1, closing_radius=0)

    assert mask.shape == prob.shape
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 1})
    assert mask[1:3, 1:3].all()
    assert not mask[5:7, 5:7].any()
    assert mask[8, 8] == 1
    assert int(mask.sum()) == 5

    stricter = postprocess_mask(prob, threshold=0.51, min_size=1, closing_radius=0)
    assert int(stricter.sum()) == 1  # only prob == 0.8 survives


def test_postprocess_empty_inputs_return_empty_uint8():
    prob = np.zeros((16, 24), dtype=np.float32)
    mask = postprocess_mask(prob)
    assert mask.shape == prob.shape
    assert mask.dtype == np.uint8
    assert not mask.any()
    np.testing.assert_array_equal(np.unique(mask), np.array([0], dtype=np.uint8))

    binary = postprocess_binary(np.zeros((16, 24), dtype=bool))
    assert binary.shape == (16, 24)
    assert binary.dtype == np.uint8
    assert not binary.any()


def test_postprocess_removes_small_objects_by_size():
    mask = np.zeros((40, 40), dtype=bool)
    mask[2:6, 2:6] = True  # 16 px
    mask[20:25, 20:25] = True  # 25 px

    kept = postprocess_binary(mask, min_size=20, closing_radius=0)
    assert kept.dtype == np.uint8
    assert int(kept.sum()) == 25
    assert not kept[2:6, 2:6].any()
    assert kept[20:25, 20:25].all()

    # min_size <= 1 disables removal entirely.
    assert int(postprocess_binary(mask, min_size=0, closing_radius=0).sum()) == 41
    assert int(postprocess_binary(mask, min_size=1, closing_radius=0).sum()) == 41
    # min_size=26 also removes the 25 px object.
    assert int(postprocess_binary(mask, min_size=26, closing_radius=0).sum()) == 0

    single = np.zeros((10, 10), dtype=bool)
    single[5, 5] = True
    assert int(postprocess_binary(single, min_size=2, closing_radius=0).sum()) == 0


def test_postprocess_closing_fills_one_pixel_hole():
    mask = np.zeros((15, 15), dtype=bool)
    mask[5:10, 5:10] = True
    mask[7, 7] = False

    closed = postprocess_binary(mask, min_size=0, closing_radius=1)
    assert int(closed.sum()) == int(mask.sum()) + 1
    assert closed[7, 7] == 1
    assert np.all(closed.astype(bool)[mask])  # closing only adds pixels

    untouched = postprocess_binary(mask, min_size=0, closing_radius=0)
    assert int(untouched.sum()) == int(mask.sum())
    assert untouched[7, 7] == 0


def test_postprocess_closing_bridges_small_gap():
    mask = np.zeros((15, 21), dtype=bool)
    mask[6:9, 5:8] = True
    mask[6:9, 9:12] = True  # one empty column between two 3x3 blocks

    closed = postprocess_binary(mask, min_size=0, closing_radius=1)
    assert int(closed.sum()) > int(mask.sum())

    untouched = postprocess_binary(mask, min_size=0, closing_radius=0)
    np.testing.assert_array_equal(untouched, mask.astype(np.uint8))


def test_postprocess_fill_holes_respects_fill_hole_area():
    mask = np.zeros((40, 40), dtype=bool)
    mask[5:35, 5:35] = True
    mask[10:13, 10:13] = False  # 9 px hole
    mask[20:30, 20:30] = False  # 100 px hole

    # scikit-image >= 0.26: max_size removes holes with size <= max_size.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        filled = postprocess_binary(
            mask,
            min_size=20,
            closing_radius=0,
            fill_holes=True,
            fill_hole_area=64,
        )

    assert filled[10:13, 10:13].all()  # small hole filled
    assert not filled[20:30, 20:30].any()  # large hole kept
    assert int(filled.sum()) == int(mask.sum()) + 9

    unfilled = postprocess_binary(mask, min_size=20, closing_radius=0, fill_holes=False)
    assert not unfilled[10:13, 10:13].any()
    assert not unfilled[20:30, 20:30].any()


def test_postprocess_fill_hole_area_survives_strict_warnings():
    mask = np.zeros((40, 40), dtype=bool)
    mask[5:35, 5:35] = True
    mask[10:13, 10:13] = False  # 9 px hole, should be filled
    mask[20:30, 20:30] = False  # 100 px hole, must NOT be filled

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        filled = postprocess_binary(
            mask,
            min_size=20,
            closing_radius=0,
            fill_holes=True,
            fill_hole_area=64,
        )

    assert filled[10:13, 10:13].all()
    assert not filled[20:30, 20:30].any()


# ---------------------------------------------------------------------------
# Classifier: make_classifier / training / predict_prob_frame
# ---------------------------------------------------------------------------


def test_make_classifier_defaults_and_overrides():
    clf = make_classifier()
    params = clf.get_params()
    for key, value in DEFAULT_MODEL_CONFIG.items():
        assert params[key] == value

    custom = make_classifier({"max_iter": 7, "random_state": 3})
    custom_params = custom.get_params()
    assert custom_params["max_iter"] == 7
    assert custom_params["random_state"] == 3
    assert custom_params["learning_rate"] == DEFAULT_MODEL_CONFIG["learning_rate"]
    assert custom_params["max_bins"] == DEFAULT_MODEL_CONFIG["max_bins"]


def test_training_and_predict_prob_frame(trained_bundle, synthetic_data):
    bundle, X, y = trained_bundle
    frames, feats = synthetic_data

    assert X.ndim == 2
    assert y.ndim == 1
    assert X.shape[0] == y.shape[0]
    assert set(np.unique(y)) == {0, 1}

    model = bundle["model"]
    assert list(model.classes_) == [0, 1]

    for (image, gt), feat in zip(frames, feats):
        prob = predict_prob_frame(model, feat)

        assert prob.shape == image.shape
        assert prob.dtype == np.float32
        assert np.isfinite(prob).all()
        assert prob.min() >= 0.0
        assert prob.max() <= 1.0

        # Prediction is deterministic for the same fitted model and features.
        np.testing.assert_array_equal(prob, predict_prob_frame(model, feat))

        yy = gt.ravel()
        pp = prob.ravel()
        auc = roc_auc_score(yy, pp)
        assert auc > 0.95

        pred = pp >= 0.5
        tp = int(np.count_nonzero(pred & yy))
        fp = int(np.count_nonzero(pred & ~yy))
        fn = int(np.count_nonzero(~pred & yy))
        dice = 2.0 * tp / (2.0 * tp + fp + fn)
        assert dice > 0.85

        assert pp[yy].mean() > pp[~yy].mean() + 0.5


# ---------------------------------------------------------------------------
# Bundle and TIFF persistence
# ---------------------------------------------------------------------------


def test_save_and_load_bundle_roundtrip(tmp_path, trained_bundle, synthetic_data):
    bundle, _, _ = trained_bundle
    _, feats = synthetic_data

    path = save_bundle(tmp_path / "nested" / "bundle.joblib", bundle)

    assert isinstance(path, Path)
    assert path.exists()
    assert path.parent.is_dir()

    loaded = load_bundle(path)
    assert isinstance(loaded, dict)
    for key in ("model", "feature_config", "postprocess", "meta"):
        assert key in loaded
    assert loaded["meta"] == bundle["meta"]
    assert loaded["postprocess"] == bundle["postprocess"]

    np.testing.assert_array_equal(
        predict_prob_frame(loaded["model"], feats[0]),
        predict_prob_frame(bundle["model"], feats[0]),
    )


def test_load_bundle_wraps_bare_classifier(tmp_path, trained_bundle, synthetic_data):
    bundle, _, _ = trained_bundle
    _, feats = synthetic_data

    path = tmp_path / "bare_model.joblib"
    joblib.dump(bundle["model"], path)

    loaded = load_bundle(path)
    assert set(loaded) == {"model", "feature_config", "model_config", "postprocess", "meta"}
    assert loaded["feature_config"] == DEFAULT_FEATURE_CONFIG
    assert loaded["postprocess"] == DEFAULT_POSTPROCESS
    assert loaded["meta"] == {}

    np.testing.assert_array_equal(
        predict_prob_frame(loaded["model"], feats[0]),
        predict_prob_frame(bundle["model"], feats[0]),
    )


def test_save_mask_tif_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    mask = rng.integers(0, 2, size=(3, 24, 32), dtype=np.uint8)

    path = tmp_path / "nested" / "mask.tif"
    save_mask_tif(path, mask)

    loaded = tifffile.imread(path)
    assert loaded.shape == mask.shape
    assert loaded.dtype == np.uint8
    np.testing.assert_array_equal(loaded, mask)
    assert set(np.unique(loaded)).issubset({0, 1})

    # Boolean input is written as 0/1 uint8 as well.
    bool_path = tmp_path / "nested" / "mask_bool.tif"
    save_mask_tif(bool_path, mask.astype(bool))
    np.testing.assert_array_equal(tifffile.imread(bool_path), mask)


def test_save_prob_tif_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    prob = rng.integers(0, 256, size=(2, 20, 24), dtype=np.uint8)

    path = tmp_path / "sub" / "prob.tif"
    save_prob_tif(path, prob)

    loaded = tifffile.imread(path)
    assert loaded.shape == prob.shape
    assert loaded.dtype == np.uint8
    np.testing.assert_array_equal(loaded, prob)


# ---------------------------------------------------------------------------
# Stack prediction integration
# ---------------------------------------------------------------------------


def test_predict_stack_shapes_and_probability_encoding(trained_bundle, synthetic_data):
    bundle, _, _ = trained_bundle
    frames, feats = synthetic_data
    stack = np.stack([image for image, _ in frames], axis=0)

    pred, prob = predict_stack(stack, bundle, return_prob=True)

    assert pred.shape == stack.shape
    assert pred.dtype == np.uint8
    assert set(np.unique(pred)).issubset({0, 1})
    assert prob is not None
    assert prob.shape == stack.shape
    assert prob.dtype == np.uint8

    threshold = bundle["postprocess"]["threshold"]
    for i in range(stack.shape[0]):
        raw = predict_prob_frame(bundle["model"], feats[i])
        expected_prob = np.clip(np.rint(raw * 255.0), 0, 255).astype(np.uint8)
        expected_mask = (raw >= threshold).astype(np.uint8)
        np.testing.assert_array_equal(prob[i], expected_prob)
        np.testing.assert_array_equal(pred[i], expected_mask)

    pred_only, no_prob = predict_stack(stack, bundle, return_prob=False)
    assert no_prob is None
    np.testing.assert_array_equal(pred_only, pred)


def test_predict_stack_rejects_non_3d_input(trained_bundle):
    bundle, _, _ = trained_bundle
    with pytest.raises(ValueError):
        predict_stack(np.zeros((16, 16), dtype=np.uint16), bundle)
