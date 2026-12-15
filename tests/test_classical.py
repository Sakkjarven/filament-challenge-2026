"""Тесты классического алгоритма сегментации (src/classical.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # чтобы тесты работали и без `python -m pytest`
    sys.path.insert(0, str(ROOT))

from src.classical import (  # noqa: E402
    DEFAULT_CONFIG,
    estimate_background,
    postprocess,
    ridge_response,
    segment_frame,
    segment_stack,
    threshold_map,
)
from src.metrics import binary_metrics  # noqa: E402


# ---------------------------------------------------------------------------
# Синтетика: яркая изогнутая линия шириной ~5 px на неоднородном фоне + шум.
# ---------------------------------------------------------------------------
def _make_synthetic_line(
    height: int = 128,
    width: int = 128,
    line_width: float = 5.0,
    noise: float = 15.0,
    amplitude: float = 350.0,
    psf_sigma: float = 1.7,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.linspace(10.0, width - 11.0, 600)
    y = height / 2.0 + 22.0 * np.sin(2.0 * np.pi * (x - 10.0) / 100.0)
    curve = np.column_stack([y, x])  # (row, col)
    yy, xx = np.mgrid[0:height, 0:width]
    coords = np.column_stack([yy.ravel(), xx.ravel()]).astype(float)
    dist, _ = cKDTree(curve).query(coords)
    dist = dist.reshape(height, width).astype(np.float32)
    gt = dist <= line_width / 2.0
    background = (
        110.0
        + 35.0 * (xx / (width - 1))
        + 20.0 * np.sin(yy / 22.0)
        + 15.0 * np.cos((xx + yy) / 35.0)
    ).astype(np.float32)
    signal = amplitude * np.exp(-(dist ** 2) / (2.0 * psf_sigma ** 2))
    image = background + signal + rng.normal(0.0, noise, (height, width))
    image = np.clip(image, 0, 65535).astype(np.uint16)
    return image, gt


def _make_bright_line(height: int = 48, width: int = 48) -> np.ndarray:
    image = np.zeros((height, width), dtype=np.float32)
    image[height // 2 - 2 : height // 2 + 3, 6 : width - 6] = 1.0
    return ndi.gaussian_filter(image, sigma=1.5)


# ---------------------------------------------------------------------------
# estimate_background
# ---------------------------------------------------------------------------
def test_estimate_background_shapes_and_dtype():
    image = np.full((32, 40), 1000, dtype=np.uint16)
    for method in ("gaussian", "opening", "rolling"):
        bg = estimate_background(image, method=method, radius=5)
        assert bg.shape == image.shape
        assert bg.dtype == np.float32
        assert np.all(np.isfinite(bg))
        assert np.all(bg >= 0.0)


def test_estimate_background_follows_smooth_gradient():
    height, width = 64, 80
    xx = np.arange(width, dtype=np.float32)[None, :]
    gradient = np.broadcast_to(100.0 + 1.0 * xx, (height, width)).copy()
    for method in ("gaussian", "opening", "rolling"):
        bg = estimate_background(gradient, method=method, radius=10)
        # На гладком линейном градиенте оценка фона должна быть близка к нему
        # (rolling — приближённый метод, поэтому допуск чуть шире).
        assert np.mean(np.abs(bg - gradient)) < 4.0


def test_estimate_background_invalid_arguments():
    image = np.zeros((8, 8), dtype=np.float32)
    with pytest.raises(ValueError):
        estimate_background(image, method="unknown")
    with pytest.raises(ValueError):
        estimate_background(image, method="gaussian", radius=0)
    with pytest.raises(ValueError):
        estimate_background(np.zeros((8, 8), dtype=np.float32)[0], method="gaussian")


# ---------------------------------------------------------------------------
# ridge_response
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("method", ["frangi", "sato", "meijering", "hessian", None])
def test_ridge_response_basic_properties(method):
    image = _make_bright_line()
    response = ridge_response(image, {"ridge_method": method, "ridge_sigmas": [1.5, 2.5]})
    assert response.shape == image.shape
    assert response.dtype == np.float32
    assert np.all(np.isfinite(response))
    assert np.all(response >= 0.0)
    if method is not None:
        # Отклик на яркой линии должен быть заметно выше, чем на пустом фоне.
        line_value = float(response[24, 24])
        corner_value = float(response[2, 2])
        assert line_value > 0.0
        assert line_value > corner_value


def test_ridge_response_constant_and_empty_are_zero():
    constant = np.full((16, 16), 7.0, dtype=np.float32)
    response = ridge_response(constant, {"ridge_method": "frangi"})
    assert not response.any()

    empty = np.zeros((0, 0), dtype=np.float32)
    assert ridge_response(empty, {"ridge_method": "frangi"}).shape == (0, 0)


def test_ridge_response_none_returns_normalized_signal():
    image = np.zeros((8, 8), dtype=np.float32)
    image[2:4, 2:4] = 10.0
    response = ridge_response(
        image, {"ridge_method": None, "normalize_response": True}
    )
    assert response.max() == pytest.approx(1.0)
    assert response[2, 2] == pytest.approx(1.0)
    assert response[0, 0] == pytest.approx(0.0)


def test_ridge_response_black_ridges_detects_dark_lines():
    bright = _make_bright_line()
    dark = 1.0 - bright
    bright_response = ridge_response(
        bright,
        {"ridge_method": "frangi", "ridge_black_ridges": False, "ridge_sigmas": [1.5]},
    )
    dark_response = ridge_response(
        dark,
        {"ridge_method": "frangi", "ridge_black_ridges": True, "ridge_sigmas": [1.5]},
    )
    # Оба варианта должны выделять свою линию в её центре.
    assert bright_response[24, 24] > bright_response[2, 2]
    assert dark_response[24, 24] > dark_response[2, 2]


def test_ridge_response_invalid_method_and_sigmas():
    image = _make_bright_line()
    with pytest.raises(ValueError):
        ridge_response(image, {"ridge_method": "nope"})
    with pytest.raises(ValueError):
        ridge_response(image, {"ridge_method": "frangi", "ridge_sigmas": []})
    with pytest.raises(ValueError):
        ridge_response(image, {"ridge_method": "frangi", "ridge_sigmas": [0.0]})


# ---------------------------------------------------------------------------
# threshold_map
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("method", ["otsu", "triangle", "yen", "li", "sigma"])
def test_threshold_map_automatic_methods(method):
    response = np.zeros((32, 32), dtype=np.float32)
    response[8:24, 14:18] = 1.0
    response += np.linspace(0.0, 0.05, 32, dtype=np.float32)[None, :]
    mask = threshold_map(response, {"threshold_method": method, "hysteresis_low_ratio": None})
    assert mask.shape == response.shape
    assert mask.dtype == bool
    assert mask.any()
    assert not mask.all()
    assert mask[16, 16]


def test_threshold_map_constant_and_empty_are_empty():
    for value in (0.0, 3.5):
        response = np.full((12, 12), value, dtype=np.float32)
        for method in ("otsu", "triangle", "yen", "li", "sigma"):
            mask = threshold_map(response, {"threshold_method": method})
            assert mask.shape == response.shape
            assert not mask.any()

    empty = np.zeros((0, 5), dtype=np.float32)
    mask = threshold_map(empty, {"threshold_method": "otsu"})
    assert mask.shape == (0, 5)
    assert mask.dtype == bool


def test_threshold_map_fixed_and_validation():
    response = np.array([[0.0, 0.4, 0.9]], dtype=np.float32)
    mask = threshold_map(
        response,
        {
            "threshold_method": "fixed",
            "threshold_fixed_value": 0.5,
            "hysteresis_low_ratio": None,
        },
    )
    assert mask.tolist() == [[False, False, True]]

    with pytest.raises(ValueError):
        threshold_map(response, {"threshold_method": "fixed"})
    with pytest.raises(ValueError):
        threshold_map(response, {"threshold_method": "unknown"})
    with pytest.raises(ValueError):
        threshold_map(response, {"threshold_scale": 0.0})
    with pytest.raises(ValueError):
        threshold_map(response, {"hysteresis_low_ratio": 1.5})


def test_threshold_map_hysteresis_connects_weak_regions():
    response = np.zeros((1, 12), dtype=np.float32)
    response[0, 2:4] = 1.0  # сильная затравка
    response[0, 4:7] = 0.6  # слабая, но связанная область
    response[0, 9] = 0.6  # изолированный слабый пиксель

    without = threshold_map(
        response,
        {
            "threshold_method": "fixed",
            "threshold_fixed_value": 0.8,
            "hysteresis_low_ratio": None,
        },
    )
    with_hysteresis = threshold_map(
        response,
        {
            "threshold_method": "fixed",
            "threshold_fixed_value": 0.8,
            "hysteresis_low_ratio": 0.5,
        },
    )
    assert without.tolist() == [[False, False, True, True, False, False, False, False, False, False, False, False]]
    # Связанная слабая область добавляется, изолированная — нет.
    assert with_hysteresis[0, 4:7].all()
    assert not with_hysteresis[0, 9]


# ---------------------------------------------------------------------------
# postprocess
# ---------------------------------------------------------------------------
def test_postprocess_removes_small_objects():
    mask = np.zeros((20, 20), dtype=bool)
    mask[2:7, 2:7] = True  # 25 пикселей
    mask[12:14, 12:14] = True  # 4 пикселя
    out = postprocess(
        mask,
        {"min_object_size": 10, "closing_radius": 0, "fill_holes": False},
    )
    assert out[2:7, 2:7].all()
    assert not out[12:14, 12:14].any()


def test_postprocess_fills_holes():
    mask = np.zeros((15, 15), dtype=bool)
    mask[3:12, 3:12] = True
    mask[7, 7] = False
    assert not mask[7, 7]
    out = postprocess(
        mask,
        {"min_object_size": 0, "closing_radius": 0, "fill_holes": True},
    )
    assert out[7, 7]


def test_postprocess_closing_connects_gap_and_keeps_border():
    mask = np.zeros((20, 20), dtype=bool)
    mask[5:8, 2:8] = True
    mask[5:8, 9:15] = True  # разрыв в 1 пиксель
    bridge = postprocess(
        mask,
        {"closing_radius": 2, "fill_holes": False, "min_object_size": 0},
    )
    labels, n_labels = ndi.label(bridge)
    assert n_labels == 1

    border_mask = np.zeros((10, 10), dtype=bool)
    border_mask[0:3, 0:3] = True
    kept = postprocess(
        border_mask,
        {"closing_radius": 2, "fill_holes": False, "min_object_size": 0},
    )
    assert kept[0, 0]


def test_postprocess_disabled_steps_preserve_mask():
    rng = np.random.default_rng(0)
    mask = rng.random((24, 24)) > 0.7
    out = postprocess(
        mask,
        {
            "closing_radius": 0,
            "fill_holes": False,
            "min_object_size": 0,
        },
    )
    assert np.array_equal(out, mask)


def test_postprocess_empty_and_invalid():
    empty = np.zeros((0, 0), dtype=bool)
    assert postprocess(empty).shape == (0, 0)
    assert not postprocess(np.zeros((5, 5), dtype=bool)).any()
    with pytest.raises(ValueError):
        postprocess(np.zeros((4, 4, 4), dtype=bool))
    with pytest.raises(ValueError):
        postprocess(np.ones((5, 5), dtype=bool), {"closing_radius": -1})
    with pytest.raises(ValueError):
        postprocess(np.ones((5, 5), dtype=bool), {"min_object_size": -5})


# ---------------------------------------------------------------------------
# segment_frame / segment_stack
# ---------------------------------------------------------------------------
def test_segment_frame_synthetic_line_dice():
    image, gt = _make_synthetic_line()
    mask = segment_frame(image)  # DEFAULT_CONFIG
    assert mask.shape == gt.shape
    assert mask.dtype == bool
    assert mask.any()
    assert mask.mean() < 0.5  # не вся яркая картинка
    metrics = binary_metrics(mask, gt)
    assert metrics["dice"] > 0.5, f"dice={metrics['dice']:.3f}"


def test_segment_frame_empty_and_constant_images():
    for image in (
        np.zeros((32, 32), dtype=np.uint16),
        np.full((32, 32), 1234, dtype=np.uint16),
    ):
        mask = segment_frame(image)
        assert mask.shape == image.shape
        assert mask.dtype == bool
        assert not mask.any()


def test_segment_frame_all_steps_can_be_disabled():
    image = np.zeros((32, 32), dtype=np.uint16)
    image[10:20, 14:18] = 255
    cfg = {
        "background_method": None,
        "denoise_sigma": 0.0,
        "ridge_method": None,
        "normalize_response": False,
        "threshold_method": "fixed",
        "threshold_fixed_value": 127.0,
        "hysteresis_low_ratio": None,
        "closing_radius": 0,
        "fill_holes": False,
        "min_object_size": 0,
    }
    mask = segment_frame(image, cfg)
    expected = image > 127
    assert np.array_equal(mask, expected)


def test_segment_frame_rejects_bad_config_and_shape():
    image = np.zeros((16, 16), dtype=np.float32)
    with pytest.raises(ValueError):
        segment_frame(image, {"threshold_methodd": "otsu"})  # опечатка в ключе
    with pytest.raises(ValueError):
        segment_frame(np.zeros((4, 4, 4), dtype=np.float32))


def test_segment_stack_shape_dtype_and_consistency():
    stack = np.zeros((3, 48, 48), dtype=np.uint16)
    for t in range(3):
        stack[t, 10 + t : 14 + t, 8:40] = 800
    stack = np.clip(
        stack.astype(np.float32)
        + np.random.default_rng(0).normal(0, 5, stack.shape),
        0,
        65535,
    ).astype(np.uint16)

    out = segment_stack(stack)
    assert out.shape == stack.shape
    assert out.dtype == np.uint8
    assert set(np.unique(out)).issubset({0, 1})
    for t in range(stack.shape[0]):
        assert np.array_equal(out[t], segment_frame(stack[t]).astype(np.uint8))


def test_segment_stack_rejects_non_3d():
    with pytest.raises(ValueError):
        segment_stack(np.zeros((32, 32), dtype=np.uint16))


def test_default_config_is_not_mutated_by_calls():
    before = {key: (list(value) if isinstance(value, list) else value) for key, value in DEFAULT_CONFIG.items()}
    image = np.zeros((16, 16), dtype=np.uint16)
    segment_frame(image, {"threshold_method": "triangle"})
    segment_stack(np.zeros((1, 16, 16), dtype=np.uint16), {"ridge_method": None})
    after = {key: (list(value) if isinstance(value, list) else value) for key, value in DEFAULT_CONFIG.items()}
    assert before == after
