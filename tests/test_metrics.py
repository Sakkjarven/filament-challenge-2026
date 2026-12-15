"""Тесты метрик бинарной сегментации (src/metrics.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # чтобы тесты работали и без `python -m pytest`
    sys.path.insert(0, str(ROOT))

from src.metrics import (  # noqa: E402
    binary_metrics,
    confusion_counts,
    evaluate_sequence,
    per_frame_metrics,
)


def test_confusion_counts_known_values():
    gt = np.array([[1, 1, 0, 0], [0, 0, 0, 0]], dtype=bool)
    pred = np.array([[0, 1, 1, 0], [0, 0, 0, 0]], dtype=bool)
    counts = confusion_counts(pred, gt)
    assert counts == {"tp": 1, "fp": 1, "fn": 1, "tn": 5}


def test_confusion_counts_accepts_0_1_and_bool():
    pred_int = np.array([[1, 0], [1, 1]], dtype=np.uint8)
    gt_int = np.array([[1, 1], [0, 1]], dtype=np.int32)
    pred_bool = pred_int.astype(bool)
    gt_bool = gt_int.astype(bool)
    assert confusion_counts(pred_int, gt_int) == confusion_counts(pred_bool, gt_bool)
    assert confusion_counts(pred_int, gt_int) == {"tp": 2, "fp": 1, "fn": 1, "tn": 0}


def test_confusion_counts_shape_mismatch_raises():
    with pytest.raises(ValueError):
        confusion_counts(np.zeros((3, 4), dtype=bool), np.zeros((3, 5), dtype=bool))


def test_binary_metrics_perfect_match():
    mask = np.zeros((8, 8), dtype=bool)
    mask[2:5, 1:4] = True
    m = binary_metrics(mask, mask)
    assert m["dice"] == pytest.approx(1.0)
    assert m["iou"] == pytest.approx(1.0)
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(1.0)
    assert m["tp"] == int(mask.sum())
    assert m["fp"] == 0 and m["fn"] == 0


def test_binary_metrics_both_empty_is_one():
    empty = np.zeros((6, 7), dtype=bool)
    m = binary_metrics(empty, empty)
    assert (m["dice"], m["iou"], m["precision"], m["recall"]) == (1.0, 1.0, 1.0, 1.0)
    assert (m["tp"], m["fp"], m["fn"]) == (0, 0, 0)


def test_binary_metrics_gt_empty_pred_nonempty_is_zero():
    pred = np.zeros((4, 4), dtype=bool)
    pred[0:2, 0:2] = True
    gt = np.zeros((4, 4), dtype=bool)
    m = binary_metrics(pred, gt)
    assert m["dice"] == 0.0
    assert m["iou"] == 0.0
    assert m["precision"] == 0.0
    assert m["recall"] == 0.0
    assert (m["tp"], m["fp"], m["fn"]) == (0, 4, 0)


def test_binary_metrics_pred_empty_gt_nonempty_is_zero():
    pred = np.zeros((4, 4), dtype=bool)
    gt = np.zeros((4, 4), dtype=bool)
    gt[1, 1:4] = True
    m = binary_metrics(pred, gt)
    assert m["dice"] == 0.0
    assert m["iou"] == 0.0
    assert m["precision"] == 0.0
    assert m["recall"] == 0.0
    assert (m["tp"], m["fp"], m["fn"]) == (0, 0, 3)


def test_binary_metrics_partial_overlap_formulas():
    gt = np.zeros((4, 4), dtype=bool)
    pred = np.zeros((4, 4), dtype=bool)
    gt[0, 0:2] = True
    gt[1, 0] = True
    pred[0, 1:3] = True
    pred[1, 0] = True
    # tp = 2 (gt[0,1], gt[1,0]); fp = 1 (pred[0,2]); fn = 1 (gt[0,0])
    m = binary_metrics(pred, gt)
    assert (m["tp"], m["fp"], m["fn"]) == (2, 1, 1)
    assert m["dice"] == pytest.approx(4.0 / 6.0)
    assert m["iou"] == pytest.approx(2.0 / 4.0)
    assert m["precision"] == pytest.approx(2.0 / 3.0)
    assert m["recall"] == pytest.approx(2.0 / 3.0)


def test_binary_metrics_returns_finite_values_for_edge_cases():
    shapes = [(2, 3), (5, 5), (1, 1)]
    for shape in shapes:
        empty = np.zeros(shape, dtype=bool)
        full = np.ones(shape, dtype=bool)
        for pred, gt in ((empty, empty), (empty, full), (full, empty), (full, full)):
            m = binary_metrics(pred, gt)
            for key in ("dice", "iou", "precision", "recall"):
                assert np.isfinite(m[key])
                assert 0.0 <= m[key] <= 1.0


def test_per_frame_metrics_3d_shapes_and_values():
    gt = np.zeros((3, 6, 6), dtype=bool)
    pred = np.zeros((3, 6, 6), dtype=bool)
    gt[0, 0:2, 0:2] = True  # 4 пикселя
    pred[0, 0:2, 0:2] = True  # идеально
    gt[1, 1:4, 1] = True  # 3 пикселя
    pred[1, 1:3, 1] = True  # 2 из 3
    # кадр 2: обе маски пусты
    out = per_frame_metrics(pred, gt)
    assert set(out) == {"dice", "iou", "precision", "recall"}
    for key in out:
        assert out[key].shape == (3,)
        assert out[key].dtype == np.float64
    assert out["dice"][0] == pytest.approx(1.0)
    assert out["dice"][1] == pytest.approx(4.0 / 5.0)
    assert out["iou"][1] == pytest.approx(2.0 / 3.0)
    assert out["precision"][1] == pytest.approx(1.0)
    assert out["recall"][1] == pytest.approx(2.0 / 3.0)
    assert out["dice"][2] == pytest.approx(1.0)  # обе пусты по соглашению


def test_per_frame_metrics_2d_returns_one_frame():
    mask = np.zeros((6, 6), dtype=bool)
    mask[1:3, 1:3] = True
    out = per_frame_metrics(mask, mask)
    for key in out:
        assert out[key].shape == (1,)
        assert out[key][0] == pytest.approx(1.0)


def test_per_frame_metrics_shape_mismatch_raises():
    with pytest.raises(ValueError):
        per_frame_metrics(np.zeros((2, 4, 4), bool), np.zeros((3, 4, 4), bool))


def test_per_frame_metrics_invalid_ndim_raises():
    with pytest.raises(ValueError):
        per_frame_metrics(np.zeros(4, bool), np.zeros(4, bool))


def test_evaluate_sequence_keys_and_aggregation():
    gt = np.zeros((3, 5, 5), dtype=bool)
    pred = np.zeros((3, 5, 5), dtype=bool)
    # кадр 0: идеально, 4 пикселя
    gt[0, 0:2, 0:2] = True
    pred[0, 0:2, 0:2] = True
    # кадр 1: tp=2, fp=1, fn=1
    gt[1, 0, 0:3] = True
    pred[1, 0, 1:4] = True
    # кадр 2: обе пусты
    res = evaluate_sequence(pred, gt)
    expected_keys = {
        "dice", "iou", "precision", "recall",
        "dice_std", "iou_std", "precision_std", "recall_std",
        "micro_dice", "micro_iou", "n_frames",
    }
    assert set(res) == expected_keys
    assert res["n_frames"] == 3

    dice = np.array([1.0, 4.0 / 6.0, 1.0])
    iou = np.array([1.0, 2.0 / 4.0, 1.0])
    assert res["dice"] == pytest.approx(dice.mean())
    assert res["iou"] == pytest.approx(iou.mean())
    assert res["dice_std"] == pytest.approx(dice.std(ddof=0))
    assert res["iou_std"] == pytest.approx(iou.std(ddof=0))
    # precision: 1, 2/3, 1; recall: 1, 2/3, 1
    assert res["precision"] == pytest.approx((1.0 + 2.0 / 3.0 + 1.0) / 3.0)
    assert res["recall"] == pytest.approx((1.0 + 2.0 / 3.0 + 1.0) / 3.0)
    # micro по суммарным TP=4+2+0=6, FP=1, FN=1
    assert res["micro_dice"] == pytest.approx(12.0 / 14.0)
    assert res["micro_iou"] == pytest.approx(6.0 / 8.0)


def test_evaluate_sequence_all_empty():
    empty = np.zeros((2, 4, 4), dtype=bool)
    res = evaluate_sequence(empty, empty)
    for key in ("dice", "iou", "precision", "recall", "micro_dice", "micro_iou"):
        assert res[key] == pytest.approx(1.0)
    for key in ("dice_std", "iou_std", "precision_std", "recall_std"):
        assert res[key] == pytest.approx(0.0)
    assert res["n_frames"] == 2


def test_evaluate_sequence_single_frame_std_zero():
    mask = np.zeros((4, 4), dtype=bool)
    mask[1, 1:3] = True
    res = evaluate_sequence(mask, mask)
    assert res["n_frames"] == 1
    assert res["dice"] == pytest.approx(1.0)
    for key in ("dice_std", "iou_std", "precision_std", "recall_std"):
        assert res[key] == pytest.approx(0.0)


def test_evaluate_sequence_empty_stack_is_finite():
    empty = np.zeros((0, 4, 4), dtype=bool)
    res = evaluate_sequence(empty, empty)
    assert res["n_frames"] == 0
    for key, value in res.items():
        assert np.isfinite(value)
    for key in ("dice", "iou", "precision", "recall", "micro_dice", "micro_iou"):
        assert res[key] == 0.0


def test_evaluate_sequence_shape_mismatch_raises():
    with pytest.raises(ValueError):
        evaluate_sequence(np.zeros((2, 4, 4), bool), np.zeros((2, 5, 5), bool))
