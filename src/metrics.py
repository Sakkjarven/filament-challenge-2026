"""Метрики бинарной сегментации филаментов (трек A).

Все функции принимают bool-массивы или числовые массивы 0/1 любой формы и
возвращают только конечные значения (без NaN/inf).

Соглашения для пустых масок:

* ``pred`` и ``gt`` пусты -> ``dice = iou = precision = recall = 1.0``;
* ``gt`` пуст, а ``pred`` нет -> все метрики ``0.0``;
* ``pred`` пуст, а ``gt`` нет -> все метрики ``0.0``.

Формулы (TP, FP, FN — количества пикселей):

* ``dice = 2*TP / (2*TP + FP + FN)``;
* ``iou = TP / (TP + FP + FN)``;
* ``precision = TP / (TP + FP)`` (0.0, если знаменатель 0);
* ``recall = TP / (TP + FN)`` (0.0, если знаменатель 0).
"""

from __future__ import annotations

from typing import Dict, Union

import numpy as np
from numpy.typing import ArrayLike

__all__ = [
    "confusion_counts",
    "binary_metrics",
    "per_frame_metrics",
    "evaluate_sequence",
]

_METRIC_KEYS = ("dice", "iou", "precision", "recall")


def _to_bool_mask(mask: ArrayLike, name: str = "mask") -> np.ndarray:
    """Приводит bool/0-1 массив к bool, не копируя bool-массив."""
    arr = np.asarray(mask)
    if arr.dtype == np.bool_:
        return arr
    if not np.issubdtype(arr.dtype, np.number):
        raise TypeError(
            f"{name}: ожидается bool или числовой массив 0/1, получено {arr.dtype}"
        )
    return arr != 0


def _check_same_shape(pred: np.ndarray, gt: np.ndarray) -> None:
    if pred.shape != gt.shape:
        raise ValueError(
            f"Формы pred и gt не совпадают: pred {pred.shape}, gt {gt.shape}"
        )


def confusion_counts(pred: ArrayLike, gt: ArrayLike) -> Dict[str, int]:
    """Считает TP, FP, FN, TN для бинарных масок.

    Parameters
    ----------
    pred : array_like
        Предсказанная маска (bool или 0/1) произвольной формы.
    gt : array_like
        Эталонная маска той же формы.

    Returns
    -------
    dict
        Словарь с ключами ``tp``, ``fp``, ``fn``, ``tn`` (Python ``int``).
    """
    p = _to_bool_mask(pred, "pred")
    g = _to_bool_mask(gt, "gt")
    _check_same_shape(p, g)
    tp = int(np.count_nonzero(p & g))
    fp = int(np.count_nonzero(p & ~g))
    fn = int(np.count_nonzero(~p & g))
    tn = int(np.count_nonzero(~p & ~g))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def binary_metrics(pred: ArrayLike, gt: ArrayLike) -> Dict[str, Union[float, int]]:
    """Метрики Dice, IoU, Precision, Recall для одной пары масок.

    Parameters
    ----------
    pred : array_like
        Предсказанная маска (bool или 0/1) любой формы.
    gt : array_like
        Эталонная маска той же формы.

    Returns
    -------
    dict
        Ключи ``dice``, ``iou``, ``precision``, ``recall`` (``float``) и
        ``tp``, ``fp``, ``fn`` (``int``). Для пустых масок см. соглашения в
        docstring модуля; NaN/inf не возвращаются.
    """
    counts = confusion_counts(pred, gt)
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]

    if tp + fp + fn == 0:
        # Обе маски пусты — считаем сегментацию идеальной по соглашению.
        dice = iou = precision = recall = 1.0
    else:
        dice = 2.0 * tp / (2.0 * tp + fp + fn)
        iou = tp / (tp + fp + fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def per_frame_metrics(pred_stack: ArrayLike, gt_stack: ArrayLike) -> Dict[str, np.ndarray]:
    """Попиксельные метрики по каждому кадру последовательности.

    Parameters
    ----------
    pred_stack : array_like
        Массив формы ``(T, H, W)`` или ``(H, W)`` (bool или 0/1).
    gt_stack : array_like
        Эталонный массив той же формы.

    Returns
    -------
    dict of np.ndarray
        Словарь ``dice``, ``iou``, ``precision``, ``recall`` — массивы
        ``float64`` длины ``T`` (для входа ``(H, W)`` — длины 1).
    """
    p = _to_bool_mask(pred_stack, "pred_stack")
    g = _to_bool_mask(gt_stack, "gt_stack")
    _check_same_shape(p, g)

    if p.ndim == 2:
        p = p[np.newaxis]
        g = g[np.newaxis]
    elif p.ndim != 3:
        raise ValueError(
            "Ожидается массив формы (T, H, W) или (H, W), "
            f"получено измерений: {p.ndim} (форма {p.shape})"
        )

    n_frames = p.shape[0]
    out = {key: np.empty(n_frames, dtype=np.float64) for key in _METRIC_KEYS}
    for t in range(n_frames):
        frame_metrics = binary_metrics(p[t], g[t])
        for key in _METRIC_KEYS:
            out[key][t] = frame_metrics[key]
    return out


def evaluate_sequence(pred_stack: ArrayLike, gt_stack: ArrayLike) -> Dict[str, Union[float, int]]:
    """Агрегирует метрики по последовательности кадров.

    Средние и стандартные отклонения (``ddof=0``) считаются по кадрам.
    Micro-метрики (``micro_dice``, ``micro_iou``) считаются по суммарным
    TP/FP/FN всех кадров; если во всех кадрах обе маски пусты, они равны 1.0.

    Parameters
    ----------
    pred_stack : array_like
        Массив формы ``(T, H, W)`` или ``(H, W)`` (bool или 0/1).
    gt_stack : array_like
        Эталонный массив той же формы.

    Returns
    -------
    dict
        Ключи: ``dice``, ``iou``, ``precision``, ``recall``,
        ``dice_std``, ``iou_std``, ``precision_std``, ``recall_std``,
        ``micro_dice``, ``micro_iou``, ``n_frames``. Все значения конечны;
        для пустой последовательности (T=0) метрики равны 0.0.
    """
    p = _to_bool_mask(pred_stack, "pred_stack")
    g = _to_bool_mask(gt_stack, "gt_stack")
    _check_same_shape(p, g)

    frames = per_frame_metrics(p, g)
    n_frames = int(frames["dice"].shape[0])

    result: Dict[str, Union[float, int]] = {}
    for key in _METRIC_KEYS:
        values = frames[key]
        result[key] = float(values.mean()) if n_frames > 0 else 0.0
    for key in _METRIC_KEYS:
        values = frames[key]
        result[f"{key}_std"] = float(values.std(ddof=0)) if n_frames > 0 else 0.0

    if n_frames > 0:
        tp = int(np.count_nonzero(p & g))
        fp = int(np.count_nonzero(p & ~g))
        fn = int(np.count_nonzero(~p & g))
        den_dice = 2 * tp + fp + fn
        den_iou = tp + fp + fn
        result["micro_dice"] = 1.0 if den_dice == 0 else float(2.0 * tp / den_dice)
        result["micro_iou"] = 1.0 if den_iou == 0 else float(tp / den_iou)
    else:
        result["micro_dice"] = 0.0
        result["micro_iou"] = 0.0
    result["n_frames"] = n_frames
    return result
