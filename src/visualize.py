"""Переиспользуемые функции визуализации для Filament Inspector.

Модуль намеренно не зависит от Flask и от остального кода проекта: только
``numpy``, ``PIL`` и ``scipy.ndimage`` (для контуров). Все ``*_png``-функции
принимают двумерные массивы кадра ``(H, W)`` и возвращают готовые PNG-байты,
которые можно отдать в HTTP-ответе или сохранить в файл.

Соглашения:
    * ``original`` — исходный кадр (uint16 / uint8 / float), 2D;
    * ``gt`` — эталонная бинарная маска (0/1, bool или любой массив, где > 0);
    * ``pred`` — бинарная маска предсказания (0/1);
    * ``prob`` — карта вероятностей (uint8 0..255; float 0..1 тоже поддержан).

Быстрый пример::

    from visualize import render_view

    png = render_view(frame, "overlay", gt=mask, pred=pred,
                      contrast_percentiles=(1, 99), gamma=1.0)
"""

from __future__ import annotations

import io
from functools import lru_cache
from typing import Any, Sequence

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

RGB = tuple[int, int, int]

#: Цвета по умолчанию (совпадают с легендой в UI).
DEFAULT_GT_COLOR: RGB = (57, 211, 83)        # зелёный — эталон (GT)
DEFAULT_PRED_COLOR: RGB = (255, 145, 30)     # оранжевый — предсказание
ERROR_BG_COLOR: RGB = (10, 13, 18)           # тёмный фон карты ошибок
ERROR_TP_COLOR: RGB = (46, 204, 113)         # TP — зелёный
ERROR_FP_COLOR: RGB = (255, 77, 79)          # FP — красный
ERROR_FN_COLOR: RGB = (77, 141, 255)         # FN — синий
DARK_BG_COLOR: RGB = (10, 13, 18)

#: Допустимые режимы просмотра (используются в API и в UI).
VIEWS: tuple[str, ...] = ("original", "gt", "pred", "overlay", "error", "prob")

DEFAULT_CONTRAST_PERCENTILES: tuple[float, float] = (1.0, 99.0)
DEFAULT_GAMMA: float = 1.0

# Опорные точки colormap «inferno» (matplotlib), позиция -> RGB (0..255).
_COLORMAP_ANCHORS: dict[str, list[tuple[float, tuple[int, int, int]]]] = {
    "inferno": [
        (0.000, (0, 0, 4)),
        (0.125, (27, 12, 65)),
        (0.250, (74, 12, 107)),
        (0.375, (120, 28, 109)),
        (0.500, (165, 44, 96)),
        (0.625, (207, 68, 70)),
        (0.750, (237, 105, 37)),
        (0.875, (251, 155, 6)),
        (1.000, (252, 255, 164)),
    ],
    "viridis": [
        (0.000, (68, 1, 84)),
        (0.125, (71, 44, 122)),
        (0.250, (59, 81, 139)),
        (0.375, (44, 113, 142)),
        (0.500, (33, 144, 141)),
        (0.625, (39, 173, 129)),
        (0.750, (92, 200, 99)),
        (0.875, (170, 220, 50)),
        (1.000, (253, 231, 37)),
    ],
}

__all__ = [
    "DEFAULT_GT_COLOR",
    "DEFAULT_PRED_COLOR",
    "ERROR_BG_COLOR",
    "ERROR_TP_COLOR",
    "ERROR_FP_COLOR",
    "ERROR_FN_COLOR",
    "DARK_BG_COLOR",
    "VIEWS",
    "DEFAULT_CONTRAST_PERCENTILES",
    "DEFAULT_GAMMA",
    "MissingDataError",
    "as_mask",
    "boundary",
    "error_counts",
    "normalize_gray",
    "to_display_array",
    "to_display_png",
    "apply_colormap",
    "make_mask_png",
    "make_gt_png",
    "make_pred_png",
    "make_overlay",
    "make_error_map",
    "make_probability_png",
    "render_view",
]


class MissingDataError(ValueError):
    """Не хватает данных для выбранного режима визуализации (нет GT/pred/prob)."""


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------

def _as_2d(arr: Any, name: str = "image") -> np.ndarray:
    """Приводит вход к двумерному массиву (H, W), отбрасывая пустые оси."""
    a = np.asarray(arr)
    if a.ndim > 2:
        a = np.squeeze(a)
    if a.ndim != 2:
        raise ValueError(
            f"{name}: ожидается двумерный массив (H, W), получено {np.asarray(arr).shape}"
        )
    return a


def _check_same_shape(reference: np.ndarray, other: np.ndarray, name: str) -> None:
    if other.shape != reference.shape:
        raise ValueError(
            f"{name}: размер {other.shape} не совпадает с изображением {reference.shape}"
        )


def _check_percentiles(contrast_percentiles: Sequence[float]) -> tuple[float, float]:
    try:
        lo_p, hi_p = contrast_percentiles  # type: ignore[misc]
        lo_p, hi_p = float(lo_p), float(hi_p)
    except Exception as exc:  # noqa: BLE001 - хотим понятную ошибку валидации
        raise ValueError(
            "contrast_percentiles: ожидается пара (low, high) в процентах, например (1, 99)"
        ) from exc
    if not (np.isfinite(lo_p) and np.isfinite(hi_p)):
        raise ValueError("contrast_percentiles: значения должны быть конечными числами")
    if lo_p < 0.0 or hi_p > 100.0 or lo_p >= hi_p:
        raise ValueError(
            f"contrast_percentiles: ожидается 0 <= low < high <= 100, получено ({lo_p}, {hi_p})"
        )
    return lo_p, hi_p


def _check_gamma(gamma: float) -> float:
    g = float(gamma)
    if not np.isfinite(g) or g <= 0.0:
        raise ValueError(f"gamma: ожидается положительное число, получено {gamma!r}")
    return g


def _encode_png(arr: np.ndarray, compress_level: int = 3) -> bytes:
    """Кодирует uint8-массив (H, W) или (H, W, 3) в PNG-байты."""
    a = np.ascontiguousarray(arr)
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    img = Image.fromarray(a)
    buf = io.BytesIO()
    # compress_level=3 — заметно быстрее дефолтного 6 при близком размере.
    img.save(buf, format="PNG", compress_level=compress_level)
    return buf.getvalue()


def as_mask(mask: Any, name: str = "mask") -> np.ndarray:
    """Приводит маску к булеву двумерному массиву (значения > 0 — объект)."""
    m = _as_2d(mask, name)
    if m.dtype == np.bool_:
        return m
    return m > 0


# ---------------------------------------------------------------------------
# Оригинальный кадр: контраст по перцентилям + гамма
# ---------------------------------------------------------------------------

def normalize_gray(
    gray: Any,
    contrast_percentiles: Sequence[float] = DEFAULT_CONTRAST_PERCENTILES,
    gamma: float = DEFAULT_GAMMA,
) -> np.ndarray:
    """Нормирует кадр в float32 [0, 1] с линейным растяжением по перцентилям.

    Параметры:
        gray: 2D-массив (uint8 / uint16 / float).
        contrast_percentiles: (low, high) в процентах, 0 <= low < high <= 100.
            Значения ниже low и выше high отсекаются.
        gamma: гамма-коррекция > 0. ``gamma < 1`` осветляет тени,
            ``gamma > 1`` — затемняет; 1.0 — без изменений.
    """
    g = _as_2d(gray, "gray")
    lo_p, hi_p = _check_percentiles(contrast_percentiles)
    gamma = _check_gamma(gamma)

    gf = g.astype(np.float32, copy=False)
    if gf.size == 0:
        return np.zeros(gf.shape, dtype=np.float32)

    lo, hi = np.percentile(gf, [lo_p, hi_p])
    lo, hi = float(lo), float(hi)
    if not (np.isfinite(lo) and np.isfinite(hi)) or (hi - lo) <= 1e-6:
        # Константный кадр (или все значения одинаковые) — ровный тёмный фон.
        norm = np.zeros(gf.shape, dtype=np.float32)
    else:
        norm = (gf - np.float32(lo)) / np.float32(hi - lo)
        np.clip(norm, 0.0, 1.0, out=norm)
    if gamma != 1.0:
        norm = np.power(norm, np.float32(gamma)).astype(np.float32, copy=False)
    return norm


def to_display_array(
    gray: Any,
    contrast_percentiles: Sequence[float] = DEFAULT_CONTRAST_PERCENTILES,
    gamma: float = DEFAULT_GAMMA,
) -> np.ndarray:
    """Возвращает uint8-массив (H, W) для отображения исходного кадра."""
    norm = normalize_gray(gray, contrast_percentiles, gamma)
    return np.rint(norm * 255.0).astype(np.uint8)


def to_display_png(
    gray: Any,
    contrast_percentiles: Sequence[float] = DEFAULT_CONTRAST_PERCENTILES,
    gamma: float = DEFAULT_GAMMA,
) -> bytes:
    """PNG-байты исходного кадра (grayscale) с контрастом по перцентилям."""
    return _encode_png(to_display_array(gray, contrast_percentiles, gamma))


# ---------------------------------------------------------------------------
# Контуры и бинарные маски
# ---------------------------------------------------------------------------

def boundary(mask: Any, thickness: int = 1) -> np.ndarray:
    """Внутренняя граница бинарной маски (bool, H×W).

    ``thickness`` — толщина контура в пикселях (внутренняя эрозия на столько
    итераций). Для маски из одних нулей возвращает массив из False.
    """
    m = as_mask(mask)
    t = int(max(1, thickness))
    if not m.any():
        return np.zeros(m.shape, dtype=bool)
    structure = np.ones((3, 3), dtype=bool)
    eroded = ndi.binary_erosion(m, structure=structure, iterations=t, border_value=0)
    return m & ~eroded


def make_mask_png(
    mask: Any,
    color: RGB = DEFAULT_GT_COLOR,
    background: RGB = DARK_BG_COLOR,
) -> bytes:
    """PNG-байты бинарной маски: цветные пиксели объекта на тёмном фоне."""
    m = as_mask(mask)
    rgb = np.empty((m.shape[0], m.shape[1], 3), dtype=np.uint8)
    rgb[:, :] = np.asarray(background, dtype=np.uint8)
    rgb[m] = np.asarray(color, dtype=np.uint8)
    return _encode_png(rgb)


def make_gt_png(mask: Any) -> bytes:
    """PNG-байты эталонной маски (GT) — зелёная на тёмном фоне."""
    return make_mask_png(mask, DEFAULT_GT_COLOR)


def make_pred_png(mask: Any) -> bytes:
    """PNG-байты маски предсказания — оранжевая на тёмном фоне."""
    return make_mask_png(mask, DEFAULT_PRED_COLOR)


# ---------------------------------------------------------------------------
# Наложение контуров на оригинал
# ---------------------------------------------------------------------------

def make_overlay(
    original: Any,
    gt: Any | None = None,
    pred: Any | None = None,
    contrast_percentiles: Sequence[float] = DEFAULT_CONTRAST_PERCENTILES,
    gamma: float = DEFAULT_GAMMA,
    gt_color: RGB = DEFAULT_GT_COLOR,
    pred_color: RGB = DEFAULT_PRED_COLOR,
    gt_thickness: int = 2,
    pred_thickness: int = 1,
) -> bytes:
    """Наложение: оригинал (с контрастом) + контуры GT (зелёный) и pred (оранжевый).

    Контур GT рисуется чуть толще (2 px), контур предсказания — 1 px поверх
    него: там, где маски совпадают, видна оранжевая линия с зелёной окантовкой;
    GT-only участки остаются зелёными, pred-only — тонкими оранжевыми.
    Допускается передать только ``gt`` или только ``pred``; если нет ни того,
    ни другого — поднимается :class:`MissingDataError`.
    """
    if gt is None and pred is None:
        raise MissingDataError("Наложение недоступно: нет ни эталона (GT), ни предсказания.")

    base = to_display_array(original, contrast_percentiles, gamma)
    rgb = np.repeat(base[:, :, None], 3, axis=2)

    if gt is not None:
        g = as_mask(gt, "gt")
        _check_same_shape(base, g, "gt")
        rgb[boundary(g, gt_thickness)] = np.asarray(gt_color, dtype=np.uint8)
    if pred is not None:
        p = as_mask(pred, "pred")
        _check_same_shape(base, p, "pred")
        rgb[boundary(p, pred_thickness)] = np.asarray(pred_color, dtype=np.uint8)
    return _encode_png(rgb)


# ---------------------------------------------------------------------------
# Карта ошибок: TP / FP / FN
# ---------------------------------------------------------------------------

def error_counts(pred: Any, gt: Any) -> dict[str, int]:
    """Число пикселей TP / FP / FN для пары масок (pred, gt)."""
    p = as_mask(pred, "pred")
    g = as_mask(gt, "gt")
    _check_same_shape(g, p, "pred")
    return {
        "tp": int(np.count_nonzero(p & g)),
        "fp": int(np.count_nonzero(p & ~g)),
        "fn": int(np.count_nonzero(~p & g)),
    }


def make_error_map(
    pred: Any,
    gt: Any,
    tp_color: RGB = ERROR_TP_COLOR,
    fp_color: RGB = ERROR_FP_COLOR,
    fn_color: RGB = ERROR_FN_COLOR,
    bg_color: RGB = ERROR_BG_COLOR,
) -> bytes:
    """PNG-байты карты ошибок на тёмном фоне.

    * TP (pred и gt) — зелёный;
    * FP (pred без gt) — красный;
    * FN (gt без pred) — синий;
    * фон (TN) — тёмный.
    """
    p = as_mask(pred, "pred")
    g = as_mask(gt, "gt")
    _check_same_shape(g, p, "pred")
    rgb = np.empty((g.shape[0], g.shape[1], 3), dtype=np.uint8)
    rgb[:, :] = np.asarray(bg_color, dtype=np.uint8)
    rgb[p & g] = np.asarray(tp_color, dtype=np.uint8)
    rgb[p & ~g] = np.asarray(fp_color, dtype=np.uint8)
    rgb[~p & g] = np.asarray(fn_color, dtype=np.uint8)
    return _encode_png(rgb)


# ---------------------------------------------------------------------------
# Карта вероятностей: colormap
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _colormap_lut(name: str = "inferno") -> np.ndarray:
    """LUT 256×3 (uint8) для именованного colormap."""
    anchors = _COLORMAP_ANCHORS.get(name)
    if anchors is None:
        raise ValueError(
            f"Неизвестный colormap: {name!r}. Доступные: {', '.join(sorted(_COLORMAP_ANCHORS))}"
        )
    pos = np.array([p for p, _ in anchors], dtype=np.float32)
    cols = np.array([c for _, c in anchors], dtype=np.float32)
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.empty((256, 3), dtype=np.uint8)
    for ch in range(3):
        lut[:, ch] = np.clip(np.rint(np.interp(x, pos, cols[:, ch])), 0, 255).astype(np.uint8)
    lut.setflags(write=False)
    return lut


def apply_colormap(values: Any, name: str = "inferno") -> np.ndarray:
    """Применяет colormap к значениям 0..255; возвращает RGB uint8 (H, W, 3)."""
    v = _as_2d(values, "values").astype(np.float32, copy=False)
    idx = np.clip(np.rint(v), 0, 255).astype(np.uint8)
    return _colormap_lut(name)[idx]


def make_probability_png(prob: Any, colormap: str = "inferno") -> bytes:
    """PNG-байты карты вероятностей в цвете (colormap, по умолчанию inferno).

    Основной формат — uint8 0..255. Для float: значения в [0, 1] трактуются
    как вероятность и масштабируются на 255; для целых > 255 — линейно
    нормируются по 65535 (или по максимуму).
    """
    raw = _as_2d(prob, "prob")
    if raw.size == 0:
        raise ValueError("prob: пустой массив")

    if np.issubdtype(raw.dtype, np.floating):
        pf = raw.astype(np.float32, copy=False)
        finite = pf[np.isfinite(pf)]
        vmax = float(finite.max()) if finite.size else 0.0
        if vmax <= 1.0 + 1e-6:
            pf = pf * 255.0
        elif vmax > 255.0:
            pf = pf * (255.0 / vmax)
        p8 = np.clip(np.nan_to_num(pf, nan=0.0), 0.0, 255.0)
        p8 = np.rint(p8).astype(np.uint8)
    else:
        pi = raw.astype(np.int64)
        vmax = int(pi.max())
        if vmax > 255:
            scale = 255.0 / (65535.0 if vmax <= 65535 else float(vmax))
            p8 = np.clip(np.rint(pi.astype(np.float32) * scale), 0, 255).astype(np.uint8)
        else:
            p8 = np.clip(pi, 0, 255).astype(np.uint8)

    rgb = _colormap_lut(colormap)[p8]
    return _encode_png(rgb)


# ---------------------------------------------------------------------------
# Единая точка входа для UI/API
# ---------------------------------------------------------------------------

def render_view(
    frame: Any,
    view: str = "overlay",
    *,
    gt: Any | None = None,
    pred: Any | None = None,
    prob: Any | None = None,
    contrast_percentiles: Sequence[float] = DEFAULT_CONTRAST_PERCENTILES,
    gamma: float = DEFAULT_GAMMA,
) -> bytes:
    """Рендерит выбранный режим просмотра и возвращает PNG-байты.

    Режимы (``view``): ``original``, ``gt``, ``pred``, ``overlay``, ``error``,
    ``prob``. Если для режима не хватает данных, поднимается
    :class:`MissingDataError` с понятным русским сообщением.
    """
    if view not in VIEWS:
        raise ValueError(
            f"Неизвестный режим просмотра: {view!r}. Допустимые: {', '.join(VIEWS)}"
        )

    if view == "original":
        return to_display_png(frame, contrast_percentiles, gamma)

    if view == "gt":
        if gt is None:
            raise MissingDataError("Эталон (GT) недоступен для этой последовательности.")
        return make_gt_png(gt)

    if view == "pred":
        if pred is None:
            raise MissingDataError("Предсказание отсутствует для этой последовательности.")
        return make_pred_png(pred)

    if view == "overlay":
        return make_overlay(
            frame,
            gt=gt,
            pred=pred,
            contrast_percentiles=contrast_percentiles,
            gamma=gamma,
        )

    if view == "error":
        if gt is None and pred is None:
            raise MissingDataError("Карта ошибок недоступна: нет ни эталона (GT), ни предсказания.")
        if gt is None:
            raise MissingDataError("Карта ошибок недоступна: нет эталона (GT).")
        if pred is None:
            raise MissingDataError("Карта ошибок недоступна: нет предсказания.")
        return make_error_map(pred, gt)

    # view == "prob"
    if prob is None:
        raise MissingDataError("Карта вероятностей отсутствует для этой последовательности.")
    return make_probability_png(prob)
