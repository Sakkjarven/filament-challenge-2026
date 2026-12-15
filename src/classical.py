"""Классическая (без обучения) сегментация филаментов (трек A).

Конвейер обработки одного кадра:

1. оценка и вычитание фона (:func:`estimate_background`);
2. шумоподавление гауссовым фильтром (``denoise_sigma``);
3. ridge-фильтр для выделения тонких ярких линий (:func:`ridge_response`);
4. порог + опциональный гистерезис (:func:`threshold_map`);
5. морфологическая постобработка (:func:`postprocess`).

Любой шаг можно отключить через конфиг (``background_method=None``,
``denoise_sigma=0``, ``ridge_method=None``, ``hysteresis_low_ratio=None``,
``closing_radius=0``, ``fill_holes=False``, ``min_object_size=0``).

Все параметры собраны в :data:`DEFAULT_CONFIG`; пользовательский конфиг —
частичный словарь, который накладывается на значения по умолчанию.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import numpy as np
from scipy import ndimage as ndi
from skimage import feature, filters, morphology, transform

__all__ = [
    "DEFAULT_CONFIG",
    "estimate_background",
    "ridge_response",
    "threshold_map",
    "postprocess",
    "segment_frame",
    "segment_stack",
]

#: Конфигурация классического алгоритма по умолчанию.
#:
#: * ``background_method`` — ``"gaussian"`` (``background_sigma``),
#:   ``"opening"`` (квадрат, ``background_radius``), ``"rolling"``
#:   (диск, ``background_radius``) или ``None``;
#: * ``denoise_sigma`` — сигма гауссова сглаживания после вычитания фона
#:   (``0`` — отключить);
#: * ``ridge_method`` — ``"frangi"``, ``"sato"``, ``"meijering"``,
#:   ``"hessian"`` или ``None`` (без ridge-фильтра);
#: * ``ridge_sigmas`` — масштабы ridge-фильтра в пикселях (по умолчанию
#:   ``[2.0]`` — под PSF/ширину филаментов набора; для мультимасштабного
#:   варианта задайте, например, ``[1.0, 2.0, 3.0]``);
#: * ``ridge_black_ridges`` — ``False`` для ярких филаментов на тёмном фоне;
#: * ``normalize_response`` — нормировать отклик в ``[0, 1]`` перед порогом;
#: * ``threshold_method`` — ``"yen"``, ``"otsu"``, ``"triangle"``, ``"li"``,
#:   ``"fixed"`` или ``"sigma"`` (по умолчанию ``"yen"``: устойчив к разреженному
#:   яркому отклику филаментов на тёмном фоне);
#: * ``threshold_scale`` — множитель порога (для ``"sigma"`` — коэффициент k
#:   в ``mean + k * std``);
#: * ``threshold_fixed_value`` — абсолютный порог для ``"fixed"``;
#: * ``hysteresis_low_ratio`` — нижний порог = ``high * ratio``
#:   (``None`` или ``0`` — без гистерезиса);
#: * ``closing_radius`` — радиус диска для ``binary_closing`` (``0`` — выкл.);
#: * ``fill_holes`` — заполнять ли внутренние дыры;
#: * ``min_object_size`` — удалять объекты площадью меньше порога
#:   (``0`` — выкл.).
DEFAULT_CONFIG: Dict[str, Any] = {
    "background_method": "gaussian",
    "background_sigma": 25.0,
    "background_radius": 25,
    "denoise_sigma": 1.0,
    "ridge_method": "frangi",
    "ridge_sigmas": [2.0],
    "ridge_black_ridges": False,
    "normalize_response": True,
    "threshold_method": "yen",
    "threshold_scale": 1.0,
    "threshold_fixed_value": None,
    "hysteresis_low_ratio": 0.5,
    "closing_radius": 1,
    "fill_holes": True,
    "min_object_size": 20,
}

_BACKGROUND_METHODS = ("gaussian", "opening", "rolling")
_RIDGE_METHODS = ("frangi", "sato", "meijering", "hessian")
_THRESHOLD_METHODS = ("otsu", "triangle", "yen", "li", "fixed", "sigma")
_THRESHOLD_FUNCS = {
    "otsu": filters.threshold_otsu,
    "triangle": filters.threshold_triangle,
    "yen": filters.threshold_yen,
    "li": filters.threshold_li,
}


def _resolve_config(cfg: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Накладывает частичный конфиг на DEFAULT_CONFIG, проверяя ключи."""
    resolved = dict(DEFAULT_CONFIG)
    if cfg:
        unknown = sorted(set(cfg) - set(DEFAULT_CONFIG))
        if unknown:
            raise ValueError(
                f"Неизвестные ключи конфига: {unknown}. "
                f"Допустимые ключи: {sorted(DEFAULT_CONFIG)}"
            )
        resolved.update(cfg)
    return resolved


def _as_image2d(image: Any, name: str = "image") -> np.ndarray:
    """Приводит кадр к float32 (H, W) и заменяет нечисловые значения нулями."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(
            f"{name}: ожидается двумерный кадр (H, W), получена форма {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def _positive_float(value: Any, name: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}: ожидается число, получено {value!r}") from exc
    if not np.isfinite(out) or out <= 0:
        raise ValueError(f"{name}: должно быть конечным числом > 0, получено {value!r}")
    return out


def _rolling_background(image: np.ndarray, radius: float) -> np.ndarray:
    """Фон как grey_opening диском (rolling-ball-подобно).

    Для больших радиусов (>= 8 px) открытие считается на изображении,
    уменьшенном в 4 раза блочным минимумом, и результат поднимается обратно
    билинейной интерполяцией. Это ускоряет шаг в ~100 раз при средней ошибке
    фона меньше единицы интенсивности; для малых радиусов и маленьких кадров
    используется точное полноразмерное открытие.
    """
    r = max(1, int(round(radius)))
    h, w = image.shape
    factor = 4 if (r >= 8 and min(h, w) >= 64) else 1
    if factor == 1:
        return ndi.grey_opening(image, footprint=morphology.disk(r), mode="reflect")

    h2, w2 = h // factor, w // factor
    blocks = image[: h2 * factor, : w2 * factor].reshape(h2, factor, w2, factor)
    small = blocks.min(axis=(1, 3))
    r2 = max(1, int(round(r / factor)))
    opened = ndi.grey_opening(small, footprint=morphology.disk(r2), mode="reflect")
    bg = transform.resize(
        opened, (h, w), order=1, preserve_range=True, anti_aliasing=False
    )
    return np.asarray(bg, dtype=np.float32)


def estimate_background(image: Any, method: str = "gaussian", radius: float = 25) -> np.ndarray:
    """Оценивает фон кадра (гладкую подложку без филаментов).

    Parameters
    ----------
    image : array_like
        Кадр (H, W), uint16 или float.
    method : {"gaussian", "opening", "rolling"}
        * ``"gaussian"`` — ``gaussian_filter`` с сигмой ``radius`` (``radius``
          интерпретируется как sigma; ``truncate=2.5`` для скорости);
        * ``"opening"`` — ``grey_opening`` квадратом размера ``2*r+1``;
        * ``"rolling"`` — ``grey_opening`` диском радиуса ``r`` (rolling-ball
          подобное; для больших ``r`` ускоряется через downsampling).
    radius : float
        Сигма (для ``"gaussian"``) или радиус в пикселях (для ``"opening"`` и
        ``"rolling"``). Должен быть > 0.

    Returns
    -------
    np.ndarray
        ``float32`` массив формы ``(H, W)``, значения ``>= 0``.
    """
    img = _as_image2d(image, "image")
    if method is None:
        raise ValueError(
            f"method не может быть None; допустимые методы: {_BACKGROUND_METHODS}"
        )
    method_key = str(method).strip().lower()
    if method_key not in _BACKGROUND_METHODS:
        raise ValueError(
            f"Неизвестный метод оценки фона: {method!r}. "
            f"Допустимые методы: {_BACKGROUND_METHODS}"
        )
    radius_f = _positive_float(radius, "radius")

    if img.size == 0:
        return np.zeros(img.shape, dtype=np.float32)

    if method_key == "gaussian":
        bg = ndi.gaussian_filter(img, sigma=radius_f, mode="reflect", truncate=2.5)
    elif method_key == "opening":
        r = max(1, int(round(radius_f)))
        size = 2 * r + 1
        bg = ndi.grey_opening(img, size=(size, size), mode="reflect")
    else:  # "rolling"
        bg = _rolling_background(img, radius_f)

    bg = np.asarray(bg, dtype=np.float32)
    return np.clip(bg, 0.0, None).astype(np.float32, copy=False)


def _hessian_ridge(image: np.ndarray, sigmas: list[float], black_ridges: bool) -> np.ndarray:
    """Ridge-отклик по собственным значениям матрицы Гессе (максимум по сигмам).

    Для ярких линий (``black_ridges=False``) берётся ``max(-lambda_min, 0)``,
    где ``lambda_min`` — наименьшее собственное значение Гессе (сильно
    отрицательное поперёк яркого гребня). Для тёмных линий —
    ``max(lambda_max, 0)``.
    """
    response = np.zeros(image.shape, dtype=np.float32)
    for sigma in sigmas:
        hessian = feature.hessian_matrix(
            image,
            sigma=sigma,
            mode="reflect",
            cval=0.0,
            order="rc",
            use_gaussian_derivatives=True,
        )
        eigvals = np.asarray(feature.hessian_matrix_eigvals(hessian), dtype=np.float32)
        if black_ridges:
            current = np.maximum(eigvals.max(axis=0), 0.0)
        else:
            current = np.maximum(-eigvals.min(axis=0), 0.0)
        np.maximum(response, current, out=response)
    return response


def ridge_response(image: Any, cfg: Optional[Mapping[str, Any]] = None) -> np.ndarray:
    """Ridge-отклик изображения (выделение тонких линий/филаментов).

    Ожидает предобработанное изображение (после вычитания фона и
    шумоподавления) — именно так его вызывает :func:`segment_frame`.

    Отклик по сигмам ``ridge_sigmas`` агрегируется **максимумом**:
    ``frangi``/``sato``/``meijering`` из scikit-image делают это внутри себя,
    для ``hessian`` максимум берётся явно по собственным значениям Гессе.
    При ``ridge_method=None`` возвращается само изображение (обрезанное
    снизу нулём). Если ``normalize_response=True``, результат делится на
    максимум и лежит в ``[0, 1]`` — тогда ``threshold_fixed_value`` имеет
    понятный относительный смысл.

    Parameters
    ----------
    image : array_like
        Кадр (H, W), uint16 или float.
    cfg : Mapping | None
        Частичный конфиг (см. :data:`DEFAULT_CONFIG`).

    Returns
    -------
    np.ndarray
        ``float32`` массив формы ``(H, W)``, значения ``>= 0``, без NaN/inf.
    """
    resolved = _resolve_config(cfg)
    img = _as_image2d(image, "image")
    method = resolved["ridge_method"]

    if method is None:
        response = np.clip(img, 0.0, None).astype(np.float32, copy=True)
    else:
        if not isinstance(method, str) or method.strip().lower() not in _RIDGE_METHODS:
            raise ValueError(
                f"Неизвестный ridge_method: {method!r}. "
                f"Допустимые значения: {_RIDGE_METHODS} или None"
            )
        method_key = method.strip().lower()

        raw_sigmas = resolved["ridge_sigmas"]
        if np.isscalar(raw_sigmas):
            raw_sigmas = [raw_sigmas]
        try:
            sigmas = [_positive_float(s, "ridge_sigmas") for s in raw_sigmas]
        except TypeError as exc:
            raise ValueError("ridge_sigmas: ожидается последовательность чисел") from exc
        if not sigmas:
            raise ValueError("ridge_sigmas: список сигм не может быть пустым")

        black_ridges = bool(resolved["ridge_black_ridges"])

        if img.size == 0:
            response = np.zeros(img.shape, dtype=np.float32)
        elif float(img.min()) == float(img.max()):
            # Константный кадр: контраста нет, отклик тождественно нулевой.
            response = np.zeros(img.shape, dtype=np.float32)
        elif method_key == "hessian":
            response = _hessian_ridge(img, sigmas, black_ridges)
        else:
            func = {
                "frangi": filters.frangi,
                "sato": filters.sato,
                "meijering": filters.meijering,
            }[method_key]
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                response = func(
                    img,
                    sigmas=tuple(sigmas),
                    black_ridges=black_ridges,
                    mode="reflect",
                )
            response = np.asarray(response, dtype=np.float32)

    response = np.nan_to_num(response, nan=0.0, posinf=0.0, neginf=0.0)
    response = np.clip(response, 0.0, None).astype(np.float32, copy=False)

    if resolved["normalize_response"]:
        max_value = float(response.max()) if response.size else 0.0
        if max_value > 0.0:
            response = (response / np.float32(max_value)).astype(np.float32, copy=False)
    return response


def threshold_map(response: Any, cfg: Optional[Mapping[str, Any]] = None) -> np.ndarray:
    """Бинаризует карту отклика порогом (и опционально гистерезисом).

    Методы порога (``threshold_method``):

    * ``"otsu"``, ``"triangle"``, ``"yen"``, ``"li"`` — соответствующий
      автоматический порог scikit-image, умноженный на ``threshold_scale``;
    * ``"fixed"`` — ``response > threshold_fixed_value`` (``threshold_scale``
      не применяется);
    * ``"sigma"`` — ``mean + threshold_scale * std`` по всему кадру.

    Для пустого или константного отклика автоматические методы возвращают
    пустую маску (без исключений и предупреждений). Если
    ``hysteresis_low_ratio`` задан и больше 0, то после основного порога
    ``high`` применяется :func:`skimage.filters.apply_hysteresis_threshold` с
    ``low = high * hysteresis_low_ratio`` (гистерезис пропускается, если
    ``high <= 0``).

    Parameters
    ----------
    response : array_like
        Карта отклика (обычно ``float32``, значения ``>= 0``).
    cfg : Mapping | None
        Частичный конфиг (см. :data:`DEFAULT_CONFIG`).

    Returns
    -------
    np.ndarray
        Bool-маска формы ``response.shape``.
    """
    resolved = _resolve_config(cfg)
    resp = np.asarray(response, dtype=np.float32)
    if not np.all(np.isfinite(resp)):
        resp = np.nan_to_num(resp, nan=0.0, posinf=0.0, neginf=0.0)

    if resp.size == 0:
        return np.zeros(resp.shape, dtype=bool)

    method = resolved["threshold_method"]
    if not isinstance(method, str) or method.strip().lower() not in _THRESHOLD_METHODS:
        raise ValueError(
            f"Неизвестный threshold_method: {method!r}. "
            f"Допустимые значения: {_THRESHOLD_METHODS}"
        )
    method_key = method.strip().lower()

    scale = _positive_float(resolved["threshold_scale"], "threshold_scale")

    if method_key == "fixed":
        fixed_value = resolved["threshold_fixed_value"]
        if fixed_value is None:
            raise ValueError(
                "threshold_method='fixed' требует задания threshold_fixed_value"
            )
        try:
            threshold = float(fixed_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"threshold_fixed_value: ожидается число, получено {fixed_value!r}"
            ) from exc
        if not np.isfinite(threshold):
            raise ValueError("threshold_fixed_value должно быть конечным числом")
        mask = resp > threshold
    elif method_key == "sigma":
        threshold = float(resp.mean() + scale * resp.std())
        if not np.isfinite(threshold):
            return np.zeros(resp.shape, dtype=bool)
        mask = resp > threshold
    else:
        # Автоматические пороги требуют ненулевого разброса значений.
        if float(resp.min()) == float(resp.max()):
            return np.zeros(resp.shape, dtype=bool)
        func = _THRESHOLD_FUNCS[method_key]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            raw_threshold = float(func(resp))
        threshold = raw_threshold * scale
        if not np.isfinite(threshold):
            return np.zeros(resp.shape, dtype=bool)
        mask = resp > threshold

    ratio_raw = resolved["hysteresis_low_ratio"]
    if ratio_raw is not None:
        try:
            ratio = float(ratio_raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"hysteresis_low_ratio: ожидается число или None, получено {ratio_raw!r}"
            ) from exc
        if not np.isfinite(ratio) or ratio < 0.0 or ratio > 1.0:
            raise ValueError(
                f"hysteresis_low_ratio должен быть в [0, 1] или None, получено {ratio_raw!r}"
            )
        if ratio > 0.0 and threshold > 0.0 and ratio < 1.0:
            low = threshold * ratio
            mask = filters.apply_hysteresis_threshold(resp, low=low, high=threshold)

    return np.asarray(mask, dtype=bool)


def postprocess(mask: Any, cfg: Optional[Mapping[str, Any]] = None) -> np.ndarray:
    """Морфологическая постобработка бинарной маски.

    Порядок операций: ``binary_closing`` диском радиуса ``closing_radius``
    (с edge-паддингом, чтобы не обрезать объекты на границе кадра) ->
    заполнение дыр (``fill_holes``) -> удаление связных компонент площадью
    меньше ``min_object_size`` (8-связность, объекты площадью ровно
    ``min_object_size`` сохраняются).

    Parameters
    ----------
    mask : array_like
        Бинарная маска (H, W), bool или 0/1.
    cfg : Mapping | None
        Частичный конфиг (см. :data:`DEFAULT_CONFIG`).

    Returns
    -------
    np.ndarray
        Bool-маска формы ``mask.shape``.
    """
    resolved = _resolve_config(cfg)
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2:
        raise ValueError(f"postprocess: ожидается маска (H, W), получена форма {m.shape}")
    if m.size == 0 or not m.any():
        return np.zeros(m.shape, dtype=bool)

    closing_radius_raw = resolved["closing_radius"]
    try:
        closing_radius = float(closing_radius_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"closing_radius: ожидается число >= 0, получено {closing_radius_raw!r}"
        ) from exc
    if not np.isfinite(closing_radius) or closing_radius < 0:
        raise ValueError(
            f"closing_radius должен быть >= 0, получено {closing_radius_raw!r}"
        )
    if closing_radius > 0:
        r = int(round(closing_radius))
        if r > 0:
            selem = morphology.disk(r)
            padded = np.pad(m, r, mode="edge")
            padded = ndi.binary_closing(padded, structure=selem)
            m = padded[r:-r, r:-r]

    if bool(resolved["fill_holes"]):
        m = ndi.binary_fill_holes(m)

    min_size_raw = resolved["min_object_size"]
    try:
        min_size_f = float(min_size_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"min_object_size: ожидается целое число >= 0, получено {min_size_raw!r}"
        ) from exc
    if not np.isfinite(min_size_f) or min_size_f < 0:
        raise ValueError(
            f"min_object_size должен быть >= 0, получено {min_size_raw!r}"
        )
    min_size = int(min_size_f)
    if min_size > 1 and m.any():
        structure = ndi.generate_binary_structure(2, 2)  # 8-связность
        labels, n_labels = ndi.label(m, structure=structure)
        if n_labels > 0:
            sizes = np.bincount(labels.ravel())
            keep = sizes >= min_size
            keep[0] = False
            m = keep[labels]

    return np.asarray(m, dtype=bool)


def segment_frame(image: Any, cfg: Optional[Mapping[str, Any]] = None) -> np.ndarray:
    """Сегментирует один кадр классическим конвейером.

    Parameters
    ----------
    image : array_like
        Кадр (H, W), uint16 или float.
    cfg : Mapping | None
        Частичный конфиг (см. :data:`DEFAULT_CONFIG`).

    Returns
    -------
    np.ndarray
        Bool-маска филаментов формы ``(H, W)``.
    """
    resolved = _resolve_config(cfg)
    img = _as_image2d(image, "image")
    if img.size == 0:
        return np.zeros(img.shape, dtype=bool)

    # 1. Оценка и вычитание фона.
    background_method = resolved["background_method"]
    if background_method is not None:
        method_key = str(background_method).strip().lower()
        if method_key == "gaussian":
            bg = estimate_background(
                img, method="gaussian", radius=resolved["background_sigma"]
            )
        else:
            bg = estimate_background(
                img, method=method_key, radius=resolved["background_radius"]
            )
        signal = np.clip(img - bg, 0.0, None)
    else:
        signal = np.clip(img, 0.0, None)

    # 2. Шумоподавление.
    denoise_sigma_raw = resolved["denoise_sigma"]
    try:
        denoise_sigma = float(denoise_sigma_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"denoise_sigma: ожидается число >= 0, получено {denoise_sigma_raw!r}"
        ) from exc
    if not np.isfinite(denoise_sigma) or denoise_sigma < 0:
        raise ValueError(
            f"denoise_sigma должен быть >= 0, получено {denoise_sigma_raw!r}"
        )
    if denoise_sigma > 0:
        signal = ndi.gaussian_filter(signal, sigma=denoise_sigma, mode="reflect")
    signal = np.asarray(signal, dtype=np.float32)

    # 3. Ridge-отклик.
    response = ridge_response(signal, resolved)

    # 4. Порог и гистерезис.
    mask = threshold_map(response, resolved)

    # 5. Постобработка.
    mask = postprocess(mask, resolved)
    return np.asarray(mask, dtype=bool)


def segment_stack(stack: Any, cfg: Optional[Mapping[str, Any]] = None) -> np.ndarray:
    """Сегментирует стек кадров ``(T, H, W)`` покадрово (без многопоточности).

    Parameters
    ----------
    stack : array_like
        Стек кадров формы ``(T, H, W)`` (uint16 или float).
    cfg : Mapping | None
        Частичный конфиг (см. :data:`DEFAULT_CONFIG`).

    Returns
    -------
    np.ndarray
        Массив ``uint8`` формы ``(T, H, W)`` со значениями 0/1.
    """
    arr = np.asarray(stack)
    if arr.ndim != 3:
        raise ValueError(
            f"segment_stack: ожидается стек (T, H, W), получена форма {arr.shape}"
        )
    resolved = _resolve_config(cfg)
    n_frames, height, width = arr.shape
    out = np.zeros((n_frames, height, width), dtype=np.uint8)
    for t in range(n_frames):
        mask = segment_frame(arr[t], resolved)
        out[t] = mask.astype(np.uint8)
    return out
