#!/usr/bin/env python3
"""Filament Inspector — локальный веб-интерфейс для просмотра результатов
сегментации филаментов (синтетика + реальные данные) и метрик.

Запуск::

    python src/app.py --port 5000
    python src/app.py --port 5000 --no-browser

Корень репозитория определяется от расположения этого файла (``src/app.py`` →
родительский каталог). Его можно переопределить переменной окружения
``FILAMENT_ROOT`` или аргументом ``--root`` (удобно для тестов на временной
папке-фикстуре).

Ожидаемая структура данных (см. docs/ui.md):

    configs/split.json
    data/extracted/<seq>/stack.tif, mask.tif   (или data/extracted/<seq>/<seq>/...)
    data/raw/real/motility_assay_sequence_01.tif
    outputs/predictions/<split>/<seq>_pred.tif, <seq>_prob.tif
    outputs/metrics/per_sequence.csv

Все файлы опциональны: при их отсутствии API и интерфейс не падают, а
возвращают понятные сообщения.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import threading
import time
import webbrowser
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tifffile
from flask import Flask, Response, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

try:  # запуск как `python src/app.py`
    from visualize import VIEWS, MissingDataError, render_view
except ImportError:  # импорт как пакета `src.app`
    from .visualize import VIEWS, MissingDataError, render_view  # type: ignore[no-redef]


SRC_DIR = Path(__file__).resolve().parent
DEFAULT_ROOT = SRC_DIR.parent

SPLITS: tuple[str, ...] = ("val", "test", "train", "real")
METRIC_COLS: tuple[str, ...] = ("dice", "iou", "precision", "recall")
META_KEYS: tuple[str, ...] = ("cell_density", "cell_snr", "camera_regime", "speed_regime")
DEFAULT_N_FRAMES = 30

_SAFE_SEQ_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

# Небольшие TTL-кэши, чтобы не сканировать каталоги и не открывать TIFF на
# каждый запрос. Кэши привязаны к корню (удобно для тестов на разных папках) и
# к mtime/размеру файлов там, где это важно. TTL позволяет подхватывать новые
# файлы без перезапуска сервера; кнопка «Обновить» передаёт refresh=1.
_CACHE_TTL = 2.0
_cache_lock = threading.Lock()
_discovery_cache: dict[tuple[str, str], tuple[float, dict[str, Path]]] = {}
_sequence_cache: dict[tuple[str, str], tuple[float, list[dict[str, Any]], list[str]]] = {}

REAL_NOTE = "Для real метрик нет: у реальных данных нет эталонной разметки."


# ---------------------------------------------------------------------------
# Корень репозитория
# ---------------------------------------------------------------------------

def resolve_root(root: str | os.PathLike[str] | None = None) -> Path:
    """Корень репозитория: аргумент → FILAMENT_ROOT → родитель src/app.py."""
    candidate = root or os.environ.get("FILAMENT_ROOT") or DEFAULT_ROOT
    return Path(candidate).expanduser().resolve()


# ---------------------------------------------------------------------------
# Мелкие утилиты (JSON-безопасные значения, форматирование)
# ---------------------------------------------------------------------------

def _json_safe(value: Any) -> Any:
    """Рекурсивно приводит numpy/pandas-значения к JSON-совместимым (NaN → null)."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return round(f, 6) if math.isfinite(f) else None
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    return value


def _cell_float(value: Any) -> float | None:
    """Число из ячейки pandas → float (round 6) или None."""
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, 6)


def _cell_num(value: Any) -> int | float | None:
    """Число из ячейки pandas → int (если целое) / float или None."""
    f = _cell_float(value)
    if f is None:
        return None
    return int(f) if float(f).is_integer() else f


def _cell_label(value: Any) -> str | None:
    """Строковая метка из ячейки pandas (2017.0 → '2017', пусто → None)."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    text = str(value).strip()
    return text or None


def _rel(root: Path, path: Path) -> str:
    """Путь относительно корня (для сообщений), иначе — как есть."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except (ValueError, OSError):
        return path.as_posix()


def _api_error(message: str, status: int):
    """JSON-ответ об ошибке (используется для /api/*)."""
    resp = jsonify({"error": message, "message": message})
    resp.status_code = status
    return resp


# ---------------------------------------------------------------------------
# Чтение TIFF с кэшем по (путь, mtime, размер)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=16)
def _read_volume_cached(path_str: str, mtime_ns: int, size: int) -> np.ndarray:
    del mtime_ns, size  # входят в ключ кэша
    arr = tifffile.imread(path_str)
    return np.asarray(arr)


def load_volume(path: Path) -> np.ndarray:
    """Читает TIFF-стек (или одиночный кадр) с кэшированием."""
    st = path.stat()
    return _read_volume_cached(str(path.resolve()), st.st_mtime_ns, st.st_size)


def _volume_n_frames(volume: np.ndarray) -> int:
    if volume.ndim == 2:
        return 1
    if volume.ndim == 3:
        return int(volume.shape[0])
    return 0


def _volume_frame(volume: np.ndarray, index: int) -> np.ndarray:
    if volume.ndim == 2:
        return volume
    return volume[index]


@lru_cache(maxsize=512)
def _tiff_n_frames_cached(path_str: str, mtime_ns: int, size: int) -> int:
    try:
        with tifffile.TiffFile(path_str) as tif:
            pages = len(tif.pages)
            if pages > 1:
                return pages
            if tif.series:
                shape = tif.series[0].shape
                if len(shape) == 3:
                    return int(shape[0])
            return pages if pages > 0 else DEFAULT_N_FRAMES
    except Exception:
        return DEFAULT_N_FRAMES


def _tiff_n_frames(path: Path) -> int:
    """Число кадров в TIFF без декодирования пикселей (кэш по mtime/размеру)."""
    try:
        st = path.stat()
    except OSError:
        return DEFAULT_N_FRAMES
    return _tiff_n_frames_cached(str(path), st.st_mtime_ns, st.st_size)


# ---------------------------------------------------------------------------
# Обнаружение данных
# ---------------------------------------------------------------------------

@lru_cache(maxsize=16)
def _load_split_cached(path_str: str, mtime_ns: int, size: int) -> dict[str, Any] | None:
    try:
        data = json.loads(Path(path_str).read_text(encoding="utf-8-sig"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def load_split(root: Path) -> dict[str, Any] | None:
    """Читает configs/split.json; None, если файла нет или он повреждён."""
    path = root / "configs" / "split.json"
    try:
        st = path.stat()
    except OSError:
        return None
    return _load_split_cached(str(path), st.st_mtime_ns, st.st_size)


def _find_synthetic_dir(root: Path, seq: str) -> Path | None:
    """Каталог синтетической последовательности: <seq>/stack.tif или <seq>/<seq>/stack.tif."""
    base = root / "data" / "extracted"
    for cand in (base / seq, base / seq / seq):
        if (cand / "stack.tif").is_file():
            return cand
    return None


def _scan_synthetic(root: Path) -> dict[str, Path]:
    base = root / "data" / "extracted"
    found: dict[str, Path] = {}
    if not base.is_dir():
        return found
    try:
        entries = sorted(base.iterdir(), key=lambda p: p.name)
    except OSError:
        return found
    for entry in entries:
        if not entry.is_dir():
            continue
        seq_dir = _find_synthetic_dir(root, entry.name)
        if seq_dir is not None:
            found[entry.name] = seq_dir
    return found


def discover_synthetic(root: Path, refresh: bool = False) -> dict[str, Path]:
    """Все доступные синтетические последовательности: seq → каталог с stack.tif."""
    key = ("synthetic", str(root))
    now = time.monotonic()
    if not refresh:
        with _cache_lock:
            entry = _discovery_cache.get(key)
            if entry is not None and now - entry[0] < _CACHE_TTL:
                return dict(entry[1])
    found = _scan_synthetic(root)
    with _cache_lock:
        _discovery_cache[key] = (time.monotonic(), dict(found))
    return found


def _scan_real(root: Path) -> dict[str, Path]:
    base = root / "data" / "raw" / "real"
    found: dict[str, Path] = {}
    if not base.is_dir():
        return found
    try:
        entries = sorted(base.iterdir(), key=lambda p: p.name)
    except OSError:
        return found
    for entry in entries:
        if entry.is_file() and entry.suffix.lower() in (".tif", ".tiff"):
            found[entry.stem] = entry
    return found


def discover_real(root: Path, refresh: bool = False) -> dict[str, Path]:
    """Реальные последовательности: seq → путь к TIFF в data/raw/real/."""
    key = ("real", str(root))
    now = time.monotonic()
    if not refresh:
        with _cache_lock:
            entry = _discovery_cache.get(key)
            if entry is not None and now - entry[0] < _CACHE_TTL:
                return dict(entry[1])
    found = _scan_real(root)
    with _cache_lock:
        _discovery_cache[key] = (time.monotonic(), dict(found))
    return found


def _pred_paths(root: Path, split: str, seq: str) -> tuple[Path, Path]:
    """Пути к предсказанию и карте вероятностей (файлы могут не существовать)."""
    base = root / "outputs" / "predictions" / split
    return base / f"{seq}_pred.tif", base / f"{seq}_prob.tif"


# ---------------------------------------------------------------------------
# Метрики: чтение per_sequence.csv и агрегация
# ---------------------------------------------------------------------------

def metrics_csv_path(root: Path) -> Path:
    return root / "outputs" / "metrics" / "per_sequence.csv"


def load_metrics_frame(root: Path) -> tuple[pd.DataFrame | None, str | None]:
    """Читает и нормализует per_sequence.csv.

    Возвращает ``(df, None)`` или ``(None, сообщение)``, если файла нет,
    он пуст или не читается.
    """
    path = metrics_csv_path(root)
    if not path.is_file():
        return None, (
            "Метрик пока нет: файл outputs/metrics/per_sequence.csv не найден. "
            "Запустите оценку предсказаний, чтобы он появился."
        )

    df: pd.DataFrame | None = None
    last_exc: Exception | None = None
    for enc in ("utf-8-sig", "cp1251"):
        try:
            df = pd.read_csv(path, encoding=enc)
            break
        except UnicodeDecodeError as exc:
            last_exc = exc
        except Exception as exc:  # noqa: BLE001 - показываем пользователю текст ошибки
            return None, f"Не удалось прочитать outputs/metrics/per_sequence.csv: {exc}"
    if df is None:
        return None, f"Не удалось прочитать outputs/metrics/per_sequence.csv (кодировка): {last_exc}"
    if df.empty:
        return None, "Файл outputs/metrics/per_sequence.csv пуст — метрик пока нет."
    if "sequence" not in df.columns:
        return None, "В outputs/metrics/per_sequence.csv нет обязательного столбца sequence."

    df = df.copy()
    df["sequence"] = df["sequence"].map(_cell_label)
    df = df[df["sequence"].notna()].copy()
    if df.empty:
        return None, "В outputs/metrics/per_sequence.csv нет строк с идентификатором последовательности."

    if "split" in df.columns:
        df["split"] = df["split"].map(_cell_label)
        df["split"] = df["split"].fillna("unknown")
    else:
        df["split"] = "unknown"

    for col in METRIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce") if col in df.columns else np.nan
    for col in ("cell_density", "cell_snr", "n_frames"):
        df[col] = pd.to_numeric(df[col], errors="coerce") if col in df.columns else np.nan
    for col in ("camera_regime", "speed_regime"):
        df[col] = df[col].map(_cell_label) if col in df.columns else None

    return df.reset_index(drop=True), None


def load_metrics_lookup(
    root: Path,
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    """Словари (split, seq) → метрики и (split, seq) → метаданные из CSV."""
    df, _ = load_metrics_frame(root)
    metrics: dict[tuple[str, str], dict[str, Any]] = {}
    extras: dict[tuple[str, str], dict[str, Any]] = {}
    if df is None:
        return metrics, extras
    for _, row in df.iterrows():
        key = (str(row["split"]), str(row["sequence"]))
        metrics[key] = {col: _cell_float(row.get(col)) for col in METRIC_COLS}
        extras[key] = {
            "cell_density": _cell_num(row.get("cell_density")),
            "cell_snr": _cell_num(row.get("cell_snr")),
            "camera_regime": _cell_label(row.get("camera_regime")),
            "speed_regime": _cell_label(row.get("speed_regime")),
        }
    return metrics, extras


def _agg_block(group: pd.DataFrame) -> dict[str, Any]:
    """mean/median по метрикам для группы последовательностей."""
    out: dict[str, Any] = {"n_sequences": int(len(group)), "mean": {}, "median": {}}
    for col in METRIC_COLS:
        series = pd.to_numeric(group[col], errors="coerce").dropna()
        if len(series):
            out["mean"][col] = _cell_float(series.mean())
            out["median"][col] = _cell_float(series.median())
        else:
            out["mean"][col] = None
            out["median"][col] = None
    return out


def _breakdown(df: pd.DataFrame, keys: list[str]) -> list[dict[str, Any]]:
    """Разбивка метрик по группирующим ключам (cell_density, cell_snr и т.п.)."""
    if df.empty:
        return []
    sub = df.dropna(subset=keys)
    if sub.empty:
        return []
    rows: list[dict[str, Any]] = []
    for key_vals, group in sub.groupby(keys, sort=False, dropna=True):
        if not isinstance(key_vals, tuple):
            key_vals = (key_vals,)
        row: dict[str, Any] = {}
        for name, val in zip(keys, key_vals):
            row[name] = _cell_num(val) if name in ("cell_density", "cell_snr") else _cell_label(val)
        row.update(_agg_block(group))
        rows.append(row)

    def _sort_key(row: dict[str, Any]):
        parts = []
        for k in keys:
            v = row.get(k)
            if k in ("cell_density", "cell_snr") and isinstance(v, (int, float)):
                parts.append((0, float(v), ""))
            else:
                parts.append((1, 0.0, str(v)))
        return tuple(parts)

    rows.sort(key=_sort_key)
    return rows


def _metrics_row(row: pd.Series) -> dict[str, Any]:
    return {
        "sequence": _cell_label(row.get("sequence")),
        "dice": _cell_float(row.get("dice")),
        "iou": _cell_float(row.get("iou")),
        "precision": _cell_float(row.get("precision")),
        "recall": _cell_float(row.get("recall")),
        "cell_density": _cell_num(row.get("cell_density")),
        "cell_snr": _cell_num(row.get("cell_snr")),
        "camera_regime": _cell_label(row.get("camera_regime")),
        "speed_regime": _cell_label(row.get("speed_regime")),
        "n_frames": _cell_num(row.get("n_frames")),
    }


def build_metrics_payload(root: Path) -> dict[str, Any]:
    """Собирает JSON для /api/metrics: сводка по split + разбивки + строки."""
    df, message = load_metrics_frame(root)
    payload: dict[str, Any] = {
        "available": False,
        "message": message,
        "n_rows": 0,
        "metric_columns": list(METRIC_COLS),
        "splits": {},
        "splits_order": [],
        "overall": None,
        "real_note": REAL_NOTE,
    }
    if df is None:
        return payload

    payload["available"] = True
    payload["message"] = None
    payload["n_rows"] = int(len(df))

    splits: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for split_name, group in df.groupby("split", sort=False, dropna=True):
        name = str(split_name)
        block = _agg_block(group)
        block["by_cell"] = _breakdown(group, ["cell_density", "cell_snr"])
        block["by_camera"] = _breakdown(group, ["camera_regime"])
        block["by_speed"] = _breakdown(group, ["speed_regime"])
        rows = [_metrics_row(r) for _, r in group.iterrows()]
        rows.sort(key=lambda r: str(r.get("sequence") or ""))
        block["rows"] = rows
        splits[name] = block
        if name not in order:
            order.append(name)

    preferred = ["train", "val", "test"]
    order = [s for s in preferred if s in splits] + [s for s in order if s not in preferred]
    payload["splits"] = {name: splits[name] for name in order}
    payload["splits_order"] = order

    overall = _agg_block(df)
    overall["by_cell"] = _breakdown(df, ["cell_density", "cell_snr"])
    overall["by_camera"] = _breakdown(df, ["camera_regime"])
    overall["by_speed"] = _breakdown(df, ["speed_regime"])
    payload["overall"] = overall
    return payload


# ---------------------------------------------------------------------------
# Список последовательностей
# ---------------------------------------------------------------------------

def _build_item(
    root: Path,
    split: str,
    seq: str,
    stack_path: Path,
    raw_meta: Any,
    metrics_lookup: dict[tuple[str, str], dict[str, Any]],
    extra_lookup: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    seq_dir = stack_path.parent
    mask_path = None if split == "real" else seq_dir / "mask.tif"
    pred_path, prob_path = _pred_paths(root, split, seq)
    key = (split, seq)
    extra = extra_lookup.get(key, {})

    meta: dict[str, Any] = {}
    for name in META_KEYS:
        value = raw_meta.get(name) if isinstance(raw_meta, dict) else None
        if value is None:
            value = extra.get(name)
        if value is not None:
            meta[name] = _cell_num(value) if name in ("cell_density", "cell_snr") else _cell_label(value)

    # Для real метрик нет по контракту (даже если в CSV вдруг есть строки).
    metrics = None if split == "real" else metrics_lookup.get(key)

    return {
        "id": seq,
        "split": split,
        "kind": "real" if split == "real" else "synthetic",
        "n_frames": _tiff_n_frames(stack_path),
        "has_gt": bool(mask_path is not None and mask_path.is_file()),
        "has_pred": pred_path.is_file(),
        "has_prob": prob_path.is_file(),
        "meta": meta,
        "metrics": metrics,
    }


def _build_sequence_list(
    root: Path, split: str, refresh: bool = False
) -> tuple[list[dict[str, Any]], list[str]]:
    """Строит список последовательностей выборки (без TTL-кэша)."""
    if split not in SPLITS:
        raise ValueError(f"Неизвестная выборка: {split!r}")
    messages: list[str] = []
    split_data = load_split(root)
    meta = (split_data or {}).get("meta")
    if not isinstance(meta, dict):
        meta = {}
    synth = discover_synthetic(root, refresh=refresh)
    real = discover_real(root, refresh=refresh)
    metrics_lookup, extra_lookup = load_metrics_lookup(root)
    items: list[dict[str, Any]] = []

    if split == "real":
        if not real:
            messages.append(
                "Реальные данные не найдены: ожидается файл "
                "data/raw/real/motility_assay_sequence_01.tif."
            )
        for seq, stack_path in real.items():
            items.append(
                _build_item(root, "real", seq, stack_path, meta.get(seq), metrics_lookup, extra_lookup)
            )
        return items, messages

    split_path = root / "configs" / "split.json"
    if split_data is None:
        if split_path.is_file():
            messages.append("Файл configs/split.json повреждён или не является JSON-объектом.")
        else:
            messages.append(
                "Файл configs/split.json не найден — разбиение ещё не сформировано."
            )
        return items, messages

    declared = split_data.get(split)
    if not isinstance(declared, list) or not declared:
        messages.append(f"В configs/split.json список «{split}» пуст.")
        return items, messages

    missing: list[str] = []
    for raw_seq in declared:
        seq = str(raw_seq)
        seq_dir = synth.get(seq)
        if seq_dir is not None:
            items.append(
                _build_item(
                    root, split, seq, seq_dir / "stack.tif", meta.get(seq), metrics_lookup, extra_lookup
                )
            )
        else:
            missing.append(seq)

    if missing:
        preview = ", ".join(missing[:6]) + ("…" if len(missing) > 6 else "")
        messages.append(
            f"Нет данных на диске для {len(missing)} последовательностей ({preview}) — пропущены."
        )
    if not items:
        messages.append(f"В выборке «{split}» нет доступных последовательностей.")
    return items, messages


def list_sequences(
    root: Path, split: str, refresh: bool = False
) -> tuple[list[dict[str, Any]], list[str]]:
    """Последовательности выборки и сообщения; результат кэшируется на пару секунд."""
    if split not in SPLITS:
        raise ValueError(f"Неизвестная выборка: {split!r}")
    key = (str(root), split)
    now = time.monotonic()
    if not refresh:
        with _cache_lock:
            entry = _sequence_cache.get(key)
            if entry is not None and now - entry[0] < _CACHE_TTL:
                return entry[1], entry[2]
    items, messages = _build_sequence_list(root, split, refresh=refresh)
    with _cache_lock:
        _sequence_cache[key] = (time.monotonic(), items, messages)
    return items, messages


def count_sequences(root: Path, split: str) -> int:
    """Быстрое число доступных последовательностей (без построения карточек)."""
    if split == "real":
        return len(discover_real(root))
    split_data = load_split(root)
    if split_data is None:
        return 0
    declared = split_data.get(split)
    if not isinstance(declared, list):
        return 0
    synth = discover_synthetic(root)
    return sum(1 for raw_seq in declared if str(raw_seq) in synth)


def resolve_sequence_paths(root: Path, split: str, seq: str) -> dict[str, Path | None] | None:
    """Пути к файлам последовательности или None, если она не входит в выборку."""
    if split not in SPLITS or not seq or seq in (".", "..") or not _SAFE_SEQ_RE.match(seq):
        return None

    if split == "real":
        stack = discover_real(root).get(seq)
        if stack is None:
            return None
        pred, prob = _pred_paths(root, "real", seq)
        return {
            "stack": stack,
            "mask": None,
            "pred": pred if pred.is_file() else None,
            "prob": prob if prob.is_file() else None,
        }

    seq_dir = discover_synthetic(root).get(seq)
    if seq_dir is None:
        return None
    split_data = load_split(root)
    if split_data is None:
        return None
    declared = split_data.get(split)
    if not isinstance(declared, list) or seq not in {str(s) for s in declared}:
        return None
    mask = seq_dir / "mask.tif"
    pred, prob = _pred_paths(root, split, seq)
    return {
        "stack": seq_dir / "stack.tif",
        "mask": mask if mask.is_file() else None,
        "pred": pred if pred.is_file() else None,
        "prob": prob if prob.is_file() else None,
    }


# ---------------------------------------------------------------------------
# Парсинг параметров запроса кадра
# ---------------------------------------------------------------------------

def parse_contrast(raw: str | None) -> tuple[float, float]:
    """contrast=1,99 → (1.0, 99.0); одно число p → (min(p, 100-p), max(p, 100-p))."""
    if raw is None or not str(raw).strip():
        return (1.0, 99.0)
    text = str(raw).strip().replace(";", ",").replace(" ", ",")
    parts = [p for p in text.split(",") if p]
    try:
        vals = [float(p) for p in parts]
    except ValueError as exc:
        raise ValueError(
            "Параметр contrast должен содержать числа-перцентили, например contrast=1,99."
        ) from exc
    if len(vals) == 1:
        p = vals[0]
        lo, hi = min(p, 100.0 - p), max(p, 100.0 - p)
    elif len(vals) == 2:
        lo, hi = vals
    else:
        raise ValueError(
            "Параметр contrast: ожидается одно число (симметричный перцентиль) "
            "или пара low,high, например contrast=1,99."
        )
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError("Параметр contrast: перцентили должны быть конечными числами.")
    if lo < 0.0 or hi > 100.0 or lo >= hi:
        raise ValueError(
            f"Параметр contrast: ожидается 0 <= low < high <= 100, получено ({lo:g}, {hi:g})."
        )
    return (float(lo), float(hi))


def parse_gamma(raw: str | None) -> float:
    """gamma=1.0; допустимый диапазон 0.1..5.0."""
    if raw is None or not str(raw).strip():
        return 1.0
    try:
        g = float(str(raw).strip().replace(",", "."))
    except ValueError as exc:
        raise ValueError("Параметр gamma должен быть числом, например gamma=1.0.") from exc
    if not math.isfinite(g) or g < 0.1 or g > 5.0:
        raise ValueError("Параметр gamma должен быть в диапазоне 0.1..5.0.")
    return g


# ---------------------------------------------------------------------------
# Flask-приложение
# ---------------------------------------------------------------------------

def create_app(root: str | os.PathLike[str] | None = None) -> Flask:
    """Создаёт Flask-приложение для указанного корня репозитория."""
    app_root = resolve_root(root)

    app = Flask(
        __name__,
        template_folder=str(SRC_DIR / "templates"),
        static_folder=str(SRC_DIR / "static"),
    )
    app.config["FILAMENT_ROOT"] = str(app_root)
    app.json.ensure_ascii = False
    app.json.sort_keys = False

    # ------------------------------------------------------------------ HTML
    @app.get("/")
    def index():
        return render_template("index.html")

    # ---------------------------------------------------------------- health
    @app.get("/api/health")
    def api_health():
        counts = {sp: count_sequences(app_root, sp) for sp in SPLITS}
        payload = {
            "status": "ok",
            "app": "Filament Inspector",
            "root": str(app_root),
            "split_json": (app_root / "configs" / "split.json").is_file(),
            "metrics_csv": metrics_csv_path(app_root).is_file(),
            "counts": counts,
            "views": list(VIEWS),
            "time": round(time.time(), 3),
        }
        return jsonify(payload)

    # ------------------------------------------------------------- sequences
    @app.get("/api/sequences")
    def api_sequences():
        split = (request.args.get("split") or "val").strip().lower()
        if split not in SPLITS:
            return _api_error(
                f"Неизвестная выборка: «{split}». Допустимые: {', '.join(SPLITS)}.", 400
            )
        refresh = (request.args.get("refresh") or "").strip().lower() in ("1", "true", "yes")
        items, messages = list_sequences(app_root, split, refresh=refresh)
        payload = {
            "split": split,
            "split_json_exists": (app_root / "configs" / "split.json").is_file(),
            "count": len(items),
            "sequences": items,
            "messages": messages,
        }
        return jsonify(_json_safe(payload))

    # --------------------------------------------------------------- metrics
    @app.get("/api/metrics")
    def api_metrics():
        return jsonify(_json_safe(build_metrics_payload(app_root)))

    # ----------------------------------------------------------------- frame
    @app.get("/api/frame/<split>/<seq>/<int:frame>")
    def api_frame(split: str, seq: str, frame: int):
        if split not in SPLITS:
            return _api_error(
                f"Неизвестная выборка: «{split}». Допустимые: {', '.join(SPLITS)}.", 404
            )
        view = (request.args.get("view") or "overlay").strip().lower()
        if view not in VIEWS:
            return _api_error(
                f"Неизвестный режим просмотра: «{view}». Допустимые: {', '.join(VIEWS)}.", 400
            )
        try:
            contrast = parse_contrast(request.args.get("contrast"))
        except ValueError as exc:
            return _api_error(str(exc), 400)
        try:
            gamma = parse_gamma(request.args.get("gamma"))
        except ValueError as exc:
            return _api_error(str(exc), 400)

        paths = resolve_sequence_paths(app_root, split, seq)
        if paths is None:
            return _api_error(
                f"Последовательность «{seq}» не найдена в выборке «{split}» "
                "(проверьте configs/split.json и наличие данных на диске).",
                404,
            )

        stack_path = paths["stack"]
        if stack_path is None:
            return _api_error("Не удалось определить путь к данным последовательности.", 500)
        if not stack_path.is_file():
            return _api_error(f"Файл данных не найден: {_rel(app_root, stack_path)}.", 404)
        try:
            stack = load_volume(stack_path)
        except Exception as exc:  # noqa: BLE001
            return _api_error(
                f"Не удалось прочитать {_rel(app_root, stack_path)}: {exc}", 500
            )
        n_frames = _volume_n_frames(stack)
        if frame < 0 or frame >= n_frames:
            return _api_error(
                f"Кадр {frame} вне диапазона: в последовательности {n_frames} кадров "
                f"(0..{max(n_frames - 1, 0)}).",
                404,
            )

        pred_default, prob_default = _pred_paths(app_root, split, seq)
        mask_path = paths["mask"] or (stack_path.parent / "mask.tif")
        pred_path = paths["pred"] or pred_default
        prob_path = paths["prob"] or prob_default

        def _load_optional(path: Path | None, label: str):
            """Возвращает (кадр или None, ответ-ошибка или None)."""
            if path is None:
                return None, None
            try:
                volume = load_volume(path)
            except Exception as exc:  # noqa: BLE001
                return None, _api_error(
                    f"Не удалось прочитать {label} ({_rel(app_root, path)}): {exc}", 500
                )
            count = _volume_n_frames(volume)
            if frame >= count:
                return None, _api_error(
                    f"В файле {_rel(app_root, path)} нет кадра {frame} (кадров: {count}).", 404
                )
            return _volume_frame(volume, frame), None

        # Читаем только те файлы, которые нужны выбранному режиму.
        gt = pred = prob = None
        if view in ("gt", "overlay", "error"):
            gt, err = _load_optional(paths["mask"], "эталон (GT)")
            if err is not None:
                return err
        if view in ("pred", "overlay", "error"):
            pred, err = _load_optional(paths["pred"], "предсказание")
            if err is not None:
                return err
        if view == "prob":
            prob, err = _load_optional(paths["prob"], "карту вероятностей")
            if err is not None:
                return err

        # Понятные сообщения, если для выбранного режима не хватает файлов.
        if view == "gt" and gt is None:
            if split == "real":
                return _api_error(
                    "Эталон (GT) недоступен: для реальных данных эталонной разметки нет.", 404
                )
            return _api_error(
                f"Эталон (GT) не найден: ожидается файл {_rel(app_root, mask_path)}.", 404
            )
        if view == "pred" and pred is None:
            return _api_error(
                f"Предсказание не найдено: ожидается файл {_rel(app_root, pred_path)}.", 404
            )
        if view == "overlay" and gt is None and pred is None:
            if split == "real":
                return _api_error(
                    "Наложение недоступно: для реальных данных нет эталона (GT), "
                    f"а предсказание не найдено ({_rel(app_root, pred_path)}).",
                    404,
                )
            return _api_error(
                "Наложение недоступно: нет ни эталона (GT), ни предсказания "
                f"(ожидается {_rel(app_root, mask_path)} и/или {_rel(app_root, pred_path)}).",
                404,
            )
        if view == "error":
            if gt is None and pred is None:
                return _api_error(
                    "Карта ошибок недоступна: нет ни эталона (GT), ни предсказания.", 404
                )
            if gt is None:
                if split == "real":
                    return _api_error(
                        "Карта ошибок недоступна: для реальных данных нет эталона (GT).", 404
                    )
                return _api_error(
                    "Карта ошибок недоступна: не найден эталон (GT) "
                    f"({_rel(app_root, mask_path)}).",
                    404,
                )
            if pred is None:
                return _api_error(
                    "Карта ошибок недоступна: не найдено предсказание "
                    f"({_rel(app_root, pred_path)}).",
                    404,
                )
        if view == "prob" and prob is None:
            return _api_error(
                f"Карта вероятностей не найдена: ожидается файл {_rel(app_root, prob_path)}.",
                404,
            )

        try:
            png = render_view(
                _volume_frame(stack, frame),
                view,
                gt=gt,
                pred=pred,
                prob=prob,
                contrast_percentiles=contrast,
                gamma=gamma,
            )
        except MissingDataError as exc:
            return _api_error(str(exc), 404)
        except ValueError as exc:
            return _api_error(f"Некорректные данные для рендеринга: {exc}", 500)
        except Exception as exc:  # noqa: BLE001
            return _api_error(f"Ошибка рендеринга: {exc}", 500)

        resp = Response(png, mimetype="image/png")
        resp.headers["Cache-Control"] = "no-store"
        resp.headers["X-Filament-View"] = view
        resp.headers["X-Filament-Frame"] = str(frame)
        return resp

    # ------------------------------------------------------- обработка ошибок
    def _handle_http_exception(exc: HTTPException):
        if request.path.startswith("/api/"):
            resp = jsonify(
                {"error": exc.name, "message": exc.description or "Ошибка запроса"}
            )
            resp.status_code = exc.code or 500
            return resp
        return exc

    @app.errorhandler(HTTPException)
    def handle_http_exception(exc: HTTPException):
        return _handle_http_exception(exc)

    @app.errorhandler(Exception)
    def handle_unexpected_exception(exc: Exception):
        if isinstance(exc, HTTPException):
            return _handle_http_exception(exc)
        app.logger.exception("Необработанная ошибка")
        if request.path.startswith("/api/"):
            return _api_error(f"Внутренняя ошибка сервера: {exc}", 500)
        return Response("Внутренняя ошибка сервера", status=500, mimetype="text/plain")

    return app


# Модульный экземпляр (удобно для `flask --app src/app run` и WSGI).
app = create_app()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="app.py",
        description="Filament Inspector — локальный веб-интерфейс просмотра сегментации филаментов.",
    )
    parser.add_argument("--port", type=int, default=5000, help="порт HTTP-сервера (по умолчанию 5000)")
    parser.add_argument("--host", default="127.0.0.1", help="адрес прослушивания (по умолчанию 127.0.0.1)")
    parser.add_argument(
        "--no-browser", action="store_true", help="не открывать браузер автоматически"
    )
    parser.add_argument(
        "--root",
        default=None,
        help="корень репозитория с данными (по умолчанию определяется от src/app.py или FILAMENT_ROOT)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    # При перенаправлении вывода в файл/пайп используем UTF-8, чтобы русские
    # сообщения не превращались в кракозябры из-за кодовой страницы Windows.
    for stream in (sys.stdout, sys.stderr):
        try:
            if not stream.isatty():
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    args = parse_args(argv)
    root = resolve_root(args.root)
    flask_app = create_app(root)

    browse_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host
    url = f"http://{browse_host}:{args.port}/"

    print(f"Filament Inspector: {url}", flush=True)
    print(f"Корень репозитория: {root}", flush=True)
    print("Остановка сервера: Ctrl+C", flush=True)

    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    try:
        flask_app.run(
            host=args.host,
            port=args.port,
            debug=False,
            use_reloader=False,
            threaded=True,
        )
    except OSError as exc:
        print(
            f"Не удалось запустить сервер на {args.host}:{args.port}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return 1
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
