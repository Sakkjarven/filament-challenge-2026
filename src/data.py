#!/usr/bin/env python3
"""Загрузчик данных Filament Challenge 2026 (трек A, сегментация филаментов).

Модуль работает и при импорте из корня репозитория::

    from src.data import load_stack, load_mask, load_split

и при запуске скриптов, лежащих в ``src/`` (пути вычисляются от ``__file__``,
поэтому текущая рабочая директория не важна).

Структура данных (см. data/README.md):

    data/raw/synthetic/       index.csv, dataset.yaml, ..., S0001.zip ... S0072.zip
    data/raw/real/            motility_assay_sequence_01.tif / .gmv
    data/extracted/S0001/     stack.tif, mask.tif, centerline.tif, tracks.csv, ...
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

# --------------------------------------------------------------------------- #
# Пути (все — от корня репозитория, независимо от текущей рабочей директории)
# --------------------------------------------------------------------------- #
REPO_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = REPO_ROOT / "data"
DATA_RAW = DATA_DIR / "raw"
DATA_RAW_SYNTHETIC = DATA_RAW / "synthetic"
DATA_RAW_REAL = DATA_RAW / "real"
DATA_EXTRACTED = DATA_DIR / "extracted"

OUTPUTS_DIR = REPO_ROOT / "outputs"
CONFIG_DIR = REPO_ROOT / "configs"

DOCS_DIR = REPO_ROOT / "docs"
DOCS_SYNTHETIC = DOCS_DIR / "sources" / "zenodo_24190760"

SPLIT_PATH = CONFIG_DIR / "split.json"

REAL_SEQ_ID = "motility_assay_sequence_01"
REAL_TIF_NAME = f"{REAL_SEQ_ID}.tif"

#: Ожидаемая форма стека/маски синтетических последовательностей.
STACK_SHAPE = (30, 512, 512)

__all__ = [
    "REPO_ROOT",
    "DATA_DIR",
    "DATA_RAW",
    "DATA_RAW_SYNTHETIC",
    "DATA_RAW_REAL",
    "DATA_EXTRACTED",
    "OUTPUTS_DIR",
    "CONFIG_DIR",
    "DOCS_DIR",
    "DOCS_SYNTHETIC",
    "SPLIT_PATH",
    "REAL_SEQ_ID",
    "REAL_TIF_NAME",
    "STACK_SHAPE",
    "load_split",
    "sequence_dir",
    "stack_path",
    "mask_path",
    "load_stack",
    "load_mask",
    "load_index",
    "real_tif_path",
    "load_real_stack",
    "get_sequence_meta",
    "ensure_output_dirs",
]


# --------------------------------------------------------------------------- #
# Разбиение
# --------------------------------------------------------------------------- #
def load_split(path: str | Path | None = None) -> dict:
    """Читает configs/split.json (или указанный путь) и возвращает словарь."""
    import json

    split_path = Path(path) if path is not None else SPLIT_PATH
    if not split_path.is_absolute():
        split_path = REPO_ROOT / split_path
    if not split_path.exists():
        raise FileNotFoundError(
            f"Файл разбиения не найден: {split_path}. "
            "Сгенерируйте его командой `python src/make_split.py`."
        )
    with open(split_path, encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- #
# Последовательности
# --------------------------------------------------------------------------- #
def sequence_dir(seq_id: str) -> Path:
    """Каталог распакованной последовательности.

    Основной вариант — ``data/extracted/<seq_id>`` (плоская распаковка).
    Запасной — ``data/extracted/<seq_id>/<seq_id>`` (вложенная папка из архива).
    """
    flat = DATA_EXTRACTED / seq_id
    if flat.is_dir():
        return flat
    nested = flat / seq_id
    if nested.is_dir():
        return nested
    raise FileNotFoundError(
        f"Последовательность {seq_id} не найдена: нет ни {flat}, ни {nested}. "
        "Скачайте и распакуйте данные командой `python src/download_data.py`."
    )


def stack_path(seq_id: str) -> Path:
    """Путь к stack.tif последовательности."""
    path = sequence_dir(seq_id) / "stack.tif"
    if not path.exists():
        raise FileNotFoundError(f"Нет файла stack.tif: {path}")
    return path


def mask_path(seq_id: str) -> Path:
    """Путь к mask.tif последовательности."""
    path = sequence_dir(seq_id) / "mask.tif"
    if not path.exists():
        raise FileNotFoundError(f"Нет файла mask.tif: {path}")
    return path


def load_stack(seq_id: str) -> np.ndarray:
    """Стек кадров последовательности: ``(30, 512, 512)``, uint16."""
    arr = tifffile.imread(stack_path(seq_id))
    if arr.ndim != 3:
        raise ValueError(f"{seq_id}: ожидался 3-D стек, получено {arr.shape}")
    return arr


def load_mask(seq_id: str) -> np.ndarray:
    """Бинарная маска аннотированных филаментов: ``(30, 512, 512)``, uint8 0/1."""
    arr = tifffile.imread(mask_path(seq_id))
    if arr.ndim != 3:
        raise ValueError(f"{seq_id}: ожидалась 3-D маска, получено {arr.shape}")
    # Приводим к строго бинарному виду 0/1 без изменения формы.
    return (arr > 0).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Индекс и метаданные
# --------------------------------------------------------------------------- #
def load_index() -> pd.DataFrame:
    """Метаданные всех 72 синтетических последовательностей (index.csv).

    Сначала ищет ``data/raw/synthetic/index.csv``; если данных ещё нет,
    использует копию из ``docs/sources/zenodo_24190760/index.csv``.
    """
    candidates = [DATA_RAW_SYNTHETIC / "index.csv", DOCS_SYNTHETIC / "index.csv"]
    for path in candidates:
        if path.exists():
            return pd.read_csv(path)
    raise FileNotFoundError(
        "index.csv не найден ни в data/raw/synthetic, ни в docs/sources/zenodo_24190760"
    )


def get_sequence_meta(seq_id: str) -> dict:
    """Метаданные последовательности.

    Берутся из ``split['meta']`` (если разбиение уже создано), иначе — из
    index.csv. Возвращает словарь с полями cell_density, cell_snr,
    camera_regime (строка), speed_regime, split (если известно).
    """
    try:
        split = load_split()
    except FileNotFoundError:
        split = {}

    meta = split.get("meta") or {}
    if seq_id in meta:
        return dict(meta[seq_id])

    index = load_index()
    rows = index.loc[index["id"] == seq_id]
    if rows.empty:
        raise KeyError(
            f"Последовательность {seq_id} не найдена ни в split['meta'], ни в index.csv"
        )
    row = rows.iloc[0]
    result = {
        "cell_density": int(row["cell_density"]),
        "cell_snr": int(row["cell_snr"]),
        "camera_regime": str(row["camera_regime"]),
        "speed_regime": str(row["speed_regime"]),
    }
    for split_name in ("train", "val", "test"):
        if seq_id in split.get(split_name, []):
            result["split"] = split_name
            break
    return result


# --------------------------------------------------------------------------- #
# Реальные данные
# --------------------------------------------------------------------------- #
def real_tif_path() -> Path:
    """Путь к реальному TIFF-стеку (30 кадров 512x512, EMCCD)."""
    path = DATA_RAW_REAL / REAL_TIF_NAME
    if not path.exists():
        raise FileNotFoundError(
            f"Нет файла {path}. Скачайте данные командой `python src/download_data.py`."
        )
    return path


def load_real_stack() -> np.ndarray:
    """Реальная последовательность: массив ``(30, 512, 512)`` (dtype из TIFF)."""
    arr = tifffile.imread(real_tif_path())
    if arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr[:, 0]  # (30, 1, 512, 512) -> (30, 512, 512)
    if arr.ndim != 3:
        raise ValueError(f"Неожиданная форма реального TIFF: {arr.shape}")
    return arr


# --------------------------------------------------------------------------- #
# Выходные каталоги
# --------------------------------------------------------------------------- #
def ensure_output_dirs() -> dict[str, Path]:
    """Создаёт стандартные каталоги результатов и возвращает их пути."""
    created: dict[str, Path] = {}

    predictions = OUTPUTS_DIR / "predictions"
    for split_name in ("train", "val", "test", "real"):
        path = predictions / split_name
        path.mkdir(parents=True, exist_ok=True)
        created[f"predictions_{split_name}"] = path

    for name in ("metrics", "visuals"):
        path = OUTPUTS_DIR / name
        path.mkdir(parents=True, exist_ok=True)
        created[name] = path

    return created
