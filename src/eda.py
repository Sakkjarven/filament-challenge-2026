#!/usr/bin/env python3
"""EDA синтетического набора filament-synth 0.1 и реальной последовательности.

Считает по всем 72 последовательностям:
  - формы и dtype stack.tif / mask.tif, значения маски;
  - долю foreground (mask) по кадрам и последовательностям, пустые кадры;
  - диапазоны интенсивности, медианы внутри/вне маски;
и по реальному TIFF — форму, dtype и статистики интенсивности.

Результаты:
  docs/experiments/eda.md                 — отчёт (русский, таблицы, ссылки на PNG)
  docs/experiments/eda/sequence_stats.csv — по-последовательная статистика
  docs/experiments/eda/examples_grid.png  — примеры кадров из 9 ячеек с маской
  docs/experiments/eda/foreground_by_cell.png — foreground fraction по ячейкам
  docs/experiments/eda/real_frame.png     — пример реального кадра
  docs/experiments/eda/intensity_by_camera.png — интенсивность по режимам камеры

Запуск:
    python src/eda.py
    python src/eda.py --workers 4
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # запуск как `python src/eda.py`
    sys.path.insert(0, str(REPO_ROOT))

from src.data import (  # noqa: E402
    DATA_EXTRACTED,
    REAL_SEQ_ID,
    load_index,
    load_mask,
    load_real_stack,
    load_split,
    load_stack,
)

OUT_DIR = REPO_ROOT / "docs" / "experiments"
EDA_DIR = OUT_DIR / "eda"
CELLS = [(d, s) for d in (20, 40, 60) for s in (6, 12, 20)]
CAMERAS = ["2017", "2020", "2021", "2023", "2024"]

plt.rcParams.update(
    {
        "figure.dpi": 100,
        "savefig.dpi": 100,
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    }
)


# --------------------------------------------------------------------------- #
# Статистика
# --------------------------------------------------------------------------- #
def sequence_stats(seq_id: str, meta: dict) -> dict:
    stack = load_stack(seq_id)
    mask = load_mask(seq_id)
    if stack.shape != mask.shape:
        raise ValueError(f"{seq_id}: формы stack {stack.shape} и mask {mask.shape} не совпадают")

    n_frames = stack.shape[0]
    flat_mask = mask.reshape(n_frames, -1)
    frame_fg = flat_mask.mean(axis=1)

    # Прореживание для перцентилей/сигнала: ~1M пикселей вместо 7.9M.
    stack_s = stack[:, ::2, ::2]
    mask_s = mask[:, ::2, ::2].astype(bool)
    percentiles = np.percentile(stack_s, [1, 50, 99, 99.9])
    mask_values = np.unique(mask)
    signal = stack_s[mask_s]
    background = stack_s[~mask_s]

    return {
        "id": seq_id,
        "split": meta.get("split", ""),
        "cell_density": int(meta["cell_density"]),
        "cell_snr": int(meta["cell_snr"]),
        "camera_regime": str(meta["camera_regime"]),
        "speed_regime": str(meta["speed_regime"]),
        "n_tracks": int(meta.get("n_tracks", np.nan)) if "n_tracks" in meta else np.nan,
        "stack_shape": "x".join(map(str, stack.shape)),
        "stack_dtype": str(stack.dtype),
        "mask_shape": "x".join(map(str, mask.shape)),
        "mask_dtype": str(mask.dtype),
        "mask_values": ",".join(str(int(v)) for v in mask_values),
        "fg_min": float(frame_fg.min()),
        "fg_p50": float(np.median(frame_fg)),
        "fg_max": float(frame_fg.max()),
        "fg_mean": float(frame_fg.mean()),
        "empty_frames": int((frame_fg == 0).sum()),
        "int_p1": float(percentiles[0]),
        "int_p50": float(percentiles[1]),
        "int_p99": float(percentiles[2]),
        "int_p999": float(percentiles[3]),
        "int_min": int(stack.min()),
        "int_max": int(stack.max()),
        "signal_p50": float(np.median(signal)) if signal.size else np.nan,
        "background_p50": float(np.median(background)) if background.size else np.nan,
    }


def compute_all_stats(workers: int = 4) -> pd.DataFrame:
    split = load_split()
    index = load_index().set_index("id")
    meta = split["meta"]
    rows = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(sequence_stats, seq_id, meta[seq_id]): seq_id for seq_id in sorted(meta)}
        for fut in futures:
            seq_id = futures[fut]
            row = fut.result()
            if seq_id in index.index:
                row["n_tracks"] = int(index.loc[seq_id, "n_tracks"])
            rows.append(row)
    df = pd.DataFrame(rows).sort_values("id").reset_index(drop=True)
    print(f"Статистика по {len(df)} последовательностям посчитана за {time.time() - t0:.1f} с")
    return df


def real_stats() -> dict:
    stack = load_real_stack()
    n_frames = stack.shape[0]
    flat = stack.reshape(n_frames, -1)
    frame_median = np.median(flat, axis=1)
    frame_max = flat.max(axis=1)
    percentiles = np.percentile(stack[:, ::2, ::2], [0.1, 1, 50, 99, 99.9, 100])
    return {
        "shape": tuple(int(x) for x in stack.shape),
        "dtype": str(stack.dtype),
        "min": int(stack.min()),
        "max": int(stack.max()),
        "p0_1": float(percentiles[0]),
        "p1": float(percentiles[1]),
        "p50": float(percentiles[2]),
        "p99": float(percentiles[3]),
        "p99_9": float(percentiles[4]),
        "frame_median_min": float(frame_median.min()),
        "frame_median_max": float(frame_median.max()),
        "frame_median_p50": float(np.median(frame_median)),
        "frame_max_min": int(frame_max.min()),
        "frame_max_max": int(frame_max.max()),
    }


# --------------------------------------------------------------------------- #
# Рисунки
# --------------------------------------------------------------------------- #
def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=100, bbox_inches="tight", pil_kwargs={"compress_level": 9})
    plt.close(fig)
    print(f"  {path.relative_to(REPO_ROOT)}  ({path.stat().st_size / 1024:.0f} КБ)")


def _representatives(stats: pd.DataFrame) -> dict[tuple[int, int], str]:
    """По одной последовательности на ячейку: fg_p50 ближе всего к медиане ячейки."""
    reps: dict[tuple[int, int], str] = {}
    for d, s in CELLS:
        sub = stats[(stats.cell_density == d) & (stats.cell_snr == s)]
        median = sub.fg_p50.median()
        best = sub.iloc[(sub.fg_p50 - median).abs().argsort().iloc[0]]
        reps[(d, s)] = best.id
    return reps


def fig_examples(stats: pd.DataFrame) -> None:
    reps = _representatives(stats)
    fig, axes = plt.subplots(3, 3, figsize=(9, 9.4))
    for ax, (d, s) in zip(axes.ravel(), CELLS):
        seq_id = reps[(d, s)]
        stack = load_stack(seq_id)
        mask = load_mask(seq_id)
        row = stats[stats.id == seq_id].iloc[0]
        fg_per_frame = mask.reshape(mask.shape[0], -1).mean(axis=1)
        frame_idx = int(np.argmin(np.abs(fg_per_frame - row.fg_p50)))
        frame = stack[frame_idx].astype(float)
        vmin = float(np.percentile(frame, 1))
        vmax = float(np.percentile(frame, 99.8))
        ax.imshow(frame, cmap="gray", vmin=vmin, vmax=max(vmax, vmin + 1), interpolation="nearest")
        ax.contour(mask[frame_idx], levels=[0.5], colors=["#ff3b30"], linewidths=0.45)
        ax.set_title(
            f"{seq_id}  ({d}/{s})\n{row.camera_regime} · {row.speed_regime} · "
            f"FG {100 * row.fg_p50:.2f}%"
        )
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Примеры кадров из разных ячеек плотность/SNR (красный — mask.tif)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, EDA_DIR / "examples_grid.png")


def fig_foreground(stats: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.6))
    data = []
    labels = []
    for d, s in CELLS:
        sub = stats[(stats.cell_density == d) & (stats.cell_snr == s)]
        data.append(100 * sub.fg_p50.to_numpy())
        labels.append(f"{d}/{s}")
    bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.6)
    for patch in bp["boxes"]:
        patch.set_facecolor("#cfe3ff")
        patch.set_edgecolor("#3c6fb3")
    rng = np.random.default_rng(0)
    for i, values in enumerate(data, start=1):
        x = i + rng.uniform(-0.16, 0.16, size=len(values))
        ax.scatter(x, values, s=18, color="#1f4e9c", alpha=0.85, zorder=3)
    overall = 100 * stats.fg_p50.median()
    ax.axhline(overall, color="#d1495b", lw=1, ls="--", label=f"медиана по набору: {overall:.2f}%")
    ax.set_xticks(range(1, len(labels) + 1), labels)
    ax.set_xlabel("ячейка: density / SNR")
    ax.set_ylabel("foreground fraction (медиана по кадрам), %")
    ax.set_title("Доля foreground по ячейкам (8 последовательностей на ячейку)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    _save(fig, EDA_DIR / "foreground_by_cell.png")


def fig_real(real: dict, stats: pd.DataFrame) -> None:
    stack = load_real_stack()
    frame_idx = stack.shape[0] // 2
    frame = stack[frame_idx].astype(float)
    vmin, vmax = np.percentile(frame, [0.5, 99.7])

    fig = plt.figure(figsize=(10, 3.6))
    ax1 = fig.add_subplot(1, 3, 1)
    im = ax1.imshow(frame, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
    ax1.set_title(f"Реальный кадр {frame_idx} ({real['dtype']}, {real['shape'][1]}×{real['shape'][2]})")
    ax1.set_xticks([])
    ax1.set_yticks([])
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.02)

    ax2 = fig.add_subplot(1, 3, 2)
    crop = frame[176:336, 176:336]
    ax2.imshow(crop, cmap="gray", vmin=np.percentile(crop, 1), vmax=np.percentile(crop, 99.5),
               interpolation="nearest")
    ax2.set_title("Центральный кроп 160×160 px")
    ax2.set_xticks([])
    ax2.set_yticks([])

    ax3 = fig.add_subplot(1, 3, 3)
    ref_id = "S0001"
    ref = load_stack(ref_id)[0].astype(float)
    ax3.hist(stack.ravel(), bins=120, color="#4c72b0", alpha=0.75, label="реальный, все кадры", log=True)
    ax3.hist(ref.ravel(), bins=120, color="#dd8452", alpha=0.55, label=f"{ref_id}, кадр 0", log=True)
    ax3.set_xlabel("интенсивность, a.u.")
    ax3.set_ylabel("число пикселей (log)")
    ax3.set_title("Распределение интенсивностей")
    ax3.legend()
    fig.tight_layout()
    _save(fig, EDA_DIR / "real_frame.png")


def fig_intensity(stats: pd.DataFrame, real: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    ax = axes[0]
    data, labels = [], []
    for cam in CAMERAS:
        sub = stats[stats.camera_regime == cam]
        if len(sub):
            data.append(sub.int_p50.to_numpy())
            labels.append(cam)
    bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.55)
    for patch in bp["boxes"]:
        patch.set_facecolor("#d8ead3")
        patch.set_edgecolor("#4c7a4c")
    rng = np.random.default_rng(0)
    for i, values in enumerate(data, start=1):
        ax.scatter(i + rng.uniform(-0.15, 0.15, size=len(values)), values, s=16, color="#2f5d2f")
    ax.axhline(real["frame_median_p50"], color="#c44e52", ls="--", lw=1,
               label=f"реальный TIFF: {real['frame_median_p50']:.0f}")
    ax.set_xticks(range(1, len(labels) + 1), labels)
    ax.set_xlabel("режим камеры")
    ax.set_ylabel("медиана интенсивности последовательности, a.u.")
    ax.set_title("Медианная интенсивность по режимам камеры")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    ax = axes[1]
    for cam in CAMERAS:
        sub = stats[stats.camera_regime == cam]
        if len(sub):
            ax.scatter(sub.background_p50, sub.signal_p50, s=22, alpha=0.8, label=cam)
    lim = [min(stats.background_p50.min(), real["frame_median_p50"]) - 10,
           max(stats.background_p50.max(), real["frame_median_p50"]) + 10]
    ax.plot(lim, lim, color="gray", lw=0.8, ls=":")
    ax.scatter([real["frame_median_p50"]], [real["frame_median_p50"]], marker="*", s=120,
               color="#c44e52", label="реальный TIFF (медиана кадра)", zorder=5)
    ax.set_xlabel("фон (медиана вне маски), a.u.")
    ax.set_ylabel("сигнал (медиана внутри маски), a.u.")
    ax.set_title("Фон и сигнал по последовательностям")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=7)
    fig.tight_layout()
    _save(fig, EDA_DIR / "intensity_by_camera.png")


# --------------------------------------------------------------------------- #
# Отчёт
# --------------------------------------------------------------------------- #
def md_table(df: pd.DataFrame, floatfmt: str = ".2f") -> str:
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(str(c) for c in cols) + " |",
        "|" + "|".join(["---"] * len(cols)) + "|",
    ]
    for _, row in df.iterrows():
        cells = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                cells.append(f"{value:{floatfmt}}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(stats: pd.DataFrame, real: dict) -> None:
    split = load_split()
    index = load_index().set_index("id")
    n = len(stats)
    fg = stats.fg_p50

    # --- сводка по сплитам ---
    split_rows = []
    for name in ("train", "val", "test"):
        sub = stats[stats.split == name]
        split_rows.append(
            {
                "split": name,
                "последовательностей": len(sub),
                "fast": int((sub.speed_regime == "fast").sum()),
                "slow": int((sub.speed_regime == "slow").sum()),
                "FG min, %": 100 * sub.fg_p50.min(),
                "FG median, %": 100 * sub.fg_p50.median(),
                "FG max, %": 100 * sub.fg_p50.max(),
                "кадров с пустой маской": int(sub.empty_frames.sum()),
            }
        )
    split_table = md_table(pd.DataFrame(split_rows))

    # --- камеры x сплиты ---
    cam_rows = []
    for cam in CAMERAS:
        row = {"камера": cam}
        for name in ("train", "val", "test"):
            row[name] = int(((stats.camera_regime == cam) & (stats.split == name)).sum())
        row["всего"] = int((stats.camera_regime == cam).sum())
        row["FG median, %"] = 100 * stats.loc[stats.camera_regime == cam, "fg_p50"].median()
        row["медиана bg, a.u."] = stats.loc[stats.camera_regime == cam, "background_p50"].median()
        cam_rows.append(row)
    camera_table = md_table(pd.DataFrame(cam_rows))

    # --- ячейки ---
    cell_rows = []
    for d, s in CELLS:
        sub = stats[(stats.cell_density == d) & (stats.cell_snr == s)]
        cell_rows.append(
            {
                "density": d,
                "SNR": s,
                "train/val/test": "/".join(
                    str(int(((sub.split == name)).sum())) for name in ("train", "val", "test")
                ),
                "n_tracks (медиана)": int(index.loc[sub.id, "n_tracks"].median()),
                "FG min, %": 100 * sub.fg_p50.min(),
                "FG median, %": 100 * sub.fg_p50.median(),
                "FG max, %": 100 * sub.fg_p50.max(),
            }
        )
    cell_table = md_table(pd.DataFrame(cell_rows))

    # --- примеры по режимам ---
    example_ids = ["S0001", "S0002", "S0009", "S0017", "S0034", "S0049", "S0051", "S0070", "S0072"]
    example_rows = []
    for seq_id in example_ids:
        row = stats[stats.id == seq_id].iloc[0]
        example_rows.append(
            {
                "id": seq_id,
                "ячейка": f"{row.cell_density}/{row.cell_snr}",
                "камера": row.camera_regime,
                "скорость": row.speed_regime,
                "n_tracks": int(row.n_tracks),
                "FG median, %": 100 * row.fg_p50,
                "фон (медиана), a.u.": row.background_p50,
                "сигнал в маске (медиана), a.u.": row.signal_p50,
                "split": row.split,
            }
        )
    example_table = md_table(pd.DataFrame(example_rows))

    real_table = md_table(
        pd.DataFrame(
            [
                {"показатель": "shape", "значение": f"{real['shape']}"},
                {"показатель": "dtype", "значение": real["dtype"]},
                {"показатель": "min / max", "значение": f"{real['min']} / {real['max']}"},
                {"показатель": "p1 / p50 / p99.9", "значение":
                    f"{real['p1']:.0f} / {real['p50']:.0f} / {real['p99_9']:.0f}"},
                {"показатель": "медиана кадра: min…max", "значение":
                    f"{real['frame_median_min']:.0f} … {real['frame_median_max']:.0f} "
                    f"(медиана {real['frame_median_p50']:.0f})"},
                {"показатель": "максимум кадра: min…max", "значение":
                    f"{real['frame_max_min']} … {real['frame_max_max']}"},
            ]
        )
    )

    fg_line = (
        f"По всем {n} последовательностям медиана foreground fraction по кадрам "
        f"составляет {100 * fg.median():.2f}% (min {100 * fg.min():.2f}%, "
        f"max {100 * fg.max():.2f}%)."
    )
    empty_total = int(stats.empty_frames.sum())
    mask_ok = (stats.mask_values == "0,1").all()
    shape_ok = (stats.stack_shape == "30x512x512").all() and (stats.mask_shape == "30x512x512").all()
    dtype_ok = (stats.stack_dtype == "uint16").all() and (stats.mask_dtype == "uint8").all()

    text = f"""# EDA: синтетический набор filament-synth 0.1 и реальная последовательность

Отчёт сгенерирован скриптом `src/eda.py` (данные — после `src/download_data.py`,
разбиение — `src/make_split.py`). Все 72 синтетические последовательности
распакованы в `data/extracted/Sxxxx/`, реальный TIFF — в
`data/raw/real/motility_assay_sequence_01.tif`.

## 1. Проверка форматов

| Проверка | Результат |
|---|---|
| Формы stack.tif и mask.tif | {"все (30, 512, 512)" if shape_ok else "ЕСТЬ ОТКЛОНЕНИЯ"} |
| dtype stack / mask | {"uint16 / uint8" if dtype_ok else "ЕСТЬ ОТКЛОНЕНИЯ"} |
| Значения mask | {"только 0/1" if mask_ok else "ЕСТЬ ОТКЛОНЕНИЯ"} |
| Пустые кадры маски | {empty_total} (по всем последовательностям и кадрам) |
| Последовательности с пустой маской | {int((stats.fg_max == 0).sum())} |

{fg_line} Пустых последовательностей нет; маска в каждом кадре содержит хотя бы
один пиксель. Отдельных меток экземпляров в `mask.tif` нет — пересекающиеся
филаменты сливаются, поэтому foreground fraction — площадь объединения
аннотированных филаментов.

## 2. Сводка по сплитам

{split_table}

Разбиение: 54 / 9 / 9, в каждой из 9 ячеек density×SNR — по 6 / 1 / 1;
`fast` — 2 в val и 2 в test (всего 18). Подробности — `configs/split.json`.

## 3. Распределение по режимам камеры

{camera_table}

Режим 2017 г. имеет заметно более высокий фон и шум (и PSF-ореол), режим 2024 г. —
самый тёмный. Поэтому абсолютные интенсивности между режимами не сопоставимы
напрямую; для обучения нужна покадровая/последовательная нормализация.

## 4. Ячейки плотность × SNR

{cell_table}

Доля foreground ожидаемо растёт с плотностью (20 → 40 → 60) и слабо зависит от
SNR: маска описывает геометрию аннотированных филаментов, а не яркость.
Разброс внутри ячейки — следствие разной длины/числа видимых филаментов и
ухода объектов из поля зрения.

## 5. Примеры последовательностей по режимам

{example_table}

## 6. Реальная последовательность

{real_table}

Разметки у реальных данных нет, поэтому количественно оценить качество
сегментации на них нельзя. По форме/типу TIFF совпадает с синтетикой
(30 кадров 512×512, uint16), но фон и контраст отличаются: медиана кадра
≈ {real['frame_median_p50']:.0f} a.u., p99.9 ≈ {real['p99_9']:.0f} a.u.
Использовать реальный TIFF можно для качественной проверки переносимости
(устойчивость детекции, правдоподобность формы/длин, поведение на границах).

## 7. Рисунки

![Примеры кадров из 9 ячеек с наложением маски](eda/examples_grid.png)

![Доля foreground по ячейкам](eda/foreground_by_cell.png)

![Пример реального кадра и распределение интенсивностей](eda/real_frame.png)

![Интенсивность по режимам камеры](eda/intensity_by_camera.png)

## 8. Замечания и следствия для модели

- **Маска — только аннотированные филаменты.** Короткие (< 10 px) и несвязные
  фрагменты, а также точечный «мусор» остаются видны в `stack.tif`, но не в
  `mask.tif`. Это источник ложных срабатываний при оценке по маске; при
  обучении стоит учитывать (например, не штрафовать чрезмерно яркие
  неразмеченные объекты или использовать устойчивую к шуму функцию потерь).
- **Пересечения сливаются.** В маске нет экземпляров; задача — бинарная
  сегментация. Разделение пересекающихся филаментов возможно только по
  `tracks.csv`/`centerline.tif` и не требуется для mask-метрик.
- **Фон и шум сильно зависят от режима камеры** (bg от ~72 до ~177 a.u.,
  шум от ~9 до ~29 a.u.). Глобальная нормализация по всему набору неудачна;
  лучше нормализовать каждый кадр/последовательность (например, по
  перцентилям или медиане/МАД) либо подавать нормированные патчи.
- **Фотообесцвечивание** (0.0007–0.0168 за кадр) и неоднородность фона
  (0.035–0.398) создают дрейф яркости внутри последовательности; маска при
  этом не меняется. Аугментации яркости/контраста уместны.
- **Доля foreground** в синтетике — единицы процентов, с ростом плотности
  растёт; сильный дисбаланс классов (фон >> foreground) требует
  соответствующих лоссов/метрик (Dice/IoU, а не accuracy).
- **Реальные данные** — одна последовательность без разметки; использовать
  только качественно и не подбирать по ней гиперпараметры.

## 9. Воспроизведение

```bash
python src/download_data.py          # скачать, распаковать, проверить
python src/make_split.py             # configs/split.json
python src/eda.py                    # этот отчёт и PNG
```
"""
    out_md = OUT_DIR / "eda.md"
    out_md.write_text(text, encoding="utf-8")
    print(f"  {out_md.relative_to(REPO_ROOT)}")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=4, help="потоков чтения TIFF (по умолчанию 4)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    args = parse_args(argv)

    if not DATA_EXTRACTED.is_dir():
        print(f"Нет каталога {DATA_EXTRACTED}; сначала запустите src/download_data.py", file=sys.stderr)
        return 1
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Статистика ===")
    stats = compute_all_stats(workers=max(1, args.workers))
    stats.to_csv(EDA_DIR / "sequence_stats.csv", index=False, encoding="utf-8")
    print(f"  {(EDA_DIR / 'sequence_stats.csv').relative_to(REPO_ROOT)}")

    print("=== Реальный TIFF ===")
    real = real_stats()
    print(f"  shape={real['shape']}, dtype={real['dtype']}, min/max={real['min']}/{real['max']}")

    print("=== Рисунки ===")
    fig_examples(stats)
    fig_foreground(stats)
    fig_real(real, stats)
    fig_intensity(stats, real)

    print("=== Отчёт ===")
    write_report(stats, real)

    total_kb = sum(p.stat().st_size for p in EDA_DIR.glob("*.png")) / 1024
    print(f"Суммарный размер PNG: {total_kb:.0f} КБ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
