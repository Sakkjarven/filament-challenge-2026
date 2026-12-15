#!/usr/bin/env python3
"""Детерминированное стратифицированное разбиение 72 синтетических последовательностей.

Схема: 54 / 9 / 9 (train / val / test), в каждой из 9 ячеек
(cell_density x cell_snr) — ровно 6 / 1 / 1. Дополнительно балансируются
режимы скорости (fast всего 18; в val и test — по 2) и режимы камеры
(распределение val/test близко к общему и друг к другу).

Поиск детерминирован: генератор ``numpy.random.default_rng(seed)`` с фиксированным
seed=20261215 перебирает варианты; выбирается лучший по функции качества
(хи-квадрат-подобное расстояние по камерам + штраф за дисбаланс val/test).
Скрипт читает index.csv, сохраняет configs/split.json и печатает распределения.

Запуск:
    python src/make_split.py
    python src/make_split.py --seed 20261215 --trials 50000 --path configs/split.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # запуск как `python src/make_split.py`
    sys.path.insert(0, str(REPO_ROOT))

from src.data import CONFIG_DIR, load_index  # noqa: E402

SEED = 20261215
STRATEGY = "stratified by cell_density x cell_snr (6/1/1 per cell); speed/camera balanced"
CELLS = [(d, s) for d in (20, 40, 60) for s in (6, 12, 20)]
N_TRAIN_PER_CELL, N_VAL_PER_CELL, N_TEST_PER_CELL = 6, 1, 1
TARGET_FAST_VAL = 2
TARGET_FAST_TEST = 2
DEFAULT_TRIALS = 50000


def build_split(
    df: pd.DataFrame,
    seed: int = SEED,
    n_trials: int = DEFAULT_TRIALS,
) -> tuple[dict, dict]:
    """Ищет разбиение и возвращает (best, diagnostics)."""
    cameras = sorted(str(c) for c in df["camera_regime"].unique())
    cam = np.array([cameras.index(str(c)) for c in df["camera_regime"]], dtype=int)
    fast = (df["speed_regime"].astype(str) == "fast").to_numpy()
    proportions = np.array([(cam == i).mean() for i in range(len(cameras))])

    groups = [
        np.where((df["cell_density"] == d) & (df["cell_snr"] == s))[0]
        for d, s in CELLS
    ]
    for (d, s), g in zip(CELLS, groups):
        if len(g) != N_TRAIN_PER_CELL + N_VAL_PER_CELL + N_TEST_PER_CELL:
            raise ValueError(f"Ячейка ({d}, {s}) содержит {len(g)} последовательностей, ожидалось 8")

    rng = np.random.default_rng(seed)
    best: dict | None = None

    def chi2(idx: np.ndarray, n: int) -> float:
        obs = np.bincount(cam[idx], minlength=len(cameras)).astype(float)
        expected = n * proportions
        return float(np.sum((obs - expected) ** 2 / expected))

    for trial in range(n_trials):
        val_idx = np.empty(len(CELLS), dtype=int)
        test_idx = np.empty(len(CELLS), dtype=int)
        for k, g in enumerate(groups):
            perm = rng.permutation(len(g))
            val_idx[k] = g[perm[0]]
            test_idx[k] = g[perm[1]]

        # Жёсткое требование: по 2 fast в val и в test (18 fast всего).
        if int(fast[val_idx].sum()) != TARGET_FAST_VAL:
            continue
        if int(fast[test_idx].sum()) != TARGET_FAST_TEST:
            continue

        train_mask = np.ones(len(df), dtype=bool)
        train_mask[val_idx] = False
        train_mask[test_idx] = False
        train_idx = np.where(train_mask)[0]

        c_val = chi2(val_idx, len(val_idx))
        c_test = chi2(test_idx, len(test_idx))
        c_train = chi2(train_idx, len(train_idx))
        cam_val = np.bincount(cam[val_idx], minlength=len(cameras))
        cam_test = np.bincount(cam[test_idx], minlength=len(cameras))
        # Основной критерий — близость val/test к общему распределению и друг к
        # другу; train балансируется автоматически (остаток от стратификации).
        score = c_val + c_test + 0.3 * c_train + 0.5 * float(np.sum((cam_val - cam_test) ** 2))

        if best is None or score < best["score"] - 1e-12:
            best = {
                "score": float(score),
                "trial": trial,
                "val_idx": val_idx.copy(),
                "test_idx": test_idx.copy(),
                "train_idx": train_idx.copy(),
                "chi2_val": c_val,
                "chi2_test": c_test,
                "chi2_train": c_train,
                "cam_val": cam_val.copy(),
                "cam_test": cam_test.copy(),
            }

    if best is None:
        raise RuntimeError(
            "Не удалось найти разбиение с 2 fast в val и 2 fast в test; "
            "увеличьте число попыток или ослабьте ограничения."
        )
    diagnostics = {"cameras": cameras, "fast": fast}
    return best, diagnostics


def assemble_config(df: pd.DataFrame, best: dict) -> dict:
    """Собирает итоговый словарь configs/split.json."""
    id_by_pos = df["id"].astype(str).to_numpy()
    train_ids = sorted(id_by_pos[best["train_idx"]].tolist())
    val_ids = sorted(id_by_pos[best["val_idx"]].tolist())
    test_ids = sorted(id_by_pos[best["test_idx"]].tolist())

    split_of: dict[str, str] = {}
    for name, ids in (("train", train_ids), ("val", val_ids), ("test", test_ids)):
        for seq_id in ids:
            split_of[seq_id] = name

    meta: dict[str, dict] = {}
    for row in df.itertuples(index=False):
        seq_id = str(row.id)
        meta[seq_id] = {
            "cell_density": int(row.cell_density),
            "cell_snr": int(row.cell_snr),
            "camera_regime": str(row.camera_regime),
            "speed_regime": str(row.speed_regime),
            "split": split_of[seq_id],
        }

    return {
        "seed": SEED,
        "strategy": STRATEGY,
        "train": train_ids,
        "val": val_ids,
        "test": test_ids,
        "meta": meta,
    }


def validate_config(config: dict, df: pd.DataFrame) -> None:
    """Проверяет полноту, отсутствие пересечений и стратификацию."""
    all_ids = [str(x) for x in df["id"]]
    train, val, test = config["train"], config["val"], config["test"]
    splits = {"train": train, "val": val, "test": test}

    assert len(train) == 54, f"train: {len(train)} != 54"
    assert len(val) == 9, f"val: {len(val)} != 9"
    assert len(test) == 9, f"test: {len(test)} != 9"
    all_split_ids = set(train) | set(val) | set(test)
    assert len(all_split_ids) == 72, "не все 72 id покрыты"
    assert all_split_ids == set(all_ids), "id не совпадают с index.csv"
    assert len(set(train) & set(val)) == 0, "train/val пересекаются"
    assert len(set(train) & set(test)) == 0, "train/test пересекаются"
    assert len(set(val) & set(test)) == 0, "val/test пересекаются"

    for (d, s) in CELLS:
        cell_ids = set(df.loc[(df["cell_density"] == d) & (df["cell_snr"] == s), "id"].astype(str))
        n_train = len(cell_ids & set(train))
        n_val = len(cell_ids & set(val))
        n_test = len(cell_ids & set(test))
        assert (n_train, n_val, n_test) == (6, 1, 1), (
            f"ячейка ({d}, {s}): {n_train}/{n_val}/{n_test} != 6/1/1"
        )

    assert set(config["meta"]) == set(all_ids), "meta не покрывает все id"
    for seq_id in all_ids:
        assert config["meta"][seq_id]["split"] == next(
            name for name, ids in splits.items() if seq_id in ids
        ), f"meta[{seq_id}]['split'] не согласован со списками"

    n_fast_val = sum(config["meta"][i]["speed_regime"] == "fast" for i in val)
    n_fast_test = sum(config["meta"][i]["speed_regime"] == "fast" for i in test)
    assert (n_fast_val, n_fast_test) == (TARGET_FAST_VAL, TARGET_FAST_TEST), (
        f"fast в val/test: {n_fast_val}/{n_fast_test} != 2/2"
    )


def print_report(config: dict, df: pd.DataFrame, best: dict, diagnostics: dict) -> None:
    cameras = diagnostics["cameras"]
    meta = config["meta"]
    print("\n=== Разбиение ===")
    print(f"seed={config['seed']}  train={len(config['train'])}  "
          f"val={len(config['val'])}  test={len(config['test'])}")
    print(f"лучший вариант: попытка #{best['trial']}, score={best['score']:.4f} "
          f"(chi2 val={best['chi2_val']:.3f}, test={best['chi2_test']:.3f}, "
          f"train={best['chi2_train']:.3f})")

    rows = []
    for split_name in ("train", "val", "test"):
        n = len(config[split_name])
        n_fast = sum(meta[i]["speed_regime"] == "fast" for i in config[split_name])
        rows.append({"split": split_name, "n": n, "fast": n_fast, "slow": n - n_fast})
    print("\n=== Режим скорости ===")
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n=== Режим камеры ===")
    cam_rows = []
    for cam_name in cameras:
        row = {"camera": cam_name}
        for split_name in ("train", "val", "test"):
            row[split_name] = sum(meta[i]["camera_regime"] == cam_name for i in config[split_name])
        row["total"] = sum(row[s] for s in ("train", "val", "test"))
        cam_rows.append(row)
    print(pd.DataFrame(cam_rows).to_string(index=False))

    print("\n=== Ячейки (density, snr): train/val/test, fast в val/test ===")
    cell_rows = []
    for d, s in CELLS:
        ids = [i for i in meta if meta[i]["cell_density"] == d and meta[i]["cell_snr"] == s]
        counts = {name: sum(meta[i]["split"] == name for i in ids) for name in ("train", "val", "test")}
        fast_val = sum(meta[i]["speed_regime"] == "fast" and meta[i]["split"] == "val" for i in ids)
        fast_test = sum(meta[i]["speed_regime"] == "fast" and meta[i]["split"] == "test" for i in ids)
        cell_rows.append({"density": d, "snr": s, **counts, "fast_val": fast_val, "fast_test": fast_test})
    print(pd.DataFrame(cell_rows).to_string(index=False))

    print("\n=== val ===")
    for i in config["val"]:
        m = meta[i]
        print(f"  {i}: {m['cell_density']}/{m['cell_snr']}  camera={m['camera_regime']}  "
              f"speed={m['speed_regime']}")
    print("=== test ===")
    for i in config["test"]:
        m = meta[i]
        print(f"  {i}: {m['cell_density']}/{m['cell_snr']}  camera={m['camera_regime']}  "
              f"speed={m['speed_regime']}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    p.add_argument("--path", type=Path, default=CONFIG_DIR / "split.json")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    args = parse_args(argv)

    try:
        df = load_index()
    except FileNotFoundError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1

    df = df.copy()
    df["id"] = df["id"].astype(str)
    if len(df) != 72:
        print(f"Ошибка: в index.csv {len(df)} строк, ожидалось 72", file=sys.stderr)
        return 1

    best, diagnostics = build_split(df, seed=args.seed, n_trials=args.trials)
    config = assemble_config(df, best)
    validate_config(config, df)
    print_report(config, df, best, diagnostics)

    out_path = Path(args.path)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(config, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(f"\nСохранено: {out_path}")

    # Дополнительная сводка по балансу камер (доли, %).
    print("\n=== Доли режимов камеры, % ===")
    table = []
    for split_name in ("train", "val", "test"):
        ids = config[split_name]
        row = {"split": split_name}
        for cam_name in diagnostics["cameras"]:
            row[cam_name] = round(100 * sum(config["meta"][i]["camera_regime"] == cam_name for i in ids) / len(ids), 1)
        table.append(row)
    row = {"split": "all"}
    for cam_name in diagnostics["cameras"]:
        row[cam_name] = round(100 * sum(config["meta"][i]["camera_regime"] == cam_name for i in config["meta"]) / 72, 1)
    table.append(row)
    print(pd.DataFrame(table).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
