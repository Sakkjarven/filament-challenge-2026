"""Evaluate predicted masks against ground truth for Track A.

Usage:
    python src/evaluate.py --splits val test
    python src/evaluate.py --splits val test --pred-dir outputs/predictions_baseline \
        --out-dir outputs/metrics_baseline

Writes:
    <out-dir>/per_sequence.csv
    <out-dir>/per_frame.csv   (if --per-frame)
    <out-dir>/summary.json
    <out-dir>/summary.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import tifffile

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

try:
    from .metrics import evaluate_sequence, per_frame_metrics
except ImportError:  # script mode
    from metrics import evaluate_sequence, per_frame_metrics

METRIC_COLS = ["dice", "iou", "precision", "recall"]


def _md_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    if df is None or df.empty:
        return "_нет данных_"
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                vals.append(format(float(v), floatfmt))
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _summarize(df: pd.DataFrame) -> Dict:
    summary: Dict = {"overall": {}, "by_cell": [], "by_density": [], "by_snr": [], "by_camera": [], "by_speed": []}
    for split, g in df.groupby("split", sort=False):
        rec = {"n_sequences": int(len(g))}
        for c in METRIC_COLS + ["micro_dice", "micro_iou"]:
            if c in g.columns:
                rec[f"{c}_mean"] = float(g[c].mean())
                rec[f"{c}_median"] = float(g[c].median())
                rec[f"{c}_std"] = float(g[c].std(ddof=0)) if len(g) > 1 else 0.0
                rec[f"{c}_min"] = float(g[c].min())
                rec[f"{c}_max"] = float(g[c].max())
        summary["overall"][str(split)] = rec
    df = df.copy()
    if "cell_density" in df.columns and "cell_snr" in df.columns:
        df["cell"] = df["cell_density"].astype(str) + "/" + df["cell_snr"].astype(str)
        group_specs = [
            ("by_cell", ["split", "cell"]),
            ("by_density", ["split", "cell_density"]),
            ("by_snr", ["split", "cell_snr"]),
            ("by_camera", ["split", "camera_regime"]),
            ("by_speed", ["split", "speed_regime"]),
        ]
        for key, cols in group_specs:
            if not all(c in df.columns for c in cols):
                continue
            rows = []
            for name, g in df.groupby(cols, sort=True, dropna=False):
                if not isinstance(name, tuple):
                    name = (name,)
                rec = {c: (int(v) if isinstance(v, (np.integer, int)) else str(v)) for c, v in zip(cols, name)}
                rec["n"] = int(len(g))
                for c in METRIC_COLS:
                    rec[f"{c}_mean"] = float(g[c].mean())
                    rec[f"{c}_std"] = float(g[c].std(ddof=0)) if len(g) > 1 else 0.0
                rows.append(rec)
            summary[key] = rows
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Track A predictions")
    parser.add_argument("--splits", nargs="+", default=["val", "test"])
    parser.add_argument("--split-json", type=str, default=str(REPO_ROOT / "configs" / "split.json"))
    parser.add_argument("--pred-dir", type=str, default=str(REPO_ROOT / "outputs" / "predictions"))
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "outputs" / "metrics"))
    parser.add_argument("--per-frame", action="store_true", help="Also write per-frame metrics CSV")
    args = parser.parse_args()

    try:
        from .data import load_mask, load_split
    except ImportError:
        from data import load_mask, load_split

    split_data = load_split(args.split_json)
    meta = split_data.get("meta", {})
    pred_dir = Path(args.pred_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict] = []
    frame_rows: List[Dict] = []
    missing: List[str] = []
    for split in args.splits:
        ids = list(split_data.get(split, []))
        for sid in ids:
            pred_path = pred_dir / split / f"{sid}_pred.tif"
            if not pred_path.exists():
                missing.append(f"{split}/{sid}")
                print(f"WARNING: missing prediction {pred_path}")
                continue
            gt = load_mask(sid)
            pred = tifffile.imread(pred_path)
            if pred.ndim == 2:
                pred = pred[None, ...]
            if pred.shape != gt.shape:
                raise ValueError(f"{sid}: prediction shape {pred.shape} != GT shape {gt.shape}")
            res = evaluate_sequence(pred, gt)
            m = meta.get(sid, {})
            row = {
                "split": split,
                "sequence": sid,
                **res,
                "cell_density": m.get("cell_density"),
                "cell_snr": m.get("cell_snr"),
                "camera_regime": m.get("camera_regime"),
                "speed_regime": m.get("speed_regime"),
            }
            rows.append(row)
            print(
                f"{split:5s} {sid}: dice={res['dice']:.4f} iou={res['iou']:.4f} "
                f"P={res['precision']:.4f} R={res['recall']:.4f} (frames={res['n_frames']})"
            )
            if args.per_frame:
                pf = per_frame_metrics(pred, gt)
                for fi in range(len(pf["dice"])):
                    frame_rows.append(
                        {
                            "split": split,
                            "sequence": sid,
                            "frame": fi,
                            "dice": float(pf["dice"][fi]),
                            "iou": float(pf["iou"][fi]),
                            "precision": float(pf["precision"][fi]),
                            "recall": float(pf["recall"][fi]),
                        }
                    )

    if not rows:
        raise SystemExit("No predictions found; nothing to evaluate")

    df = pd.DataFrame(rows)
    per_seq_path = out_dir / "per_sequence.csv"
    df.to_csv(per_seq_path, index=False)
    if args.per_frame and frame_rows:
        pd.DataFrame(frame_rows).to_csv(out_dir / "per_frame.csv", index=False)

    summary = _summarize(df)
    summary["missing"] = missing
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown report
    lines: List[str] = ["# Результаты оценки (Track A, сегментация)", ""]
    lines.append("## Сводка по сплитам")
    lines.append("")
    overall_rows = []
    for split, rec in summary["overall"].items():
        overall_rows.append(
            {
                "split": split,
                "n_seq": rec["n_sequences"],
                "Dice mean": rec["dice_mean"],
                "Dice std": rec["dice_std"],
                "IoU mean": rec["iou_mean"],
                "Precision mean": rec["precision_mean"],
                "Recall mean": rec["recall_mean"],
                "micro Dice": rec.get("micro_dice_mean", float("nan")),
            }
        )
    lines.append(_md_table(pd.DataFrame(overall_rows)))
    lines.append("")
    lines.append("## По ячейкам плотность/SNR")
    lines.append("")
    if summary["by_cell"]:
        cell_df = pd.DataFrame(summary["by_cell"])
        keep = [c for c in ["split", "cell", "n", "dice_mean", "iou_mean", "precision_mean", "recall_mean"] if c in cell_df.columns]
        lines.append(_md_table(cell_df[keep]))
    lines.append("")
    lines.append("## По режиму камеры")
    lines.append("")
    if summary["by_camera"]:
        cam_df = pd.DataFrame(summary["by_camera"])
        keep = [c for c in ["split", "camera_regime", "n", "dice_mean", "iou_mean", "precision_mean", "recall_mean"] if c in cam_df.columns]
        lines.append(_md_table(cam_df[keep]))
    lines.append("")
    lines.append("## По режиму скорости")
    lines.append("")
    if summary["by_speed"]:
        sp_df = pd.DataFrame(summary["by_speed"])
        keep = [c for c in ["split", "speed_regime", "n", "dice_mean", "iou_mean", "precision_mean", "recall_mean"] if c in sp_df.columns]
        lines.append(_md_table(sp_df[keep]))
    if missing:
        lines.append("")
        lines.append("**Пропущенные предсказания:** " + ", ".join(missing))
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n" + "\n".join(lines))
    print(f"\nSaved: {per_seq_path}, {out_dir / 'summary.json'}, {out_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
