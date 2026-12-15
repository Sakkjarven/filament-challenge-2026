"""Generate example images and report figures for Track A.

Reads predictions/metrics produced by the pipeline and writes compact PNGs:
  * examples/<split>_<seq>_f<frame>_overlay.png  (original + GT + prediction)
  * examples/<split>_<seq>_f<frame>_error.png    (TP/FP/FN map)
  * examples/real_<seq>_f<frame>_overlay.png     (real data, prediction only)
  * docs/experiments/figures/dice_by_cell_<split>.png
  * docs/experiments/figures/dice_by_regime_<split>.png
  * docs/experiments/figures/worst_frames_<split>.png

Usage:
    python src/make_figures.py
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

try:
    from . import visualize
    from .data import REAL_SEQ_ID, load_mask, load_real_stack, load_split, load_stack
    from .metrics import per_frame_metrics
except ImportError:  # script mode
    import visualize
    from data import REAL_SEQ_ID, load_mask, load_real_stack, load_split, load_stack
    from metrics import per_frame_metrics


def _load_pred(pred_dir: Path, split: str, seq: str) -> Optional[np.ndarray]:
    p = pred_dir / split / f"{seq}_pred.tif"
    if not p.exists():
        return None
    arr = tifffile.imread(p)
    return arr[None, ...] if arr.ndim == 2 else arr


def _load_prob(pred_dir: Path, split: str, seq: str) -> Optional[np.ndarray]:
    p = pred_dir / split / f"{seq}_prob.tif"
    if not p.exists():
        return None
    arr = tifffile.imread(p)
    return arr[None, ...] if arr.ndim == 2 else arr


def _write_png_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _choose_median_frame(gt: np.ndarray, pred: np.ndarray) -> tuple[int, float]:
    pf = per_frame_metrics(pred, gt)
    dice = np.asarray(pf["dice"], dtype=float)
    med = float(np.median(dice))
    fi = int(np.argmin(np.abs(dice - med)))
    return fi, float(dice[fi])


def _find_worst_frames(per_frame: pd.DataFrame, split: str, n: int = 3) -> pd.DataFrame:
    sub = per_frame[per_frame["split"] == split].copy()
    if sub.empty:
        return sub
    return sub.sort_values("dice", ascending=True).head(n)


def make_examples(split_data: Dict, pred_dir: Path, examples_dir: Path, splits: List[str]) -> List[str]:
    made: List[str] = []
    for split in splits:
        ids = list(split_data.get(split, []))
        candidates = []
        for sid in ids:
            gt = load_mask(sid)
            pred = _load_pred(pred_dir, split, sid)
            if pred is None:
                continue
            pf = per_frame_metrics(pred, gt)
            candidates.append((float(np.mean(pf["dice"])), sid))
        if not candidates:
            continue
        candidates.sort()
        # Representative sequence: median per-sequence Dice.
        _, sid = candidates[len(candidates) // 2]
        gt = load_mask(sid)
        pred = _load_pred(pred_dir, split, sid)
        stack = load_stack(sid)
        fi, dice = _choose_median_frame(gt, pred)
        stem = f"{split}_{sid}_f{fi:02d}"
        _write_png_bytes(examples_dir / f"{stem}_overlay.png", visualize.make_overlay(stack[fi], gt=gt[fi], pred=pred[fi]))
        _write_png_bytes(examples_dir / f"{stem}_error.png", visualize.make_error_map(pred[fi], gt[fi]))
        made += [str(examples_dir / f"{stem}_overlay.png"), str(examples_dir / f"{stem}_error.png")]
        prob = _load_prob(pred_dir, split, sid)
        if prob is not None:
            _write_png_bytes(examples_dir / f"{stem}_prob.png", visualize.make_probability_png(prob[fi]))
            made.append(str(examples_dir / f"{stem}_prob.png"))
        print(f"Example {split}/{sid} frame {fi}: dice={dice:.4f}")
    # Real data
    try:
        real = load_real_stack()
        real_pred = _load_pred(pred_dir, "real", REAL_SEQ_ID)
        if real_pred is not None:
            fi = min(15, real.shape[0] - 1)
            _write_png_bytes(
                examples_dir / f"real_{REAL_SEQ_ID}_f{fi:02d}_overlay.png",
                visualize.make_overlay(real[fi], pred=real_pred[fi]),
            )
            made.append(str(examples_dir / f"real_{REAL_SEQ_ID}_f{fi:02d}_overlay.png"))
            real_prob = _load_prob(pred_dir, "real", REAL_SEQ_ID)
            if real_prob is not None:
                _write_png_bytes(
                    examples_dir / f"real_{REAL_SEQ_ID}_f{fi:02d}_prob.png",
                    visualize.make_probability_png(real_prob[fi]),
                )
                made.append(str(examples_dir / f"real_{REAL_SEQ_ID}_f{fi:02d}_prob.png"))
            print(f"Example real/{REAL_SEQ_ID} frame {fi}")
    except Exception as exc:  # pragma: no cover
        print(f"WARNING: could not make real example: {exc}")
    return made


def _cell_label(row: pd.Series) -> str:
    if "cell" in row and pd.notna(row["cell"]):
        return str(row["cell"])
    d = row.get("cell_density", "")
    s = row.get("cell_snr", "")
    return f"{d}/{s}"


def make_figures(metrics_dir: Path, baseline_metrics_dir: Optional[Path], figures_dir: Path, splits: List[str]) -> List[str]:
    made: List[str] = []
    ml_csv = metrics_dir / "per_sequence.csv"
    if not ml_csv.exists():
        print(f"WARNING: {ml_csv} not found; skip figures")
        return made
    ml = pd.read_csv(ml_csv)
    ml["method"] = "ML (MLP)"
    frames = [ml]
    if baseline_metrics_dir is not None and (baseline_metrics_dir / "per_sequence.csv").exists():
        bl = pd.read_csv(baseline_metrics_dir / "per_sequence.csv")
        bl["method"] = "Classical"
        frames.append(bl)
    df = pd.concat(frames, ignore_index=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    for split in splits:
        sub = df[df["split"] == split].copy()
        if sub.empty:
            continue
        sub["cell"] = sub.apply(_cell_label, axis=1)
        cells = sorted(sub["cell"].unique(), key=lambda x: tuple(float(v) for v in str(x).split("/")) if "/" in str(x) else (str(x),))
        methods = list(sub["method"].unique())
        width = 0.8 / max(1, len(methods))
        x = np.arange(len(cells))

        fig, ax = plt.subplots(figsize=(9, 4.2), dpi=120)
        for j, method in enumerate(methods):
            means, stds = [], []
            for cell in cells:
                vals = sub[(sub["cell"] == cell) & (sub["method"] == method)]["dice"].astype(float)
                means.append(vals.mean() if len(vals) else np.nan)
                stds.append(vals.std(ddof=0) if len(vals) > 1 else 0.0)
            ax.bar(x + (j - (len(methods) - 1) / 2) * width, means, width=width, yerr=stds, capsize=3, label=method)
        ax.set_xticks(x)
        ax.set_xticklabels(cells)
        ax.set_xlabel("Density / SNR")
        ax.set_ylabel("Dice (mean +/- std across sequences)")
        ax.set_title(f"Track A: Dice by density/SNR, split = {split}")
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="lower right")
        fig.tight_layout()
        p = figures_dir / f"dice_by_cell_{split}.png"
        fig.savefig(p)
        plt.close(fig)
        made.append(str(p))

        # Regimes: speed and camera side by side.
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), dpi=120)
        for ax, col, title in [(axes[0], "speed_regime", "Speed regime"), (axes[1], "camera_regime", "Camera regime")]:
            if col not in sub.columns:
                ax.axis("off")
                continue
            vals_col = sorted(sub[col].dropna().astype(str).unique())
            xx = np.arange(len(vals_col))
            for j, method in enumerate(methods):
                means, stds = [], []
                for v in vals_col:
                    vals = sub[(sub[col].astype(str) == v) & (sub["method"] == method)]["dice"].astype(float)
                    means.append(vals.mean() if len(vals) else np.nan)
                    stds.append(vals.std(ddof=0) if len(vals) > 1 else 0.0)
                ax.bar(xx + (j - (len(methods) - 1) / 2) * width, means, width=width, yerr=stds, capsize=3, label=method)
            ax.set_xticks(xx)
            ax.set_xticklabels(vals_col)
            ax.set_ylim(0, 1.02)
            ax.set_title(title)
            ax.grid(axis="y", alpha=0.3)
            if col == "speed_regime":
                ax.set_ylabel("Dice")
        axes[0].legend(loc="lower right")
        fig.suptitle(f"Track A: Dice by regime, split = {split}")
        fig.tight_layout()
        p = figures_dir / f"dice_by_regime_{split}.png"
        fig.savefig(p)
        plt.close(fig)
        made.append(str(p))

        # Worst frames panel (ML only).
        pf_path = metrics_dir / "per_frame.csv"
        if pf_path.exists():
            pf = pd.read_csv(pf_path)
            worst = _find_worst_frames(pf, split, n=3)
            if not worst.empty:
                fig, axes = plt.subplots(len(worst), 3, figsize=(10.5, 3.5 * len(worst)), dpi=110)
                if len(worst) == 1:
                    axes = axes[None, :]
                for i, (_, row) in enumerate(worst.iterrows()):
                    sid, fi = str(row["sequence"]), int(row["frame"])
                    stack = load_stack(sid)
                    gt = load_mask(sid)
                    pred = _load_pred(metrics_dir.parent / "predictions", split, sid)
                    if pred is None:
                        continue
                    axes[i, 0].imshow(stack[fi], cmap="gray", vmin=np.percentile(stack[fi], 1), vmax=np.percentile(stack[fi], 99))
                    axes[i, 0].set_title(f"{sid}, frame {fi}: original")
                    axes[i, 1].imshow(gt[fi], cmap="gray")
                    axes[i, 1].set_title("Ground truth (GT)")
                    err = np.zeros((*gt[fi].shape, 3), dtype=np.float32)
                    p = pred[fi].astype(bool)
                    g = gt[fi].astype(bool)
                    err[p & g] = (0.18, 0.80, 0.44)
                    err[p & ~g] = (1.0, 0.30, 0.30)
                    err[~p & g] = (0.30, 0.55, 1.0)
                    axes[i, 2].imshow(err)
                    axes[i, 2].set_title(f"Errors (Dice={row['dice']:.3f}): TP/FP/FN")
                    for ax in axes[i]:
                        ax.axis("off")
                fig.tight_layout()
                p = figures_dir / f"worst_frames_{split}.png"
                fig.savefig(p)
                plt.close(fig)
                made.append(str(p))
    return made


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate examples and report figures")
    parser.add_argument("--split-json", type=str, default=str(REPO_ROOT / "configs" / "split.json"))
    parser.add_argument("--pred-dir", type=str, default=str(REPO_ROOT / "outputs" / "predictions"))
    parser.add_argument("--baseline-pred-dir", type=str, default=str(REPO_ROOT / "outputs" / "predictions_baseline"))
    parser.add_argument("--metrics-dir", type=str, default=str(REPO_ROOT / "outputs" / "metrics"))
    parser.add_argument("--baseline-metrics-dir", type=str, default=str(REPO_ROOT / "outputs" / "metrics_baseline"))
    parser.add_argument("--examples-dir", type=str, default=str(REPO_ROOT / "examples"))
    parser.add_argument("--figures-dir", type=str, default=str(REPO_ROOT / "docs" / "experiments" / "figures"))
    parser.add_argument("--splits", nargs="+", default=["val", "test"])
    args = parser.parse_args()

    split_data = load_split(args.split_json)
    made_examples = make_examples(split_data, Path(args.pred_dir), Path(args.examples_dir), args.splits)
    made_figures = make_figures(
        Path(args.metrics_dir),
        Path(args.baseline_metrics_dir) if args.baseline_metrics_dir else None,
        Path(args.figures_dir),
        args.splits,
    )
    print("\nGenerated examples:")
    for p in made_examples:
        print(" ", p)
    print("\nGenerated figures:")
    for p in made_figures:
        print(" ", p)


if __name__ == "__main__":
    main()

