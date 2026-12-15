"""Choose probability threshold and morphological post-processing on validation.

This script uses ONLY the validation split. It reads (or computes) validation
probability maps, performs a coarse threshold search, then a small grid search
over morphological post-processing for the best thresholds, updates the model
bundle and configs/segmentation.json, and writes a tuning report.

Usage:
    python src/predict.py --split val --save-prob --workers 8
    python src/tune.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import tifffile

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

try:
    from .ml_model import (
        DEFAULT_POSTPROCESS,
        load_bundle,
        postprocess_binary,
        postprocess_mask,
        predict_stack,
        save_bundle,
        save_prob_tif,
    )
except ImportError:  # script mode
    from ml_model import (
        DEFAULT_POSTPROCESS,
        load_bundle,
        postprocess_binary,
        postprocess_mask,
        predict_stack,
        save_bundle,
        save_prob_tif,
    )


def _frame_counts(pred: np.ndarray, gt: np.ndarray) -> Tuple[int, int, int]:
    p = pred.astype(bool, copy=False)
    g = gt.astype(bool, copy=False)
    tp = int(np.count_nonzero(p & g))
    fp = int(np.count_nonzero(p & ~g))
    fn = int(np.count_nonzero(~p & g))
    return tp, fp, fn


def score_masks(preds: List[np.ndarray], gts: List[np.ndarray]) -> Dict[str, float]:
    """Mean per-frame Dice/IoU/Precision/Recall and micro Dice."""
    dice_vals: List[float] = []
    iou_vals: List[float] = []
    prec_vals: List[float] = []
    rec_vals: List[float] = []
    tot_tp = tot_fp = tot_fn = 0
    for pred, gt in zip(preds, gts):
        tp, fp, fn = _frame_counts(pred, gt)
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        if tp + fp + fn == 0:
            dice_vals.append(1.0)
            iou_vals.append(1.0)
            prec_vals.append(1.0)
            rec_vals.append(1.0)
            continue
        dice = 2.0 * tp / (2.0 * tp + fp + fn)
        iou = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        dice_vals.append(dice)
        iou_vals.append(iou)
        prec_vals.append(prec)
        rec_vals.append(rec)
    micro_dice = (
        2.0 * tot_tp / (2.0 * tot_tp + tot_fp + tot_fn)
        if (2 * tot_tp + tot_fp + tot_fn) > 0
        else 1.0
    )
    micro_iou = tot_tp / (tot_tp + tot_fp + tot_fn) if (tot_tp + tot_fp + tot_fn) > 0 else 1.0
    return {
        "dice": float(np.mean(dice_vals)) if dice_vals else 0.0,
        "iou": float(np.mean(iou_vals)) if iou_vals else 0.0,
        "precision": float(np.mean(prec_vals)) if prec_vals else 0.0,
        "recall": float(np.mean(rec_vals)) if rec_vals else 0.0,
        "micro_dice": float(micro_dice),
        "micro_iou": float(micro_iou),
    }


def _load_or_compute_probs(
    split_ids: List[str],
    pred_dir: Path,
    bundle: Dict,
    weights_path: Path,
    recompute: bool = False,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[str]]:
    try:
        from .data import load_mask, load_stack
    except ImportError:
        from data import load_mask, load_stack

    probs: List[np.ndarray] = []
    gts: List[np.ndarray] = []
    names: List[str] = []
    for sid in split_ids:
        prob_path = pred_dir / f"{sid}_prob.tif"
        if recompute or not prob_path.exists():
            print(f"  computing probabilities for {sid} ...")
            stack = load_stack(sid)
            _, prob = predict_stack(stack, bundle, return_prob=True)
            pred_dir.mkdir(parents=True, exist_ok=True)
            save_prob_tif(prob_path, prob)
        prob_u8 = tifffile.imread(prob_path)
        if prob_u8.ndim == 2:
            prob_u8 = prob_u8[None, ...]
        gt = load_mask(sid)
        if prob_u8.shape != gt.shape:
            raise ValueError(f"{sid}: prob shape {prob_u8.shape} != mask shape {gt.shape}")
        probs.append(prob_u8.astype(np.float32) / 255.0)
        gts.append(gt.astype(bool, copy=False))
        names.append(sid)
    return probs, gts, names


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune post-processing on validation split")
    parser.add_argument("--split-json", type=str, default=str(REPO_ROOT / "configs" / "split.json"))
    parser.add_argument("--weights", type=str, default=str(REPO_ROOT / "weights" / "pixel_classifier.joblib"))
    parser.add_argument("--pred-dir", type=str, default=str(REPO_ROOT / "outputs" / "predictions" / "val"))
    parser.add_argument("--out", type=str, default=str(REPO_ROOT / "outputs" / "metrics" / "tune_val.json"))
    parser.add_argument("--config", type=str, default=str(REPO_ROOT / "configs" / "segmentation_mlp.json"))
    parser.add_argument("--recompute-probs", action="store_true")
    parser.add_argument("--no-update", action="store_true", help="Do not modify bundle/config")
    parser.add_argument("--thresholds", type=str, default="0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90")
    parser.add_argument("--top-thresholds", type=int, default=3)
    parser.add_argument("--min-sizes", type=str, default="0,10,20,30,50,80")
    parser.add_argument("--closing-radii", type=str, default="0,1,2")
    args = parser.parse_args()

    try:
        from .data import load_split
    except ImportError:
        from data import load_split

    split = load_split(args.split_json)
    val_ids = list(split.get("val", []))
    if not val_ids:
        raise SystemExit("No validation sequences in split")
    weights_path = Path(args.weights)
    bundle = load_bundle(weights_path)
    pred_dir = Path(args.pred_dir)
    pred_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"Validation sequences: {len(val_ids)}")
    probs, gts, names = _load_or_compute_probs(
        val_ids, pred_dir, bundle, weights_path, recompute=bool(args.recompute_probs)
    )
    print(f"Loaded probabilities in {time.time() - t0:.1f}s; frames: {sum(p.shape[0] for p in probs)}")
    # Flatten sequences into individual 2D frames: thresholding and morphology
    # must be applied per frame, and score_masks expects per-frame pairs.
    frame_probs = [p[t] for p in probs for t in range(p.shape[0])]
    frame_gts = [g[t] for g in gts for t in range(g.shape[0])]
    if len(frame_probs) != len(frame_gts):
        raise ValueError("Probability/GT frame count mismatch")
    n_frames = len(frame_probs)

    thresholds = [float(x) for x in args.thresholds.split(",") if x.strip()]
    # Stage 1: threshold only (no morphology).
    stage1 = []
    for thr in thresholds:
        preds = [(p >= thr) for p in frame_probs]
        sc = score_masks(preds, frame_gts)
        sc["threshold"] = thr
        stage1.append(sc)
        print(f"  thr={thr:.2f}  dice={sc['dice']:.4f}  iou={sc['iou']:.4f}  P={sc['precision']:.4f}  R={sc['recall']:.4f}")
    stage1_sorted = sorted(stage1, key=lambda d: (d["dice"], d["micro_dice"]), reverse=True)
    top_thresholds = [d["threshold"] for d in stage1_sorted[: max(1, int(args.top_thresholds))]]
    print(f"Top thresholds: {top_thresholds}")

    min_sizes = [int(x) for x in args.min_sizes.split(",") if x.strip()]
    closing_radii = [int(x) for x in args.closing_radii.split(",") if x.strip()]
    base_pp = {**DEFAULT_POSTPROCESS, **bundle.get("postprocess", {})}

    # Stage 2: threshold + morphology for top thresholds.
    stage2 = []
    t1 = time.time()
    for thr in top_thresholds:
        base_masks = [(p >= thr) for p in frame_probs]
        for min_size in min_sizes:
            for closing_radius in closing_radii:
                if min_size == 0 and closing_radius == 0:
                    preds = base_masks
                else:
                    preds = [
                        postprocess_binary(
                            m,
                            min_size=min_size,
                            closing_radius=closing_radius,
                            fill_holes=bool(base_pp.get("fill_holes", False)),
                            fill_hole_area=int(base_pp.get("fill_hole_area", 64)),
                        )
                        for m in base_masks
                    ]
                sc = score_masks(preds, frame_gts)
                sc.update({"threshold": thr, "min_size": min_size, "closing_radius": closing_radius})
                stage2.append(sc)
    stage2_sorted = sorted(stage2, key=lambda d: (d["dice"], d["micro_dice"]), reverse=True)
    best = stage2_sorted[0]
    best_pp = {
        **base_pp,
        "threshold": float(best["threshold"]),
        "min_size": int(best["min_size"]),
        "closing_radius": int(best["closing_radius"]),
    }
    print(f"Stage 2 finished in {time.time() - t1:.1f}s")
    print("Best post-processing:", best_pp)
    print(
        f"  val dice={best['dice']:.4f} iou={best['iou']:.4f} P={best['precision']:.4f} R={best['recall']:.4f} micro_dice={best['micro_dice']:.4f}"
    )

    if not args.no_update:
        bundle["postprocess"] = best_pp
        save_bundle(weights_path, bundle)
        cfg_path = Path(args.config)
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg.setdefault("postprocess", {}).update(best_pp)
            cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Updated bundle: {weights_path}")
        print(f"Updated config: {cfg_path}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "split": "val",
        "sequences": names,
        "n_frames": int(sum(p.shape[0] for p in probs)),
        "best_postprocess": best_pp,
        "best_metrics": best,
        "stage1_thresholds": stage1,
        "stage2_top20": stage2_sorted[:20],
        "grid": {
            "thresholds": thresholds,
            "top_thresholds": top_thresholds,
            "min_sizes": min_sizes,
            "closing_radii": closing_radii,
        },
        "weights": str(weights_path),
    }
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote tuning report: {out_path}")


if __name__ == "__main__":
    main()
