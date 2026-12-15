"""Tune and run the classical (non-learned) segmentation baseline.

The classical pipeline is implemented in `src/classical.py`. Tuning uses ONLY
validation sequences and a subset of frames to keep runtime reasonable; after
choosing the best configuration on the subset, the script runs the full
validation, test and real sequences and saves predictions to
`outputs/predictions_baseline/`.

Usage:
    python src/run_baseline.py --workers 12 --frames-per-seq 5
    python src/evaluate.py --splits val test \
        --pred-dir outputs/predictions_baseline --out-dir outputs/metrics_baseline --per-frame
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import tifffile

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))


def _imports():
    try:
        from . import classical
        from .data import load_mask, load_real_stack, load_split, load_stack, REAL_SEQ_ID
        from .metrics import evaluate_sequence
    except ImportError:
        import classical
        from data import load_mask, load_real_stack, load_split, load_stack, REAL_SEQ_ID
        from metrics import evaluate_sequence
    return classical, load_mask, load_real_stack, load_split, load_stack, REAL_SEQ_ID, evaluate_sequence


def candidate_configs() -> List[Dict]:
    """Compact, meaningful search space for the classical baseline."""
    return [
        {},
        {"threshold_method": "triangle"},
        {"threshold_method": "li"},
        {"hysteresis_low_ratio": None},
        {"hysteresis_low_ratio": 0.35},
        {"ridge_method": "sato"},
        {"ridge_method": "sato", "threshold_method": "triangle"},
        {"ridge_method": "sato", "threshold_method": "li"},
        {"ridge_method": "meijering"},
        {"ridge_method": "hessian"},
        {"ridge_method": None},
        {"background_method": "rolling", "background_radius": 20},
        {"background_sigma": 15.0},
        {"min_object_size": 50},
        {"threshold_method": "sigma", "threshold_scale": 1.0},
        {"threshold_method": "sigma", "threshold_scale": 1.5},
        {"ridge_method": "sato", "threshold_method": "otsu", "hysteresis_low_ratio": None},
    ]


def _eval_config_task(task: Tuple[int, Dict, List[np.ndarray], List[np.ndarray]]) -> Dict:
    """Worker: run one config on a list of frames and return metrics."""
    idx, cfg, frames, gts = task
    try:
        from .classical import segment_frame
        from .metrics import evaluate_sequence
    except ImportError:
        from classical import segment_frame
        from metrics import evaluate_sequence

    t0 = time.time()
    preds = [segment_frame(img, cfg).astype(np.uint8) for img in frames]
    pred_stack = np.stack(preds, axis=0)
    gt_stack = np.stack(gts, axis=0)
    res = evaluate_sequence(pred_stack, gt_stack)
    res["config_index"] = idx
    res["seconds"] = round(time.time() - t0, 2)
    return res


def _predict_seq_task(task: Dict) -> Dict:
    """Worker: run classical segmentation on one full sequence and save mask."""
    try:
        from .classical import segment_stack
        from .data import load_real_stack, load_stack
        from .ml_model import save_mask_tif
    except ImportError:
        from classical import segment_stack
        from data import load_real_stack, load_stack
        from ml_model import save_mask_tif

    t0 = time.time()
    if task["kind"] == "real":
        stack = load_real_stack()
    else:
        stack = load_stack(task["seq_id"])
    pred = segment_stack(stack, task["cfg"]).astype(np.uint8)
    out_path = Path(task["out_dir"]) / f"{task['seq_id']}_pred.tif"
    save_mask_tif(out_path, pred)
    return {
        "seq_id": task["seq_id"],
        "kind": task["kind"],
        "fg": float(pred.mean()),
        "seconds": round(time.time() - t0, 2),
        "path": str(out_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune and run classical baseline")
    parser.add_argument("--split-json", type=str, default=str(REPO_ROOT / "configs" / "split.json"))
    parser.add_argument("--frames-per-seq", type=int, default=5, help="Validation frames per sequence for tuning")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out-config", type=str, default=str(REPO_ROOT / "configs" / "classical_best.json"))
    parser.add_argument("--out-root", type=str, default=str(REPO_ROOT / "outputs" / "predictions_baseline"))
    parser.add_argument("--tune-only", action="store_true")
    args = parser.parse_args()

    classical, load_mask, load_real_stack, load_split, load_stack, REAL_SEQ_ID, evaluate_sequence = _imports()
    split = load_split(args.split_json)
    val_ids = list(split.get("val", []))
    test_ids = list(split.get("test", []))
    if not val_ids:
        raise SystemExit("No validation sequences in split")

    # Load a subset of validation frames once.
    frames: List[np.ndarray] = []
    gts: List[np.ndarray] = []
    subset_meta: List[Dict] = []
    n_frames = max(1, int(args.frames_per_seq))
    for sid in val_ids:
        stack = load_stack(sid)
        mask = load_mask(sid)
        t = stack.shape[0]
        idx = np.linspace(0, t - 1, num=min(n_frames, t)).round().astype(int)
        for fi in sorted(set(int(x) for x in idx)):
            frames.append(stack[fi])
            gts.append(mask[fi].astype(np.uint8))
            subset_meta.append({"sequence": sid, "frame": fi})
    print(f"Tuning classical baseline on {len(frames)} validation frames from {len(val_ids)} sequences")

    configs = candidate_configs()
    tasks = [(i, cfg, frames, gts) for i, cfg in enumerate(configs)]
    t0 = time.time()
    results: List[Dict] = []
    workers = max(1, min(int(args.workers), len(tasks)))
    if workers == 1:
        for task in tasks:
            res = _eval_config_task(task)
            results.append(res)
            print(f"  [{res['config_index']}] dice={res['dice']:.4f} iou={res['iou']:.4f} P={res['precision']:.4f} R={res['recall']:.4f} ({res['seconds']}s) {configs[res['config_index']]}")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_eval_config_task, tasks):
                results.append(res)
                print(f"  [{res['config_index']}] dice={res['dice']:.4f} iou={res['iou']:.4f} P={res['precision']:.4f} R={res['recall']:.4f} ({res['seconds']}s) {configs[res['config_index']]}")
    print(f"Tuning finished in {time.time() - t0:.1f}s")

    results_sorted = sorted(results, key=lambda d: (d["dice"], d["iou"]), reverse=True)
    best = results_sorted[0]
    best_cfg = {**classical.DEFAULT_CONFIG, **configs[best["config_index"]]}
    best_cfg["ridge_sigmas"] = list(best_cfg["ridge_sigmas"])
    print(f"Best classical config index {best['config_index']}: dice={best['dice']:.4f}, iou={best['iou']:.4f}")
    print(f"Config: {best_cfg}")

    out_cfg = Path(args.out_config)
    out_cfg.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "split": "val",
        "subset_frames": len(frames),
        "subset_meta": subset_meta,
        "best_index": int(best["config_index"]),
        "best_config": best_cfg,
        "best_subset_metrics": best,
        "results": [
            {"index": int(r["config_index"]), "config": configs[int(r["config_index"])], **{k: v for k, v in r.items() if k not in ("config_index",)}}
            for r in results_sorted
        ],
    }
    out_cfg.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved tuning report: {out_cfg}")
    if args.tune_only:
        return

    # Full predictions for val/test/real.
    out_root = Path(args.out_root)
    tasks_pred: List[Dict] = []
    for split_name, ids in (("val", val_ids), ("test", test_ids)):
        for sid in ids:
            tasks_pred.append({"seq_id": sid, "kind": "extracted", "cfg": best_cfg, "out_dir": str(out_root / split_name)})
    tasks_pred.append({"seq_id": REAL_SEQ_ID, "kind": "real", "cfg": best_cfg, "out_dir": str(out_root / "real")})

    t1 = time.time()
    workers = max(1, min(int(args.workers), len(tasks_pred)))
    print(f"Running full classical predictions for {len(tasks_pred)} sequences with {workers} workers ...")
    if workers == 1:
        for task in tasks_pred:
            res = _predict_seq_task(task)
            print(f"  {res['seq_id']} ({res['kind']}): fg={res['fg']:.4f} {res['seconds']}s -> {res['path']}")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_predict_seq_task, tasks_pred):
                print(f"  {res['seq_id']} ({res['kind']}): fg={res['fg']:.4f} {res['seconds']}s -> {res['path']}")
    print(f"Full predictions finished in {time.time() - t1:.1f}s")
    print("Now run: python src/evaluate.py --splits val test --pred-dir outputs/predictions_baseline --out-dir outputs/metrics_baseline --per-frame")


if __name__ == "__main__":
    main()
