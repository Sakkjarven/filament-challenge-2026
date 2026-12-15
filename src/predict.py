"""Predict filament masks with the trained pixel classifier (Track A).

Examples (from repository root)
-------------------------------
Internal splits (val/test):
    python src/predict.py --split val --save-prob --workers 8
    python src/predict.py --split test --save-prob --workers 8

Real data:
    python src/predict.py --real --save-prob

Arbitrary input directory (folders with stack.tif or zip archives Sxxxx.zip):
    python src/predict.py --input <каталог> --output <каталог>

Outputs:
    <output>/<seq_id>_pred.tif  (uint8, 0/1, multi-page TIFF, zlib)
    <output>/<seq_id>_prob.tif  (uint8, 0..255, only with --save-prob)
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import tifffile

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

try:
    from .ml_model import (
        load_bundle,
        predict_stack,
        save_mask_tif,
        save_prob_tif,
    )
except ImportError:  # script mode
    from ml_model import (
        load_bundle,
        predict_stack,
        save_mask_tif,
        save_prob_tif,
    )


def _normalize_stack(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3:
        raise ValueError(f"Expected a (T,H,W) or (H,W) TIFF, got shape {arr.shape}")
    return arr


def _find_stack_in_dir(path: Path) -> Optional[Path]:
    """Find stack.tif directly inside a sequence directory.

    Supported layouts:
      * data/extracted/S0001/stack.tif
      * data/extracted/S0001/S0001/stack.tif (nested archive layout)
    A collection directory (e.g. data/extracted) must NOT match via nested
    globs, otherwise it would be treated as one sequence.
    """
    path = Path(path)
    candidates = [
        path / "stack.tif",
        path / "stack.tiff",
        path / path.name / "stack.tif",
        path / path.name / "stack.tiff",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def _load_stack_from_zip(path: Path) -> Tuple[np.ndarray, str]:
    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        stack_members = [n for n in names if n.replace("\\", "/").endswith("stack.tif")]
        if not stack_members:
            stack_members = [n for n in names if n.lower().endswith((".tif", ".tiff"))]
        if not stack_members:
            raise FileNotFoundError(f"No TIFF/stack.tif inside archive {path}")
        member = sorted(stack_members)[0]
        data = zf.read(member)
    arr = tifffile.imread(io.BytesIO(data))
    return _normalize_stack(arr), member


def _load_stack_for_task(task: Dict) -> np.ndarray:
    kind = task["kind"]
    if kind == "extracted":
        try:
            from .data import load_stack
        except ImportError:
            from data import load_stack

        return _normalize_stack(load_stack(task["seq_id"]))
    if kind == "real":
        try:
            from .data import load_real_stack
        except ImportError:
            from data import load_real_stack

        return _normalize_stack(load_real_stack())
    if kind == "file":
        return _normalize_stack(tifffile.imread(task["path"]))
    if kind == "zip":
        arr, _ = _load_stack_from_zip(Path(task["path"]))
        return arr
    if kind == "dir":
        stack_path = _find_stack_in_dir(Path(task["path"]))
        if stack_path is None:
            raise FileNotFoundError(f"No stack.tif found in {task['path']}")
        return _normalize_stack(tifffile.imread(stack_path))
    raise ValueError(f"Unknown task kind: {kind}")


def _predict_one(task: Dict) -> Dict:
    """Worker: load stack, run model, save outputs."""
    t0 = time.time()
    stack = _load_stack_for_task(task)
    bundle = load_bundle(task["weights"])
    pred, prob = predict_stack(stack, bundle, return_prob=bool(task.get("save_prob")))
    out_dir = Path(task["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_id = task["seq_id"]
    pred_path = out_dir / f"{seq_id}_pred.tif"
    save_mask_tif(pred_path, pred)
    prob_path = None
    if prob is not None:
        prob_path = out_dir / f"{seq_id}_prob.tif"
        save_prob_tif(prob_path, prob)
    elapsed = time.time() - t0
    return {
        "seq_id": seq_id,
        "shape": list(stack.shape),
        "foreground_fraction": float(np.mean(pred)) if pred.size else 0.0,
        "seconds": round(elapsed, 2),
        "pred_path": str(pred_path),
        "prob_path": str(prob_path) if prob_path else None,
    }


def discover_input_tasks(input_path: str | Path, out_dir: str | Path, weights: str, save_prob: bool) -> List[Dict]:
    p = Path(input_path)
    if not p.exists():
        raise FileNotFoundError(f"Input path does not exist: {p}")
    out_dir = str(Path(out_dir))
    tasks: List[Dict] = []
    if p.is_file():
        if p.suffix.lower() == ".zip":
            tasks.append({"seq_id": p.stem, "kind": "zip", "path": str(p), "out_dir": out_dir, "weights": weights, "save_prob": save_prob})
        else:
            tasks.append({"seq_id": p.stem, "kind": "file", "path": str(p), "out_dir": out_dir, "weights": weights, "save_prob": save_prob})
        return tasks
    # Directory: either a single sequence directory or a collection.
    if _find_stack_in_dir(p) is not None:
        tasks.append({"seq_id": p.name, "kind": "dir", "path": str(p), "out_dir": out_dir, "weights": weights, "save_prob": save_prob})
        return tasks
    for entry in sorted(p.iterdir()):
        if entry.is_dir():
            if _find_stack_in_dir(entry) is not None:
                tasks.append({"seq_id": entry.name, "kind": "dir", "path": str(entry), "out_dir": out_dir, "weights": weights, "save_prob": save_prob})
        elif entry.is_file():
            low = entry.name.lower()
            if low.endswith(".zip"):
                tasks.append({"seq_id": entry.stem, "kind": "zip", "path": str(entry), "out_dir": out_dir, "weights": weights, "save_prob": save_prob})
            elif low.endswith((".tif", ".tiff")):
                tasks.append({"seq_id": entry.stem, "kind": "file", "path": str(entry), "out_dir": out_dir, "weights": weights, "save_prob": save_prob})
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict filament masks (Track A)")
    parser.add_argument("--input", type=str, default=None, help="Directory with sequences (stack.tif / Sxxxx.zip) or a single TIFF/ZIP")
    parser.add_argument("--output", type=str, default=None, help="Output directory (default depends on mode)")
    parser.add_argument("--split", type=str, default=None, choices=["train", "val", "test"], help="Predict sequences from configs/split.json")
    parser.add_argument("--real", action="store_true", help="Predict the real Zenodo sequence")
    parser.add_argument("--weights", type=str, default=str(REPO_ROOT / "weights" / "pixel_classifier.joblib"))
    parser.add_argument("--split-json", type=str, default=str(REPO_ROOT / "configs" / "split.json"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--save-prob", action="store_true", help="Also save uint8 probability stacks (*_prob.tif)")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of sequences (debug)")
    args = parser.parse_args()

    modes = sum(bool(x) for x in (args.split, args.real, args.input))
    if modes != 1:
        parser.error("Specify exactly one of --split, --real or --input")

    tasks: List[Dict] = []
    if args.split:
        try:
            from .data import load_split, ensure_output_dirs, REAL_SEQ_ID
        except ImportError:
            from data import load_split, ensure_output_dirs, REAL_SEQ_ID

        split = load_split(args.split_json)
        ids = list(split.get(args.split, []))
        out_dir = Path(args.output) if args.output else (REPO_ROOT / "outputs" / "predictions" / args.split)
        for sid in ids:
            tasks.append({"seq_id": sid, "kind": "extracted", "path": str(REPO_ROOT / "data" / "extracted" / sid), "out_dir": str(out_dir), "weights": args.weights, "save_prob": bool(args.save_prob)})
    elif args.real:
        try:
            from .data import ensure_output_dirs, REAL_SEQ_ID
        except ImportError:
            from data import ensure_output_dirs, REAL_SEQ_ID

        out_dir = Path(args.output) if args.output else (REPO_ROOT / "outputs" / "predictions" / "real")
        tasks.append({"seq_id": REAL_SEQ_ID, "kind": "real", "path": "", "out_dir": str(out_dir), "weights": args.weights, "save_prob": bool(args.save_prob)})
    else:
        out_dir = Path(args.output) if args.output else (REPO_ROOT / "outputs" / "predictions" / "custom")
        tasks = discover_input_tasks(args.input, out_dir, args.weights, bool(args.save_prob))

    if args.limit is not None:
        tasks = tasks[: int(args.limit)]
    if not tasks:
        raise SystemExit("No sequences to process")
    if not Path(args.weights).exists():
        raise SystemExit(f"Model bundle not found: {args.weights}. Run src/train.py first.")

    print(f"Sequences: {len(tasks)}; weights: {args.weights}; save_prob: {args.save_prob}")
    t0 = time.time()
    workers = max(1, min(int(args.workers), len(tasks)))
    results: List[Dict] = []
    if workers == 1:
        for task in tasks:
            res = _predict_one(task)
            results.append(res)
            print(f"  {res['seq_id']}: shape={res['shape']} fg={res['foreground_fraction']:.4f} {res['seconds']}s -> {res['pred_path']}")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_predict_one, tasks):
                results.append(res)
                print(f"  {res['seq_id']}: shape={res['shape']} fg={res['foreground_fraction']:.4f} {res['seconds']}s -> {res['pred_path']}")
    print(f"Done: {len(results)} sequences in {time.time() - t0:.1f}s")
    out_dir_common = Path(tasks[0]["out_dir"])
    summary_path = out_dir_common / "predict_summary.json"
    try:
        summary_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:  # pragma: no cover
        print(f"Warning: could not write {summary_path}: {exc}")


if __name__ == "__main__":
    main()
