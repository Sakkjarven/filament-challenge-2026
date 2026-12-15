"""Train the pixel classifier for filament segmentation (Track A).

Usage (from the repository root):
    python src/train.py --config configs/segmentation.json \
        --split configs/split.json --out weights/pixel_classifier.joblib

Training uses only sequences listed in the `train` split. Validation sequences
are never used here; they are used by `src/tune.py` to choose the probability
threshold and morphological post-processing.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

try:
    from .features import DEFAULT_FEATURE_CONFIG
    from .ml_model import (
        DEFAULT_MODEL_CONFIG,
        DEFAULT_POSTPROCESS,
        DEFAULT_SAMPLING,
        make_classifier,
        save_bundle,
    )
except ImportError:  # script mode
    from features import DEFAULT_FEATURE_CONFIG
    from ml_model import (
        DEFAULT_MODEL_CONFIG,
        DEFAULT_POSTPROCESS,
        DEFAULT_SAMPLING,
        make_classifier,
        save_bundle,
    )


def load_config(path: str | Path | None) -> Dict:
    cfg = {
        "model_type": "hgb",
        "features": dict(DEFAULT_FEATURE_CONFIG),
        "model": dict(DEFAULT_MODEL_CONFIG),
        "sampling": dict(DEFAULT_SAMPLING),
        "postprocess": dict(DEFAULT_POSTPROCESS),
    }
    if path is None:
        default = REPO_ROOT / "configs" / "segmentation_mlp.json"
        if not default.exists():
            default = REPO_ROOT / "configs" / "segmentation.json"
        if default.exists():
            path = default
    if path is not None and Path(path).exists():
        user = json.loads(Path(path).read_text(encoding="utf-8"))
        if "model_type" in user:
            cfg["model_type"] = str(user["model_type"]).lower()
        for section in ("features", "model", "sampling", "postprocess"):
            if section in user and isinstance(user[section], dict):
                cfg[section].update(user[section])
    return cfg


def build_model(cfg: Dict):
    """Build the classifier requested by cfg['model_type']."""
    model_type = str(cfg.get("model_type", "hgb")).lower()
    if model_type == "hgb":
        return make_classifier(cfg["model"])
    if model_type == "mlp":
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        m = cfg["model"]
        hidden = m.get("hidden_layers", [64, 32])
        if isinstance(hidden, str):
            hidden = [int(x) for x in hidden.split(",") if x.strip()]
        hidden = tuple(int(x) for x in hidden)
        clf = MLPClassifier(
            hidden_layer_sizes=hidden,
            activation=m.get("activation", "relu"),
            solver=m.get("solver", "adam"),
            alpha=float(m.get("alpha", 1e-4)),
            batch_size=int(m.get("batch_size", 1024)),
            learning_rate_init=float(m.get("learning_rate_init", 1e-3)),
            max_iter=int(m.get("max_iter", 120)),
            early_stopping=bool(m.get("early_stopping", True)),
            validation_fraction=float(m.get("validation_fraction", 0.1)),
            n_iter_no_change=int(m.get("n_iter_no_change", 10)),
            random_state=int(m.get("random_state", 42)),
            verbose=bool(m.get("verbose", False)),
        )
        return make_pipeline(StandardScaler(), clf)
    raise ValueError(f"Unknown model_type: {model_type!r} (expected 'hgb' or 'mlp')")


def _seq_seed(base_seed: int, seq_id: str) -> int:
    nums = re.findall(r"\d+", seq_id)
    tag = int(nums[-1]) if nums else sum(ord(c) for c in seq_id)
    return int(base_seed) * 100003 + tag


def _sample_sequence(task: Tuple[str, Dict, Dict, int]) -> Tuple[np.ndarray, np.ndarray]:
    """Worker: sample pixels from one training sequence."""
    seq_id, feature_cfg, sampling_cfg, seed = task
    try:
        from .data import load_mask, load_stack
        from .features import extract_features
        from .ml_model import sample_frame_pixels
    except ImportError:
        from data import load_mask, load_stack
        from features import extract_features
        from ml_model import sample_frame_pixels

    stack = load_stack(seq_id)
    mask = load_mask(seq_id)
    if stack.shape != mask.shape:
        raise ValueError(f"{seq_id}: stack {stack.shape} != mask {mask.shape}")

    rng = np.random.default_rng(seed)
    t = stack.shape[0]
    n_frames = min(int(sampling_cfg.get("frames_per_sequence", 15)), t)
    frames = np.sort(rng.choice(t, size=n_frames, replace=False))

    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    for fi in frames:
        feats = extract_features(stack[int(fi)], feature_cfg)
        x, y = sample_frame_pixels(
            feats,
            mask[int(fi)],
            rng,
            pos_per_frame=int(sampling_cfg.get("pos_per_frame", 120)),
            neg_per_frame=int(sampling_cfg.get("neg_per_frame", 240)),
            hard_neg_fraction=float(sampling_cfg.get("hard_neg_fraction", 0.5)),
            ring_radius=int(sampling_cfg.get("ring_radius", 4)),
        )
        if x.size:
            xs.append(x)
            ys.append(y)
    if not xs:
        return np.empty((0, 0), dtype=np.float32), np.empty((0,), dtype=np.uint8)
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train pixel classifier (Track A)")
    parser.add_argument("--config", type=str, default=str(REPO_ROOT / "configs" / "segmentation_mlp.json"))
    parser.add_argument("--split", type=str, default=str(REPO_ROOT / "configs" / "split.json"))
    parser.add_argument("--out", type=str, default=str(REPO_ROOT / "weights" / "pixel_classifier.joblib"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frames-per-seq", type=int, default=None, help="Override sampling.frames_per_sequence")
    parser.add_argument("--max-iter", type=int, default=None, help="Override model.max_iter")
    parser.add_argument("--cache", type=str, default=None, help="Optional .npz cache for sampled X/y")
    args = parser.parse_args()

    try:
        from .data import load_split, ensure_output_dirs
    except ImportError:
        from data import load_split, ensure_output_dirs

    cfg = load_config(args.config)
    if args.frames_per_seq is not None:
        cfg["sampling"]["frames_per_sequence"] = int(args.frames_per_seq)
    if args.max_iter is not None:
        cfg["model"]["max_iter"] = int(args.max_iter)

    split = load_split(args.split)
    train_ids: List[str] = list(split["train"])
    if not train_ids:
        raise SystemExit("No training sequences in split")

    print(f"Training sequences: {len(train_ids)}; workers: {args.workers}")
    print(f"Model type: {cfg.get('model_type', 'hgb')}")
    print(f"Feature config: {cfg['features']}")
    print(f"Model config: {cfg['model']}")
    print(f"Sampling: {cfg['sampling']}")

    cache_path = Path(args.cache) if args.cache else None
    t_sample = 0.0
    if cache_path is not None and cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        X = data["X"].astype(np.float32, copy=False)
        y = data["y"].astype(np.uint8, copy=False)
        print(f"Loaded cache: {cache_path} X={X.shape} positives={int(y.sum())}")
    else:
        tasks = [
            (sid, cfg["features"], cfg["sampling"], _seq_seed(args.seed, sid))
            for sid in train_ids
        ]
        t0 = time.time()
        xs: List[np.ndarray] = []
        ys: List[np.ndarray] = []
        workers = max(1, min(int(args.workers), len(tasks)))
        if workers == 1:
            for task in tasks:
                x, y = _sample_sequence(task)
                if x.size:
                    xs.append(x)
                    ys.append(y)
                    print(f"  sampled {task[0]}: {len(y)} pixels, positives {int(y.sum())}")
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for task, (x, y) in zip(tasks, ex.map(_sample_sequence, tasks)):
                    if x.size:
                        xs.append(x)
                        ys.append(y)
                        print(f"  sampled {task[0]}: {len(y)} pixels, positives {int(y.sum())}")
        if not xs:
            raise SystemExit("No training pixels sampled; check data and sampling config")
        X = np.concatenate(xs, axis=0).astype(np.float32, copy=False)
        y = np.concatenate(ys, axis=0).astype(np.uint8, copy=False)
        t_sample = time.time() - t0
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                cache_path,
                X=X,
                y=y,
                train_ids=np.asarray(train_ids),
                feature_config=np.asarray(json.dumps(cfg["features"], sort_keys=True)),
                sampling=np.asarray(json.dumps(cfg["sampling"], sort_keys=True)),
            )
            print(f"Saved cache: {cache_path}")
    if len(np.unique(y)) < 2:
        raise SystemExit("Training sample contains only one class; check masks and sampling")
    print(f"Sampled X={X.shape}, y={y.shape}, positives={int(y.sum())} ({y.mean():.3f})")

    t1 = time.time()
    clf = build_model(cfg)
    clf.fit(X, y)
    t_fit = time.time() - t1
    print(f"Fitted {cfg.get('model_type', 'hgb')} model in {t_fit:.1f}s")

    bundle = {
        "model": clf,
        "model_type": cfg.get("model_type", "hgb"),
        "feature_config": cfg["features"],
        "model_config": cfg["model"],
        "sampling": cfg["sampling"],
        "postprocess": cfg["postprocess"],
        "meta": {
            "train_sequences": train_ids,
            "n_train_sequences": len(train_ids),
            "n_samples": int(X.shape[0]),
            "n_positive": int(y.sum()),
            "seed": int(args.seed),
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "sklearn_version": __import__("sklearn").__version__,
            "feature_names": None,
        },
    }
    try:
        from .features import feature_names
    except ImportError:
        from features import feature_names

    bundle["meta"]["feature_names"] = feature_names(cfg["features"])
    out = save_bundle(args.out, bundle)
    ensure_output_dirs()
    train_summary = {
        "out": str(out),
        "model_type": cfg.get("model_type", "hgb"),
        "size_bytes": out.stat().st_size,
        "train_sequences": train_ids,
        "n_samples": int(X.shape[0]),
        "n_positive": int(y.sum()),
        "positive_fraction": float(y.mean()),
        "sampling_seconds": round(t_sample, 2),
        "fit_seconds": round(t_fit, 2),
        "model_config": cfg["model"],
        "feature_config": cfg["features"],
        "sampling": cfg["sampling"],
        "postprocess_at_train_time": cfg["postprocess"],
        "trained_at": bundle["meta"]["trained_at"],
    }
    metrics_dir = REPO_ROOT / "outputs" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "train_summary.json").write_text(
        json.dumps(train_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved bundle: {out} ({out.stat().st_size/1024:.1f} KiB)")
    print(f"Train summary: {metrics_dir / 'train_summary.json'}")


if __name__ == "__main__":
    main()
