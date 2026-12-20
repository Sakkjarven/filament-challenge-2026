"""Compare validation settings at fixed threshold using stored grid scores."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def settings(tuning, split):
    ids = tuning["sequences"]
    if (tuning["split"] != "val" or sorted(ids) != sorted(split["val"])
            or tuning["n_frames"] != 30 * len(ids)):
        raise ValueError("Expected validation recordings only")
    raw = tuning["stage1_thresholds"]
    best_raw = max(raw, key=lambda row: (row["dice"], row["micro_dice"]))
    final = tuning["best_postprocess"]
    threshold = final["threshold"]
    yield "raw optimum", best_raw
    yield "raw matched", next(r for r in raw if r["threshold"] == threshold)
    grid = {(r["threshold"], r["min_size"], r["closing_radius"]): r
            for r in tuning["stage2_top20"]}
    for size, radius in [(30, 0), (50, 0), (80, 0), (50, 1), (50, 2)]:
        yield f"size={size} radius={radius}", grid[threshold, size, radius]


if __name__ == "__main__":
    tune = json.loads((ROOT / "docs/experiments/results/tune_val.json").read_text())
    split = json.loads((ROOT / "configs/split.json").read_text())
    for name, row in settings(tune, split):
        print(name, *(f"{m}={row[m]:.5f}" for m in ("threshold", "dice", "precision", "recall")))
