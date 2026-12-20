"""Independent consistency checks on published Track A tables, without raw TIFFs."""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs/experiments/results"
METRICS = ("dice", "iou", "precision", "recall")


def read_table(name, fields):
    with (RESULTS / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    indexed = {tuple(r[k] for k in fields): r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate key in {name}")
    for row in rows:
        if any(not 0 <= float(row[k]) <= 1 for k in METRICS):
            raise ValueError(f"Invalid metric in {name}: {row}")
    return indexed


def paired():
    split = json.loads((ROOT / "configs/split.json").read_text(encoding="utf-8"))
    ids = split["train"] + split["val"] + split["test"]
    if len(set(ids)) != 72 or len(ids) != 72 or len(split["train"]) != 54:
        raise ValueError("Unexpected split or repeated recording")
    keys = {(s, seq) for s in ("val", "test") for seq in split[s]}
    tables = []
    for method in ("mlp", "classical"):
        rows = read_table("per_sequence_" + method, ("split", "sequence"))
        if rows.keys() != keys:
            raise ValueError(f"Unexpected recordings for {method}")
        for (s, seq), row in rows.items():
            meta = split["meta"][seq]
            if (meta["split"] != s or int(row["n_frames"]) != 30
                    or int(row["cell_snr"]) != meta["cell_snr"]
                    or int(row["cell_density"]) != meta["cell_density"]):
                raise ValueError(f"Metadata mismatch for {seq}")
        tables.append(rows)
    return tables


def compare(mlp, base, split):
    keys = sorted(k for k in mlp if k[0] == split)
    if len(keys) != 9:
        raise ValueError("Expected nine recordings")
    for metric in METRICS:
        delta = [float(mlp[k][metric]) - float(base[k][metric]) for k in keys]
        loo = [mean(delta[:i] + delta[i+1:]) for i in range(len(keys))]
        print(f"{split} {metric}: wins={sum(d > 0 for d in delta)}/9 "
              f"mean={mean(delta):+.5f} median={median(delta):+.5f} "
              f"leave-one-out=[{min(loo):+.5f}, {max(loo):+.5f}]")


def frame_analysis(mlp):
    frames = read_table("per_frame_mlp", ("split", "sequence", "frame"))
    if frames.keys() != {(*k, str(i)) for k in mlp for i in range(30)}:
        raise ValueError("Expected frames 0..29 of each recording")
    for key, row in mlp.items():
        for metric in METRICS:
            avg = mean(float(frames[*key, str(i)][metric]) for i in range(30))
            if abs(avg - float(row[metric])) > 1e-8:
                raise ValueError(f"Mean mismatch for {key} {metric}")
    for s in ("val", "test"):
        for snr in ("6", "12", "20"):
            rows = [r for k, r in mlp.items() if k[0] == s and r["cell_snr"] == snr]
            if Counter(r["cell_density"] for r in rows) != Counter(["20", "40", "60"]):
                raise ValueError("Unexpected density distribution")
            print(s, "SNR", snr, *(f"{m}={mean(float(r[m]) for r in rows):.5f}"
                                    for m in ("dice", "precision", "recall")))
        worst = sorted((k for k in frames if k[0] == s),
                       key=lambda k: (float(frames[k]["dice"]), k))[:10]
        print(s, "bottom 10 by recording", dict(Counter(k[1] for k in worst)))
        print("lowest", frames[worst[0]])


if __name__ == "__main__":
    model, baseline = paired()
    for subset in ("val", "test"):
        compare(model, baseline, subset)
    frame_analysis(model)
