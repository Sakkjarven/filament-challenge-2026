"""Summarise sustained low Dice without joining unrelated recordings."""
from itertools import groupby

if __package__:
    from .audit_results import read_table, paired
else:
    from audit_results import read_table, paired


def episodes(scores, cutoff):
    """Inclusive zero-based intervals strictly below cutoff."""
    for low, run in groupby(enumerate(scores), key=lambda item: item[1] < cutoff):
        if low:
            ids = [i for i, _ in run]
            yield ids[0], ids[-1]


def analyse(frames, recordings, split, cutoff):
    rows = []
    for s, seq in sorted(recordings):
        if s != split:
            continue
        scores = [float(frames[s, seq, str(i)]["dice"]) for i in range(30)]
        for start, end in episodes(scores, cutoff):
            rows.append((end - start + 1, seq, start, end))
    return sorted(rows, reverse=True)


if __name__ == "__main__":
    model, _ = paired()
    data = read_table("per_frame_mlp", ("split", "sequence", "frame"))
    for split in ("val", "test"):
        for cutoff in (0.89, 0.90, 0.91):
            runs = analyse(data, model, split, cutoff)
            count = sum(r[0] for r in runs)
            long_count = sum(r[0] for r in runs if r[0] >= 3)
            print(split, cutoff, "frames", count, "in runs >=3", long_count,
                  "episodes", len(runs), "longest (length, id, first, last)", runs[:3])
