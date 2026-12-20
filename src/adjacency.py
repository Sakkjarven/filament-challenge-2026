"""Compare adjacent low-Dice pairs to an exact within-record shuffle mean."""
from itertools import pairwise
from src.audit_results import paired, read_table


def pairs(values, cutoff):
    low = [x < cutoff for x in values]
    k = sum(low)
    observed = sum(a and b for a, b in pairwise(low))
    expected = k * (k - 1) / len(low) if low else 0.0
    return observed, expected


if __name__ == "__main__":
    model, _ = paired()
    frames = read_table("per_frame_mlp", ("split", "sequence", "frame"))
    for split in ("val", "test"):
        for cutoff in (0.89, 0.90, 0.91):
            results = [pairs([float(frames[s, seq, str(i)]["dice"]) for i in range(30)], cutoff)
                       for s, seq in model if s == split]
            print(split, cutoff, "observed", sum(a for a, _ in results),
                  "expected", round(sum(b for _, b in results), 3))
