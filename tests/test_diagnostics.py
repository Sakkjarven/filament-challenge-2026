import json
import pytest

from src.audit_results import ROOT, RESULTS, paired, read_table
from src.temporal_errors import episodes, analyse
from src.validation_effects import settings


@pytest.mark.parametrize("values,expected", [
    ([], []), ([.90], []), ([.88, .89, .90, .87], [(0, 1), (3, 3)]),
    ([.91, .89, .88], [(1, 2)]),
])
def test_inclusive_intervals(values, expected):
    assert list(episodes(values, .90)) == expected


def test_boundaries():
    data = {("val", seq, str(i)): {"dice": "0.8"}
            for seq in ("A", "B") for i in range(30)}
    runs = analyse(data, [("val", "A"), ("val", "B")], "val", .90)
    assert sorted(runs) == [(30, "A", 0, 29), (30, "B", 0, 29)]


def test_test_intervals():
    rows = read_table("per_frame_mlp", ("split", "sequence", "frame"))
    model, _ = paired()
    runs = analyse(rows, model, "test", .90)
    assert runs[0] == (20, "S0054", 9, 28)
    assert sum(r[0] for r in runs) == 58
    assert sum(r[0] for r in runs if r[0] >= 3) == 44


def test_validation_only():
    tune = json.loads((RESULTS / "tune_val.json").read_text(encoding="utf8"))
    split = json.loads((ROOT / "configs/split.json").read_text(encoding="utf8"))
    rows = dict(settings(tune, split))
    best = rows["size=50 radius=0"]
    assert best["dice"] == tune["best_metrics"]["dice"]
    assert best["threshold"] == rows["raw matched"]["threshold"]
    assert rows["raw optimum"]["threshold"] == .70
    tune["sequences"][0] = split["test"][0]
    with pytest.raises(ValueError):
        list(settings(tune, split))
