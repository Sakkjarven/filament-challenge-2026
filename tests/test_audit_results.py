"""Regression checks for the archived evaluation, independent of model training."""
import pytest

from src import audit_results as audit


def test_saved_scores():
    mlp, base = audit.paired()
    audit.frame_analysis(mlp)
    for split in ("val", "test"):
        audit.compare(mlp, base, split)
    assert all(float(row["dice"]) > float(base[k]["dice"]) for k, row in mlp.items())


def test_inconsistent_average():
    mlp, _ = audit.paired()
    mlp["test", "S0026"]["dice"] = "0.5"
    with pytest.raises(ValueError, match="Mean mismatch"):
        audit.frame_analysis(mlp)


@pytest.mark.parametrize("content", ["A,0.1\nA,0.2", "A,nan", "A,1.1"])
def test_reject_invalid_table(tmp_path, monkeypatch, content):
    monkeypatch.setattr(audit, "RESULTS", tmp_path)
    monkeypatch.setattr(audit, "METRICS", ("dice",))
    (tmp_path / "scores.csv").write_text("sequence,dice\n" + content, encoding="utf-8")
    with pytest.raises(ValueError):
        audit.read_table("scores", ("sequence",))
