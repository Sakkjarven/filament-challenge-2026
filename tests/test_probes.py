from itertools import permutations
from statistics import mean

import pytest
from src.adjacency import pairs
from src.area_probe import evaluate, masks


@pytest.mark.parametrize("scores", [
    [.90], [.8, .8, .8], [.8, .91, .8, .90, .7], [.9, .9],
])
def test_shuffle_mean(scores):
    _, expected = pairs(scores, .90)
    observed = [sum(a < .90 and b < .90 for a, b in zip(p, p[1:]))
                for p in permutations(scores)]
    assert expected == pytest.approx(mean(observed))


def test_order_matters():
    assert pairs([.8, .8, .9, .9], .9) == (1, .5)
    assert pairs([.8, .9, .8, .9], .9) == (0, .5)


@pytest.mark.parametrize("case,expected", [
    ("intact", 1), ("gap", 0), ("isolated", 1), ("diagonal", 162 / 182),
])
def test_size_filter(case, expected):
    pred, truth = next((p, t) for name, p, t in masks() if name == case)
    assert evaluate(pred, truth, 50)["dice"] == pytest.approx(expected)
    if case == "gap":
        assert evaluate(pred, truth, 30)["dice"] == pytest.approx(160 / 161)
