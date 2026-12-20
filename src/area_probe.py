"""Probe the actual size filter on artificial component geometries."""
import numpy as np
from src.ml_model import postprocess_binary
from src.metrics import binary_metrics


def masks():
    truth = np.zeros((32, 96), dtype=bool)
    truth[10, 5:86] = True
    yield "intact", truth.copy(), truth
    broken = truth.copy()
    broken[10, 45] = False
    yield "gap", broken, truth
    isolated = truth.copy()
    isolated[12, 10:30] = True
    yield "isolated", isolated, truth
    touching = truth.copy()
    touching[11:31, 86] = True
    yield "diagonal", touching, truth


def evaluate(prediction, truth, size):
    mask = postprocess_binary(prediction, min_size=size, closing_radius=0)
    return binary_metrics(mask, truth)


if __name__ == "__main__":
    for label, prediction, truth in masks():
        for size in (0, 30, 50):
            result = evaluate(prediction, truth, size)
            print(label, size, round(result["dice"], 5))
