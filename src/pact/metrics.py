"""Official metrics (as published on Codabench) plus paired group bootstrap."""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Callable, Sequence


def mae(gold: Sequence[int], pred: Sequence[int]) -> float:
    return sum(abs(g - p) for g, p in zip(gold, pred, strict=True)) / len(gold)


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def mean_jaccard(gold, pred) -> float:
    return sum(jaccard(g, p) for g, p in zip(gold, pred, strict=True)) / len(gold)


def per_class_f1(gold: Sequence[str], pred: Sequence[str]) -> dict[str, float]:
    tp, fp, fn = defaultdict(int), defaultdict(int), defaultdict(int)
    for g, p in zip(gold, pred, strict=True):
        if g == p:
            tp[g] += 1
        else:
            fp[p] += 1
            fn[g] += 1
    out = {}
    for c in sorted(set(gold)):
        denom = 2 * tp[c] + fp[c] + fn[c]
        out[c] = (2 * tp[c] / denom) if denom else 0.0
    return out


def macro_f1(gold: Sequence[str], pred: Sequence[str]) -> float:
    """Codabench ST3 convention: average over classes present in the GOLD reference only;
    predicting an absent class is simply an error; undefined F1 counts as zero."""
    f1 = per_class_f1(gold, pred)
    return sum(f1.values()) / len(f1)


def confusion(gold, pred, labels) -> list[list[int]]:
    idx = {l: i for i, l in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for g, p in zip(gold, pred, strict=True):
        m[idx[g]][idx[p]] += 1
    return m


def group_bootstrap_diff(
    groups: Sequence[str],
    metric: Callable[[list[int]], float],
    n: int = 10_000,
    seed: int = 2027,
) -> tuple[float, float, float]:
    """Percentile CI for a metric computed on resampled scenario groups.

    ``metric`` receives a list of example indices and returns a scalar (e.g. the
    difference in macro-F1 between two systems on those indices). Returns
    (point, lo95, hi95).
    """
    by_group: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        by_group[g].append(i)
    keys = list(by_group)
    rng = random.Random(seed)
    point = metric(list(range(len(groups))))
    stats = []
    for _ in range(n):
        idx = [i for k in rng.choices(keys, k=len(keys)) for i in by_group[k]]
        stats.append(metric(idx))
    stats.sort()
    return point, stats[int(0.025 * n)], stats[int(0.975 * n) - 1]
