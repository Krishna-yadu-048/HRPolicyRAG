"""Rates with honest uncertainty. Tasks are resampled, not single runs,
because repeated runs of one task are not independent."""

import random
from math import comb

_ROUNDS = 5000


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def interval(per_task: list[float], seed: int = 7) -> tuple[float, float]:
    """95% bootstrap interval for the mean over tasks."""
    if not per_task:
        return (0.0, 0.0)
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(per_task, k=len(per_task))) for _ in range(_ROUNDS))
    return means[int(0.025 * _ROUNDS)], means[int(0.975 * _ROUNDS) - 1]


def pass_hat_k(successes: list[tuple[int, int]], k: int) -> float:
    """Chance that k runs of a task ALL succeed, averaged over tasks.

    successes: (succeeded, runs) per task. Formula from tau-bench,
    https://arxiv.org/abs/2406.12045"""
    usable = [(c, n) for c, n in successes if n >= k]
    return mean(comb(c, k) / comb(n, k) for c, n in usable)


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))] if ordered else 0.0
