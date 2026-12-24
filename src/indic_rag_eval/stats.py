"""Metrics and uncertainty."""

import numpy as np


def recall_at(ranking: list[str], gold: str, k: int) -> float:
    return float(gold in ranking[:k])


def reciprocal_rank(ranking: list[str], gold: str) -> float:
    return 1 / (ranking.index(gold) + 1) if gold in ranking else 0.0


def bootstrap_interval(
    values: list[float], samples: int = 10_000, seed: int = 0
) -> tuple[float, float]:
    """95% interval for the mean, from resampling the questions with replacement.

    For a comparison, pass the per-question differences. That keeps each question paired
    with its own translation, so hard questions do not add noise.
    """
    data = np.asarray(values, dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(data), size=(samples, len(data)))
    low, high = np.percentile(data[picks].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def cohens_kappa(a: list[bool], b: list[bool]) -> float:
    """Agreement between two graders, corrected for agreement by chance."""
    if len(a) != len(b) or not a:
        raise ValueError("Both graders must label the same non-empty set of answers")
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / len(a)
    rate_a, rate_b = sum(a) / len(a), sum(b) / len(b)
    chance = rate_a * rate_b + (1 - rate_a) * (1 - rate_b)
    return 1.0 if chance == 1 else (observed - chance) / (1 - chance)
