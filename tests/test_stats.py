import pytest

from indic_rag_eval.stats import bootstrap_interval, cohens_kappa, reciprocal_rank


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "b"], "b") == 0.5
    assert reciprocal_rank(["a"], "z") == 0


def test_interval_contains_the_mean_and_is_repeatable():
    values = [1.0] * 30 + [0.0] * 10
    low, high = bootstrap_interval(values)
    assert low < 0.75 < high
    assert (low, high) == bootstrap_interval(values)


def test_kappa():
    assert cohens_kappa([True, False], [True, False]) == 1
    # 50% raw agreement on balanced labels is what chance gives.
    assert cohens_kappa([True, True, False, False], [True, False, True, False]) == 0
    with pytest.raises(ValueError):
        cohens_kappa([], [])
