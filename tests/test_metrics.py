from math import comb

import pytest

from codetune.metrics import mean_pass_at_k, pass_at_k


@pytest.mark.parametrize("n,c,k", [(10, 3, 1), (10, 3, 5), (20, 1, 10), (5, 0, 1), (7, 7, 3)])
def test_matches_the_combinatorial_formula(n, c, k):
    expected = 1 - comb(n - c, k) / comb(n, k)
    assert pass_at_k(n, c, k) == pytest.approx(expected)


def test_pass_at_1_is_the_fraction_correct():
    assert pass_at_k(10, 4, 1) == pytest.approx(0.4)


def test_certain_when_failures_are_fewer_than_k():
    assert pass_at_k(10, 8, 3) == 1.0


def test_rejects_k_larger_than_n():
    with pytest.raises(ValueError):
        pass_at_k(3, 1, 5)


def test_mean_over_problems():
    assert mean_pass_at_k([(1, 1), (1, 0)], 1) == pytest.approx(0.5)
