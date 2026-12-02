"""Tests for the list decoding experiment."""

import math

import numpy as np
import pytest

from experiments import list_decoding as exp
from experiments import random_damage
from rs import list_decoder as ld


def binomial_up_to(n, p, limit):
    return sum(math.comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(limit + 1))


@pytest.mark.parametrize("level", ["L", "M", "Q", "H"])
@pytest.mark.parametrize("p", [0.0, 0.01, 0.05])
def test_list_success_uses_the_list_radius(level, p):
    n_parity = random_damage.PARITY_SYMBOLS[level]
    k = 26 - n_parity
    p_s = 1 - (1 - p) ** 8
    expected = binomial_up_to(26, p_s, ld.radius(26, k))
    assert exp.list_success_probability(26, n_parity, p) == pytest.approx(expected)


def test_list_success_is_at_least_unique_success():
    for n_parity in random_damage.PARITY_SYMBOLS.values():
        for p in np.linspace(0, 0.1, 11):
            assert exp.list_success_probability(26, n_parity, p) >= (
                random_damage.success_probability(26, n_parity, p) - 1e-12
            )


def test_simulate_counts_every_trial_once():
    rng = np.random.default_rng(1)
    result = exp.simulate(26, 17, 0.04, 20, rng)
    assert result["in_list"] + result["missed"] == 20
    assert result["unique"] <= result["in_list"]
    assert sum(result["list_sizes"].values()) == 20


def test_simulate_is_reproducible():
    a = exp.simulate(26, 13, 0.03, 15, np.random.default_rng(5))
    b = exp.simulate(26, 13, 0.03, 15, np.random.default_rng(5))
    assert a == b
