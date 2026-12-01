"""Tests for the random damage experiment."""

import itertools
import math

import numpy as np
import pytest

from experiments import random_damage as rd

SEED = 20260105


def rng():
    return np.random.default_rng(SEED)


# --- theory ---------------------------------------------------------------


@pytest.mark.parametrize(("p", "expected"), [(0, 0), (1, 1), (0.5, 255 / 256)])
def test_symbol_error_probability(p, expected):
    assert rd.symbol_error_probability(p) == pytest.approx(expected)


def test_success_is_certain_without_damage_and_impossible_with_total_damage():
    assert rd.success_probability(26, 10, 0) == pytest.approx(1)
    assert rd.success_probability(26, 10, 1) == pytest.approx(0)


def test_success_probability_matches_enumeration_of_error_patterns():
    # n = 6 with 4 parity symbols corrects t = 2 errors.
    p_s = rd.symbol_error_probability(0.03)
    expected = sum(
        math.prod(p_s if bad else 1 - p_s for bad in pattern)
        for pattern in itertools.product([0, 1], repeat=6)
        if sum(pattern) <= 2
    )
    assert rd.success_probability(6, 4, 0.03) == pytest.approx(expected)


def test_odd_parity_symbol_does_not_help():
    assert rd.success_probability(26, 11, 0.02) == rd.success_probability(26, 10, 0.02)


# --- damage ---------------------------------------------------------------


def test_no_damage_leaves_the_word_unchanged():
    assert rd.damage([0, 7, 255], 0, rng()) == [0, 7, 255]


def test_total_damage_flips_every_module():
    assert rd.damage([0, 0b1010_0110, 255], 1, rng()) == [255, 0b0101_1001, 0]


def test_flipped_modules_have_the_requested_frequency():
    damaged = rd.damage([0] * 100_000, 0.1, rng())
    flips = sum(symbol.bit_count() for symbol in damaged)
    assert flips / 800_000 == pytest.approx(0.1, abs=0.002)


def test_every_bit_of_a_symbol_is_damaged_equally_often():
    damaged = np.array(rd.damage([0] * 100_000, 0.1, rng()))
    for bit in range(8):
        assert np.mean((damaged >> bit) & 1) == pytest.approx(0.1, abs=0.005)


# --- simulation -----------------------------------------------------------


def test_every_trial_is_counted_once():
    outcome = rd.simulate(26, 10, 0.03, 200, rng())
    assert sum(outcome) == 200


def test_undamaged_words_are_always_decoded():
    assert rd.simulate(26, 10, 0, 50, rng()) == (50, 0, 0)


def test_same_seed_gives_the_same_outcome():
    first = rd.simulate(26, 10, 0.03, 200, rng())
    assert rd.simulate(26, 10, 0.03, 200, rng()) == first


def test_random_words_are_often_decoded_to_the_wrong_codeword():
    # p = 1/2 gives uniformly random words. The fraction inside some decoding
    # sphere of the (255, 251) code is (1 + 255*255 + C(255,2)*255^2) / 256^4.
    spheres = (1 + 255 * 255 + math.comb(255, 2) * 255**2) / 256**4
    outcome = rd.simulate(255, 4, 0.5, 1000, rng())
    assert outcome.correct == 0
    assert outcome.wrong / 1000 == pytest.approx(spheres, abs=0.07)


@pytest.mark.parametrize("n_parity", [7, 10, 13, 17])
def test_simulation_agrees_with_theory(n_parity):
    trials, p = 2000, 0.03
    expected = rd.success_probability(26, n_parity, p)
    observed = rd.simulate(26, n_parity, p, trials, rng()).correct / trials
    assert abs(observed - expected) < 4 * math.sqrt(expected * (1 - expected) / trials)


# --- confidence interval --------------------------------------------------


@pytest.mark.parametrize(
    ("successes", "trials", "low", "high"),
    [(50, 100, 0.4038, 0.5962), (0, 10, 0, 0.2775), (10, 10, 0.7225, 1)],
)
def test_wilson_interval(successes, trials, low, high):
    assert rd.wilson_interval(successes, trials) == pytest.approx((low, high), abs=1e-4)
