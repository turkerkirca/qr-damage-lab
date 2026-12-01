"""Tests for the burst damage experiment."""

import itertools
import math

import numpy as np
import pytest

from experiments import burst_damage as bd
from qr import layout

SEED = 20260106
SIZE = 33


def rng():
    return np.random.default_rng(SEED)


# --- shapes ---------------------------------------------------------------


def test_stain_is_a_square_inside_the_symbol():
    for side in (0, 1, 5, 33):
        for _ in range(50):
            mask = bd.stain(SIZE, side, rng())
            assert mask.sum() == side * side
            if side:
                rows, cols = np.nonzero(mask)
                assert np.ptp(rows) == np.ptp(cols) == side - 1


def test_stain_reaches_every_corner():
    generator = rng()
    total = sum(bd.stain(SIZE, 30, generator).astype(int) for _ in range(500))
    assert min(total[0, 0], total[0, -1], total[-1, 0], total[-1, -1]) > 0


def test_horizontal_scratch_covers_whole_rows():
    mask = bd.scratch_through(SIZE, width=3, row=10, col=4, angle=0)
    expected = np.zeros((SIZE, SIZE), dtype=bool)
    expected[9:12] = True
    assert (mask == expected).all()


def test_vertical_scratch_covers_whole_columns():
    mask = bd.scratch_through(SIZE, width=1, row=10, col=4, angle=np.pi / 2)
    expected = np.zeros((SIZE, SIZE), dtype=bool)
    expected[:, 4] = True
    assert (mask == expected).all()


def test_diagonal_scratch_covers_the_diagonal():
    mask = bd.scratch_through(SIZE, width=1, row=16, col=16, angle=np.pi / 4)
    assert (mask == np.eye(SIZE, dtype=bool)).all()


# --- from modules to symbols ----------------------------------------------


def test_codeword_hits_follow_the_layout():
    mask = np.zeros((SIZE, SIZE), dtype=bool)
    mask[32, 32] = mask[31, 31] = True  # bits 0 and 3 of the first codeword
    hits = bd.codeword_hits(mask, layout.codeword_modules(4))
    assert hits.shape == (100, 8)
    assert hits[0].tolist() == [True, False, False, True] + [False] * 4
    assert hits.sum() == 2


def test_scattered_hits_have_the_requested_number():
    for count in (0, 1, 100, 800):
        assert bd.scatter(count, (100, 8), rng()).sum() == count


# --- survival -------------------------------------------------------------


def test_interleaving_spreads_a_run_of_symbols_over_the_blocks():
    symbols = np.zeros(100, dtype=bool)
    symbols[10:18] = True
    assert bd.block_errors(symbols, 4, interleaved=True).tolist() == [2, 2, 2, 2]
    assert bd.block_errors(symbols, 4, interleaved=False).tolist() == [8, 0, 0, 0]


def test_survives_exactly_up_to_the_capacity_of_every_block():
    symbols = np.zeros(100, dtype=bool)
    symbols[:8] = True
    assert bd.survives(symbols, 4, 16, interleaved=False)
    symbols[8] = True
    assert not bd.survives(symbols, 4, 16, interleaved=False)
    assert bd.survives(symbols, 4, 16, interleaved=True)


@pytest.mark.parametrize("interleaved", [True, False])
@pytest.mark.parametrize(("n_blocks", "n_parity"), [(2, 18), (2, 26), (4, 16)])
def test_decoding_agrees_with_the_symbol_count(n_blocks, n_parity, interleaved):
    generator = rng()
    seen = set()
    for count in range(0, 80, 3):
        for _ in range(4):
            hits = bd.scatter(count, (100, 8), generator)
            expected = bd.survives(hits.any(axis=1), n_blocks, n_parity, interleaved)
            actual = bd.decodes(hits, n_blocks, n_parity, interleaved, generator)
            assert actual == expected
            seen.add(actual)
    assert seen == {True, False}


def test_decoding_agrees_for_stains_and_scratches():
    generator = rng()
    modules = layout.codeword_modules(4)
    seen = set()
    for size in range(1, 20):
        for mask in (
            bd.stain(SIZE, size, generator),
            bd.scratch(SIZE, size / 2, generator),
        ):
            hits = bd.codeword_hits(mask, modules)
            for interleaved in (True, False):
                expected = bd.survives(hits.any(axis=1), 4, 16, interleaved)
                assert bd.decodes(hits, 4, 16, interleaved, generator) == expected
                seen.add(expected)
    assert seen == {True, False}


# --- exact stain probability ----------------------------------------------


def test_exact_stain_survival_limits():
    assert bd.exact_stain_survival(4, 1, 4, 16, True) == 1
    assert bd.exact_stain_survival(4, 33, 4, 16, True) == 0


def test_exact_stain_survival_matches_sampling():
    generator = rng()
    modules = layout.codeword_modules(4)
    expected = bd.exact_stain_survival(4, 10, 4, 16, False)
    assert 0.05 < expected < 0.95
    trials = 3000
    count = 0
    for _ in range(trials):
        hits = bd.codeword_hits(bd.stain(SIZE, 10, generator), modules)
        count += bd.survives(hits.any(axis=1), 4, 16, False)
    error = np.sqrt(expected * (1 - expected) / trials)
    assert abs(count / trials - expected) < 4 * error


# --- exact scatter probability --------------------------------------------


def test_exact_scatter_survival_in_hand_computable_cases():
    # One block of two symbols, t = 1: all hits must share a symbol.
    for count in range(1, 9):
        expected = 2 * math.comb(8, count) / math.comb(16, count)
        actual = bd.exact_scatter_survival(count, 1, 2, 2)
        assert actual == pytest.approx(expected)
    assert bd.exact_scatter_survival(9, 1, 2, 2) == 0
    assert bd.exact_scatter_survival(0, 4, 25, 16) == 1
    assert bd.exact_scatter_survival(800, 4, 25, 16) == 0


def test_exact_scatter_survival_matches_enumeration_over_two_blocks():
    # Two blocks of one symbol each, t = 0 against t = 1.
    assert bd.exact_scatter_survival(3, 2, 1, 1) == 0
    assert bd.exact_scatter_survival(3, 2, 1, 2) == 1
    # Two blocks of two symbols, t = 1, three hits among 32 modules.
    good = 0
    for places in itertools.combinations(range(32), 3):
        symbols = {i // 8 for i in places}
        good += not ({0, 1} <= symbols or {2, 3} <= symbols)
    expected = good / math.comb(32, 3)
    assert bd.exact_scatter_survival(3, 2, 2, 2) == pytest.approx(expected)


@pytest.mark.parametrize(("n_blocks", "n_parity", "count"), [(2, 18, 14), (4, 16, 24)])
def test_exact_scatter_survival_matches_sampling(n_blocks, n_parity, count):
    generator = rng()
    expected = bd.exact_scatter_survival(count, n_blocks, 100 // n_blocks, n_parity)
    assert 0.05 < expected < 0.95
    trials = 3000
    hits = sum(
        bd.survives(
            bd.scatter(count, (100, 8), generator).any(axis=1), n_blocks, n_parity, True
        )
        for _ in range(trials)
    )
    error = np.sqrt(expected * (1 - expected) / trials)
    assert abs(hits / trials - expected) < 4 * error
