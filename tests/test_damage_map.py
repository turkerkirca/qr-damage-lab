"""Tests for the damage map."""

import numpy as np
import pytest

from experiments import burst_damage as bd
from experiments import damage_map as dm
from qr import layout

VERSION = 4
SIZE = layout.symbol_size(VERSION)
N_BLOCKS, N_PARITY = 4, 16  # level H
T = N_PARITY // 2


# --- which block owns each module -----------------------------------------


@pytest.mark.parametrize("interleaved", [True, False])
def test_block_map_gives_every_block_its_share_of_modules(interleaved):
    blocks = dm.block_map(VERSION, N_BLOCKS, interleaved)
    n_bits = 8 * layout.CODEWORDS[VERSION]
    for block in range(N_BLOCKS):
        assert (blocks == block).sum() == n_bits // N_BLOCKS


@pytest.mark.parametrize("interleaved", [True, False])
def test_block_map_marks_modules_outside_codewords(interleaved):
    blocks = dm.block_map(VERSION, N_BLOCKS, interleaved)
    assert (blocks[layout.function_modules(VERSION)] == -1).all()
    # Version 4 has 7 remainder bits after the last codeword.
    free = ~layout.function_modules(VERSION)
    assert (blocks[free] == -1).sum() == 7


def test_block_map_follows_the_symbol_order():
    modules = layout.codeword_modules(VERSION)
    n = layout.CODEWORDS[VERSION] // N_BLOCKS
    mixed = dm.block_map(VERSION, N_BLOCKS, interleaved=True)
    plain = dm.block_map(VERSION, N_BLOCKS, interleaved=False)
    for codeword in (0, 1, 5, 26, 99):
        for row, col in modules[codeword]:
            assert mixed[row, col] == codeword % N_BLOCKS
            assert plain[row, col] == codeword // n


# --- stains centred on each module ----------------------------------------


def test_centred_stain_is_clipped_at_the_border():
    assert dm.centred_stain(SIZE, 3, 0, 0).sum() == 4
    assert dm.centred_stain(SIZE, 3, 10, 10).sum() == 9
    mask = dm.centred_stain(SIZE, 3, 10, 10)
    assert mask[9:12, 9:12].all()


def test_even_stain_extends_up_and_left_of_its_centre():
    mask = dm.centred_stain(SIZE, 4, 10, 10)
    assert mask[8:12, 8:12].all() and mask.sum() == 16


@pytest.mark.parametrize("interleaved", [True, False])
def test_single_module_stain_costs_one_symbol_on_codewords(interleaved):
    margin = dm.margin_map(VERSION, 1, N_BLOCKS, N_PARITY, interleaved)
    blocks = dm.block_map(VERSION, N_BLOCKS, interleaved)
    assert (margin[blocks >= 0] == T - 1).all()
    assert (margin[blocks < 0] == T).all()


def test_margin_matches_the_symbol_count_at_one_place():
    side, row, col = 9, 20, 14
    mask = dm.centred_stain(SIZE, side, row, col)
    symbols = bd.codeword_hits(mask, layout.codeword_modules(VERSION)).any(axis=1)
    worst = bd.block_errors(symbols, N_BLOCKS, interleaved=True).max()
    margin = dm.margin_map(VERSION, side, N_BLOCKS, N_PARITY, interleaved=True)
    assert margin[row, col] == T - worst


@pytest.mark.parametrize("side", [6, 13])
@pytest.mark.parametrize("interleaved", [True, False])
def test_stains_inside_the_symbol_agree_with_exact_survival(side, interleaved):
    margin = dm.margin_map(VERSION, side, N_BLOCKS, N_PARITY, interleaved)
    half = side // 2
    inside = margin[half : SIZE - side + 1 + half, half : SIZE - side + 1 + half]
    exact = bd.exact_stain_survival(VERSION, side, N_BLOCKS, N_PARITY, interleaved)
    assert np.mean(inside >= 0) == pytest.approx(exact)


def test_larger_stains_never_leave_more_margin():
    small = dm.margin_map(VERSION, 7, N_BLOCKS, N_PARITY, interleaved=True)
    large = dm.margin_map(VERSION, 8, N_BLOCKS, N_PARITY, interleaved=True)
    assert (large <= small).all()
