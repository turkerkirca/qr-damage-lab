"""Tests for the QR layout, against symbols made by the `qrcode` library."""

import numpy as np
import pytest
import qrcode

from qr import layout
from rs import decoder

LEVELS = {
    "L": qrcode.constants.ERROR_CORRECT_L,
    "M": qrcode.constants.ERROR_CORRECT_M,
    "Q": qrcode.constants.ERROR_CORRECT_Q,
    "H": qrcode.constants.ERROR_CORRECT_H,
}


def read_codewords(version, level):
    """Make a real symbol, undo mask 0, and read its codeword stream."""
    code = qrcode.QRCode(
        version=version, error_correction=LEVELS[level], border=0, mask_pattern=0
    )
    code.add_data("QR DAMAGE")
    code.make(fit=False)
    modules = np.array(code.get_matrix(), dtype=np.uint8)
    rows, cols = layout.codeword_modules(version).transpose(2, 0, 1)
    bits = modules[rows, cols] ^ ((rows + cols) % 2 == 0)
    return np.packbits(bits, axis=1)[:, 0].tolist()


# --- geometry -------------------------------------------------------------


@pytest.mark.parametrize(
    ("version", "size", "codewords"),
    [(1, 21, 26), (2, 25, 44), (3, 29, 70), (4, 33, 100), (5, 37, 134), (6, 41, 172)],
)
def test_symbol_size_and_capacity(version, size, codewords):
    assert layout.symbol_size(version) == size
    assert layout.function_modules(version).shape == (size, size)
    assert layout.codeword_modules(version).shape == (codewords, 8, 2)


@pytest.mark.parametrize("version", range(1, 7))
def test_codeword_modules_are_distinct_and_avoid_function_patterns(version):
    places = [tuple(m) for m in layout.codeword_modules(version).reshape(-1, 2).tolist()]
    assert len(set(places)) == len(places)
    function = layout.function_modules(version)
    assert not any(function[place] for place in places)


def test_first_codeword_fills_the_bottom_right_corner_upwards():
    expected = [[32, 32], [32, 31], [31, 32], [31, 31]]
    expected += [[30, 32], [30, 31], [29, 32], [29, 31]]
    assert layout.codeword_modules(4)[0].tolist() == expected


@pytest.mark.parametrize("version", [0, 7])
def test_unsupported_versions_are_rejected(version):
    with pytest.raises(ValueError, match="version"):
        layout.symbol_size(version)


# --- interleaving ---------------------------------------------------------


def test_interleave_takes_symbols_in_turn():
    assert layout.interleave([[1, 2, 3], [4, 5, 6]]) == [1, 4, 2, 5, 3, 6]


def test_deinterleave_undoes_interleave():
    blocks = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]
    assert layout.deinterleave(layout.interleave(blocks), 4) == blocks


def test_concatenate_and_split_undo_each_other():
    blocks = [[1, 2, 3], [4, 5, 6]]
    assert layout.concatenate(blocks) == [1, 2, 3, 4, 5, 6]
    assert layout.split(layout.concatenate(blocks), 2) == blocks


def test_unequal_blocks_are_rejected():
    with pytest.raises(ValueError, match="equal"):
        layout.interleave([[1, 2], [3]])
    with pytest.raises(ValueError, match="equal"):
        layout.deinterleave([1, 2, 3], 2)


# --- real symbols ---------------------------------------------------------


@pytest.mark.parametrize(
    ("version", "level", "n_blocks", "n_parity"),
    [
        (1, "L", 1, 7), (1, "M", 1, 10), (1, "Q", 1, 13), (1, "H", 1, 17),
        (2, "L", 1, 10), (2, "H", 1, 28), (3, "Q", 2, 18), (3, "H", 2, 22),
        (4, "L", 1, 20), (4, "M", 2, 18), (4, "Q", 2, 26), (4, "H", 4, 16),
        (6, "L", 2, 18), (6, "M", 4, 16), (6, "Q", 4, 24), (6, "H", 4, 28),
    ],
)
def test_real_symbols_split_into_valid_codewords(version, level, n_blocks, n_parity):
    # Wrong geometry, bit order, block count or parity count would all leave
    # nonzero syndromes.
    stream = read_codewords(version, level)
    for block in layout.deinterleave(stream, n_blocks):
        assert decoder.syndromes(block, n_parity) == [0] * n_parity
        assert any(block)
