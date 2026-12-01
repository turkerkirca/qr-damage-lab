"""Where the codewords of a QR symbol are placed (versions 1 to 6).

Codewords are laid out bit by bit along a zigzag path that skips the function
patterns. With several Reed-Solomon blocks, the codewords of the blocks are
interleaved before placement.
"""

from collections.abc import Sequence

import numpy as np

# Total number of codewords, data and parity, for each supported version.
CODEWORDS = {1: 26, 2: 44, 3: 70, 4: 100, 5: 134, 6: 172}


def symbol_size(version: int) -> int:
    """Return the side length of the symbol in modules."""
    if version not in CODEWORDS:
        raise ValueError("only versions 1 to 6 are supported")
    return 17 + 4 * version


def function_modules(version: int) -> np.ndarray:
    """Return a boolean matrix, true where no codeword bit can be placed."""
    size = symbol_size(version)
    taken = np.zeros((size, size), dtype=bool)
    # Finder patterns with their separators, and the format information.
    taken[:9, :9] = True
    taken[:9, size - 8 :] = True
    taken[size - 8 :, :9] = True
    # Timing patterns.
    taken[6, :] = True
    taken[:, 6] = True
    # The single alignment pattern of versions 2 to 6.
    if version >= 2:
        centre = size - 7
        taken[centre - 2 : centre + 3, centre - 2 : centre + 3] = True
    return taken


def codeword_modules(version: int) -> np.ndarray:
    """Return the (row, column) of every bit, indexed [codeword, bit].

    Bit 0 is the most significant. Modules left over at the end of the path
    (remainder bits) belong to no codeword and are omitted.
    """
    size = symbol_size(version)
    taken = function_modules(version)
    path = []
    upwards = True
    right = size - 1
    while right > 0:
        if right == 6:  # the vertical timing pattern is not part of any pair
            right -= 1
        rows = range(size - 1, -1, -1) if upwards else range(size)
        for row in rows:
            for col in (right, right - 1):
                if not taken[row, col]:
                    path.append((row, col))
        upwards = not upwards
        right -= 2
    n_bits = 8 * CODEWORDS[version]
    return np.array(path[:n_bits]).reshape(-1, 8, 2)


def interleave(blocks: Sequence[Sequence[int]]) -> list[int]:
    """Return the first symbol of every block, then the second, and so on."""
    if len({len(block) for block in blocks}) != 1:
        raise ValueError("blocks must have equal length")
    return [symbol for column in zip(*blocks) for symbol in column]


def deinterleave(stream: Sequence[int], n_blocks: int) -> list[list[int]]:
    """Undo interleave."""
    _check_divisible(stream, n_blocks)
    return [list(stream[i::n_blocks]) for i in range(n_blocks)]


def concatenate(blocks: Sequence[Sequence[int]]) -> list[int]:
    """Return the blocks one after the other: the layout without interleaving."""
    return [symbol for block in blocks for symbol in block]


def split(stream: Sequence[int], n_blocks: int) -> list[list[int]]:
    """Undo concatenate."""
    _check_divisible(stream, n_blocks)
    n = len(stream) // n_blocks
    return [list(stream[i * n : (i + 1) * n]) for i in range(n_blocks)]


def _check_divisible(stream: Sequence[int], n_blocks: int) -> None:
    if len(stream) % n_blocks != 0:
        raise ValueError("stream does not split into blocks of equal length")
