"""Tests for the systematic Reed-Solomon encoder."""

import itertools
import random

import pytest
import reedsolo

from rs import encoder, gf256, poly

SEED = 20260103


def random_cases(count: int = 200) -> list[tuple[list[int], int]]:
    """Random (message, n_parity) pairs with total length at most 255."""
    rng = random.Random(SEED)
    cases = []
    for _ in range(count):
        n_parity = rng.randint(1, 68)
        k = rng.randint(1, 255 - n_parity)
        cases.append(([rng.randrange(256) for _ in range(k)], n_parity))
    return cases


# --- generator polynomial -------------------------------------------------


@pytest.mark.parametrize("n_parity", [1, 2, 7, 10, 30, 68])
def test_generator_is_monic_with_exactly_the_expected_roots(n_parity):
    g = encoder.generator(n_parity)
    assert g[0] == 1
    assert poly.degree(g) == n_parity
    roots = {x for x in range(256) if poly.evaluate(g, x) == 0}
    assert roots == {gf256.EXP[i] for i in range(n_parity)}


def test_generator_matches_qr_specification():
    exponents = [0, 251, 67, 46, 61, 118, 70, 64, 94, 32, 45]
    assert encoder.generator(10) == [gf256.EXP[e] for e in exponents]


# --- encoding -------------------------------------------------------------


def test_encodes_qr_hello_world_1m():
    # "HELLO WORLD", version 1-M, from the Thonky QR code tutorial.
    message = [32, 91, 11, 120, 209, 114, 220, 77, 67, 64, 236, 17, 236, 17, 236, 17]
    parity = [196, 35, 39, 119, 235, 215, 231, 226, 93, 23]
    assert encoder.encode(message, 10) == message + parity


def test_codeword_is_message_followed_by_parity():
    for message, n_parity in random_cases():
        codeword = encoder.encode(message, n_parity)
        assert len(codeword) == len(message) + n_parity
        assert codeword[: len(message)] == message


def test_codeword_vanishes_at_every_root_of_the_generator():
    for message, n_parity in random_cases():
        codeword = encoder.encode(message, n_parity)
        assert all(
            poly.evaluate(codeword, gf256.EXP[i]) == 0 for i in range(n_parity)
        )


def test_parity_keeps_its_leading_zeros():
    # Searched for: this message's remainder has degree below n_parity - 1.
    codec = reedsolo.RSCodec(4)
    message = next(
        [a, b]
        for a in range(256)
        for b in range(1, 256)
        if codec.encode(bytes([a, b]))[2] == 0
    )
    codeword = encoder.encode(message, 4)
    assert len(codeword) == 6
    assert codeword[2] == 0


def test_zero_message_encodes_to_zero_codeword():
    assert encoder.encode([0, 0, 0], 4) == [0] * 7


def test_encoding_is_linear():
    rng = random.Random(SEED)
    for _ in range(50):
        u, v = ([rng.randrange(256) for _ in range(12)] for _ in range(2))
        a = rng.randrange(256)
        combined = [gf256.add(gf256.mul(a, x), y) for x, y in zip(u, v)]
        expected = [
            gf256.add(gf256.mul(a, x), y)
            for x, y in zip(encoder.encode(u, 8), encoder.encode(v, 8))
        ]
        assert encoder.encode(combined, 8) == expected


def test_accepts_bytes_and_does_not_modify_its_input():
    message = [1, 2, 3]
    assert encoder.encode(bytes(message), 4) == encoder.encode(message, 4)
    assert message == [1, 2, 3]


def test_agrees_with_reedsolo():
    for message, n_parity in random_cases():
        expected = list(reedsolo.RSCodec(n_parity).encode(bytes(message)))
        assert encoder.encode(message, n_parity) == expected


# --- minimum distance -----------------------------------------------------


def test_minimum_distance_is_n_minus_k_plus_one():
    # Linear code: minimum distance = minimum nonzero weight. (n, k) = (5, 2)
    # is small enough to list all 65 536 codewords.
    weights = {
        sum(c != 0 for c in encoder.encode(message, 3))
        for message in itertools.product(range(256), repeat=2)
    }
    assert min(weights - {0}) == 4


# --- invalid input --------------------------------------------------------


@pytest.mark.parametrize("n_parity", [0, -1])
def test_generator_needs_at_least_one_parity_symbol(n_parity):
    with pytest.raises(ValueError, match="parity"):
        encoder.generator(n_parity)


@pytest.mark.parametrize("n_parity", [0, -1])
def test_encode_needs_at_least_one_parity_symbol(n_parity):
    with pytest.raises(ValueError, match="parity"):
        encoder.encode([1], n_parity)


def test_empty_message_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        encoder.encode([], 4)


def test_longest_codeword_has_255_symbols():
    assert len(encoder.encode([1] * 245, 10)) == 255
    with pytest.raises(ValueError, match="255"):
        encoder.encode([1] * 246, 10)


@pytest.mark.parametrize("symbol", [-1, 256])
def test_symbols_outside_the_field_are_rejected(symbol):
    with pytest.raises(ValueError, match="symbol"):
        encoder.encode([1, symbol], 4)
