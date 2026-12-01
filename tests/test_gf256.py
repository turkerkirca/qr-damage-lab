"""Tests for GF(256) arithmetic.

The field is small enough (256 elements, 65 536 pairs) that single-element and
pairwise properties are checked exhaustively. Only triples are sampled.
"""

import random

import pytest

from rs import gf256

SEED = 20260101
FIELD = range(256)
NONZERO = range(1, 256)


def slow_mul(a: int, b: int) -> int:
    """Reference product: shift-and-reduce, without any tables.

    Implements the definition directly (polynomial product mod 0x11D), so it
    shares no code with the log/antilog implementation under test.
    """
    result = 0
    while b:
        if b & 1:
            result ^= a
        a <<= 1
        if a & 0x100:
            a ^= 0x11D
        b >>= 1
    return result


def random_triples(count: int = 5000) -> list[tuple[int, int, int]]:
    rng = random.Random(SEED)
    return [tuple(rng.randrange(256) for _ in range(3)) for _ in range(count)]


# --- tables ---------------------------------------------------------------


def test_alpha_generates_every_nonzero_element():
    assert {gf256.EXP[i] for i in range(255)} == set(NONZERO)


def test_exp_table_matches_repeated_multiplication_by_two():
    value = 1
    for i in range(255):
        assert gf256.EXP[i] == value
        value = slow_mul(value, 2)
    assert value == 1


def test_exp_table_repeats_with_period_255():
    assert len(gf256.EXP) == 510
    assert all(gf256.EXP[i] == gf256.EXP[i + 255] for i in range(255))


def test_log_inverts_exp():
    assert all(gf256.LOG[gf256.EXP[i]] == i for i in range(255))


# Values from the QR specification's GF(256) table (0x11D, alpha = 2).
@pytest.mark.parametrize(
    ("exponent", "element"),
    [(0, 1), (1, 2), (7, 128), (8, 29), (9, 58), (25, 3), (254, 142)],
)
def test_known_powers_of_alpha(exponent, element):
    assert gf256.EXP[exponent] == element


# --- addition -------------------------------------------------------------


def test_addition_is_xor():
    assert gf256.add(0b1010_0110, 0b0110_0011) == 0b1100_0101


def test_every_element_is_its_own_additive_inverse():
    assert all(gf256.add(a, a) == 0 for a in FIELD)


def test_subtraction_undoes_addition():
    assert all(gf256.sub(gf256.add(a, b), b) == a for a in FIELD for b in FIELD)


# --- multiplication -------------------------------------------------------


def test_mul_matches_reference_for_all_pairs():
    assert all(gf256.mul(a, b) == slow_mul(a, b) for a in FIELD for b in FIELD)


def test_multiplication_is_commutative():
    assert all(gf256.mul(a, b) == gf256.mul(b, a) for a in FIELD for b in FIELD)


def test_one_is_the_multiplicative_identity():
    assert all(gf256.mul(a, 1) == a for a in FIELD)


def test_no_zero_divisors():
    assert all(gf256.mul(a, b) != 0 for a in NONZERO for b in NONZERO)


def test_multiplication_is_associative():
    for a, b, c in random_triples():
        assert gf256.mul(gf256.mul(a, b), c) == gf256.mul(a, gf256.mul(b, c))


def test_multiplication_distributes_over_addition():
    for a, b, c in random_triples():
        left = gf256.mul(a, gf256.add(b, c))
        assert left == gf256.add(gf256.mul(a, b), gf256.mul(a, c))


# --- inverse and division -------------------------------------------------


def test_inverse_times_element_is_one():
    assert all(slow_mul(a, gf256.inv(a)) == 1 for a in NONZERO)


def test_inverse_of_zero_raises():
    with pytest.raises(ZeroDivisionError):
        gf256.inv(0)


def test_division_undoes_multiplication():
    assert all(gf256.div(slow_mul(a, b), b) == a for a in FIELD for b in NONZERO)


@pytest.mark.parametrize("a", [0, 1, 255])
def test_division_by_zero_raises(a):
    with pytest.raises(ZeroDivisionError):
        gf256.div(a, 0)


# --- powers ---------------------------------------------------------------


def test_pow_matches_repeated_multiplication():
    for a in FIELD:
        expected = 1
        for n in range(300):  # passes 255, so exponent wrap-around is covered
            assert gf256.pow(a, n) == expected
            expected = slow_mul(expected, a)


def test_negative_power_is_power_of_inverse():
    for a in NONZERO:
        for n in (1, 2, 100, 255, 256):
            assert gf256.mul(gf256.pow(a, -n), gf256.pow(a, n)) == 1


def test_zero_to_the_zero_is_one():
    assert gf256.pow(0, 0) == 1


def test_negative_power_of_zero_raises():
    with pytest.raises(ZeroDivisionError):
        gf256.pow(0, -1)
