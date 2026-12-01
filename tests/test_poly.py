"""Tests for polynomials over GF(256)."""

import random

import pytest

from rs import gf256, poly

SEED = 20260102


def naive_evaluate(p: list[int], x: int) -> int:
    """Reference value: sum of c * x^k, with no Horner scheme."""
    total = 0
    for k, c in enumerate(reversed(p)):
        total ^= gf256.mul(c, gf256.pow(x, k))
    return total


def random_polys(count: int, max_len: int = 20) -> list[list[int]]:
    """Random polynomials, some with leading zeros."""
    rng = random.Random(SEED)
    return [
        [rng.randrange(256) for _ in range(rng.randint(1, max_len))]
        for _ in range(count)
    ] + [[0], [0, 0], [1], [0, 0, 7, 1]]


def generator(n_parity: int) -> list[int]:
    """Product of (x - alpha^i) for i = 0 .. n_parity - 1."""
    g = [1]
    for i in range(n_parity):
        g = poly.mul(g, [1, gf256.EXP[i]])
    return g


# --- canonical form -------------------------------------------------------


@pytest.mark.parametrize(
    ("p", "expected"),
    [
        ([0, 0, 5, 0], [5, 0]),
        ([5, 0, 0], [5, 0, 0]),
        ([0], [0]),
        ([0, 0, 0], [0]),
        ([], [0]),
    ],
)
def test_normalize_strips_leading_zeros(p, expected):
    assert poly.normalize(p) == expected


def test_normalize_does_not_modify_its_input():
    p = [0, 0, 5]
    poly.normalize(p)
    assert p == [0, 0, 5]


@pytest.mark.parametrize(
    ("p", "expected"), [([7], 0), ([1, 0, 0], 2), ([0, 1, 0], 1), ([0], -1)]
)
def test_degree(p, expected):
    assert poly.degree(p) == expected


# --- evaluation -----------------------------------------------------------


def test_coefficients_are_ordered_highest_degree_first():
    assert poly.evaluate([3, 0, 1], 2) == 13  # 3*2^2 + 1 = 12 XOR 1


def test_evaluate_matches_naive_sum():
    for p in random_polys(50):
        assert all(poly.evaluate(p, x) == naive_evaluate(p, x) for x in range(256))


# --- addition and scaling -------------------------------------------------


def test_add_aligns_constant_terms():
    assert poly.add([1, 2, 3], [5]) == [1, 2, 6]
    assert poly.add([5], [1, 2, 3]) == [1, 2, 6]


def test_add_cancels_leading_terms():
    assert poly.add([7, 1, 2], [7, 1, 3]) == [1]


def test_polynomial_plus_itself_is_zero():
    assert all(poly.add(p, p) == [0] for p in random_polys(20))


def test_scale_multiplies_every_coefficient():
    assert poly.scale([128, 1, 0], 2) == [29, 2, 0]


def test_scale_by_zero_gives_zero_polynomial():
    assert poly.scale([1, 2, 3], 0) == [0]


# --- multiplication -------------------------------------------------------


def test_mul_agrees_pointwise_with_field_multiplication():
    # Degrees stay below 256, so values at all 256 points fix the polynomial.
    polys = random_polys(20)
    for p, q in zip(polys, reversed(polys)):
        product = poly.mul(p, q)
        assert len(product) < 256
        for x in range(256):
            expected = gf256.mul(naive_evaluate(p, x), naive_evaluate(q, x))
            assert naive_evaluate(product, x) == expected


def test_degree_of_product_is_sum_of_degrees():
    polys = [p for p in random_polys(30) if any(p)]
    for p, q in zip(polys, polys[1:]):
        assert poly.degree(poly.mul(p, q)) == poly.degree(p) + poly.degree(q)


def test_mul_by_zero_gives_zero_polynomial():
    assert poly.mul([1, 2, 3], [0]) == [0]
    assert poly.mul([0], [1, 2, 3]) == [0]


# Generator polynomials from the QR specification, as exponents of alpha.
@pytest.mark.parametrize(
    "exponents",
    [
        [0, 87, 229, 146, 149, 238, 102, 21],
        [0, 251, 67, 46, 61, 118, 70, 64, 94, 32, 45],
    ],
)
def test_products_give_qr_generator_polynomials(exponents):
    assert generator(len(exponents) - 1) == [gf256.EXP[e] for e in exponents]


# --- division -------------------------------------------------------------


def test_quotient_and_remainder_rebuild_the_dividend():
    polys = random_polys(100)
    for p, d in zip(polys, reversed(polys)):
        if not any(d):
            continue
        q, r = poly.divmod(p, d)
        assert poly.add(poly.mul(q, d), r) == poly.normalize(p)
        assert poly.degree(r) < poly.degree(d)
        assert q == poly.normalize(q)
        assert r == poly.normalize(r)


def test_divisor_need_not_be_monic():
    d = [29, 4, 200]
    assert poly.divmod(poly.mul([9, 0, 77], d), d) == ([9, 0, 77], [0])


def test_dividing_by_larger_degree_leaves_dividend_as_remainder():
    assert poly.divmod([3, 4], [1, 0, 0]) == ([0], [3, 4])


def test_dividing_by_a_constant_leaves_no_remainder():
    assert poly.divmod([2, 4, 6], [2]) == ([1, 2, 3], [0])


def test_remainder_by_linear_factor_is_value_at_its_root():
    for p in random_polys(20):
        for a in (0, 1, 2, 77, 255):
            assert poly.divmod(p, [1, a])[1] == [naive_evaluate(p, a)]


@pytest.mark.parametrize("zero", [[0], [0, 0], []])
def test_division_by_zero_polynomial_raises(zero):
    with pytest.raises(ZeroDivisionError):
        poly.divmod([1, 2], zero)


def test_division_does_not_modify_its_inputs():
    p, d = [1, 2, 3, 4], [5, 6]
    poly.divmod(p, d)
    assert (p, d) == ([1, 2, 3, 4], [5, 6])


def test_division_gives_parity_of_qr_hello_world_1m():
    # "HELLO WORLD", version 1-M, from the Thonky QR code tutorial.
    message = [32, 91, 11, 120, 209, 114, 220, 77, 67, 64, 236, 17, 236, 17, 236, 17]
    parity = [196, 35, 39, 119, 235, 215, 231, 226, 93, 23]
    assert poly.divmod(message + [0] * 10, generator(10))[1] == parity


# --- formal derivative ----------------------------------------------------


@pytest.mark.parametrize(
    ("p", "expected"),
    [
        ([5, 6, 7, 8], [5, 0, 7]),  # 3 = 1 and 2 = 0 in characteristic 2
        ([9, 3, 1], [3]),
        ([4, 0], [4]),
        ([4], [0]),
        ([0], [0]),
    ],
)
def test_derivative(p, expected):
    assert poly.derivative(p) == expected


def test_derivative_satisfies_the_product_rule():
    polys = random_polys(30)
    for p, q in zip(polys, reversed(polys)):
        left = poly.derivative(poly.mul(p, q))
        right = poly.add(
            poly.mul(poly.derivative(p), q), poly.mul(p, poly.derivative(q))
        )
        assert left == right
