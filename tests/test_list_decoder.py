"""Tests for the Guruswami-Sudan list decoder."""

import itertools
import math

import numpy as np
import pytest

from rs import decoder, encoder, gf256
from rs import list_decoder as ld

SEED = 20261202


def rng():
    return np.random.default_rng(SEED)


def corrupt(word, count, generator):
    """Change `count` symbols of a word to different values."""
    word = list(word)
    for i in generator.choice(len(word), size=count, replace=False):
        word[i] ^= int(generator.integers(1, 256))
    return word


def distance(u, v):
    return sum(a != b for a, b in zip(u, v))


# --- the code as evaluations of polynomials -------------------------------


def lagrange_value(xs, ys, x):
    """Value at x of the polynomial through the points (independent of the code)."""
    total = 0
    for i, (xi, yi) in enumerate(zip(xs, ys)):
        term = yi
        for j, xj in enumerate(xs):
            if j != i:
                term = gf256.mul(term, gf256.div(x ^ xj, xi ^ xj))
        total ^= term
    return total


@pytest.mark.parametrize("n, n_parity", [(26, 7), (26, 17), (10, 4), (255, 32)])
def test_polynomial_evaluations_are_codewords(n, n_parity):
    generator = rng()
    for _ in range(5):
        h = generator.integers(256, size=n - n_parity).tolist()
        word = ld.from_polynomial(h, n)
        assert len(word) == n
        assert not any(decoder.syndromes(word, n_parity))


@pytest.mark.parametrize("n, n_parity", [(26, 7), (26, 17), (12, 3)])
def test_codewords_are_polynomial_evaluations(n, n_parity):
    generator = rng()
    k = n - n_parity
    points = ld.evaluation_points(n)
    for _ in range(5):
        sent = encoder.encode(generator.integers(256, size=k).tolist(), n_parity)
        values = ld.to_evaluations(sent)
        # A polynomial of degree < k through k values must fit all n values.
        for x, y in zip(points[k:], values[k:]):
            assert lagrange_value(points[:k], values[:k], x) == y


def test_evaluation_round_trip():
    generator = rng()
    sent = encoder.encode(generator.integers(256, size=9).tolist(), 17)
    h = ld.interpolate_message(ld.to_evaluations(sent), 9)
    assert ld.from_polynomial(h, 26) == sent


# --- parameters ------------------------------------------------------------


def monomials(degree, weight):
    return sum(degree - weight * b + 1 for b in range(degree // weight + 1))


@pytest.mark.parametrize("n, k", [(26, 19), (26, 16), (26, 13), (26, 9), (8, 2)])
@pytest.mark.parametrize("r", [1, 2, 3, 5])
def test_weighted_degree_is_the_smallest_that_works(n, k, r):
    degree, radius = ld.parameters(n, k, r)
    constraints = n * r * (r + 1) // 2
    assert monomials(degree, k - 1) > constraints
    assert monomials(degree - 1, k - 1) <= constraints
    assert radius == n - degree // r - 1


@pytest.mark.parametrize("n, k", [(26, 19), (26, 16), (26, 13), (26, 9), (8, 2)])
def test_radius_is_below_the_johnson_bound(n, k):
    for r in range(1, 12):
        _, radius = ld.parameters(n, k, r)
        assert radius < n - math.sqrt(n * (k - 1))


@pytest.mark.parametrize("n, k", [(26, 19), (26, 16), (26, 13), (26, 9), (8, 2)])
def test_default_multiplicity_never_loses_to_unique_decoding(n, k):
    r = ld.best_multiplicity(n, k)
    assert ld.parameters(n, k, r)[1] >= (n - k) // 2


# --- interpolation ----------------------------------------------------------


def shifted(q, x0, y0):
    """Return Q(x + x0, y + y0) by expanding powers (independent of Hasse)."""
    a_max, b_max = q.shape
    out = np.zeros((a_max, b_max), dtype=int)

    def binomial_power(c, size):
        # coefficients of (z + c)^e for e < size, lowest degree first
        powers = [[1]]
        for _ in range(size - 1):
            last = powers[-1]
            nxt = [0] * (len(last) + 1)
            for i, v in enumerate(last):
                nxt[i + 1] ^= v
                nxt[i] ^= gf256.mul(v, c)
            powers.append(nxt)
        return powers

    xp, yp = binomial_power(x0, a_max), binomial_power(y0, b_max)
    for a, b in zip(*np.nonzero(q)):
        for u, cu in enumerate(xp[a]):
            for v, cv in enumerate(yp[b]):
                out[u, v] ^= gf256.mul(int(q[a, b]), gf256.mul(cu, cv))
    return out


@pytest.mark.parametrize("r", [1, 2, 3])
def test_interpolation_has_the_required_multiplicity(r):
    generator = rng()
    n, k = 12, 4
    xs = ld.evaluation_points(n)
    ys = generator.integers(256, size=n).tolist()
    degree, _ = ld.parameters(n, k, r)
    q = ld.interpolate(xs, ys, k, r, degree)
    assert q.any()
    for a, b in zip(*np.nonzero(q)):
        assert a + (k - 1) * b <= degree
    for x0, y0 in zip(xs, ys):
        moved = shifted(q, x0, y0)
        for u, v in zip(*np.nonzero(moved)):
            assert u + v >= r


def test_null_vector_solves_the_system():
    generator = rng()
    for rows, cols in [(5, 6), (20, 30), (40, 41)]:
        matrix = generator.integers(256, size=(rows, cols))
        vector = ld.null_vector(matrix)
        assert any(vector)
        for row in matrix:
            total = 0
            for a, b in zip(row, vector):
                total ^= gf256.mul(int(a), int(b))
            assert total == 0


# --- root finding -----------------------------------------------------------


def bivariate_product(factors):
    """Multiply bivariate polynomials given as arrays [x degree, y degree]."""
    result = np.array([[1]])
    for f in factors:
        out = np.zeros(
            (result.shape[0] + f.shape[0] - 1, result.shape[1] + f.shape[1] - 1),
            dtype=int,
        )
        for (a, b), c in np.ndenumerate(result):
            if c:
                for (u, v), d in np.ndenumerate(f):
                    if d:
                        out[a + u, b + v] ^= gf256.mul(int(c), int(d))
        result = out
    return result


def y_minus(f):
    """Return y - f(x) as an array; f lowest degree first."""
    q = np.zeros((len(f), 2), dtype=int)
    q[:, 0] = f
    q[0, 1] = 1
    return q


def test_roots_finds_every_factor():
    generator = rng()
    k = 5
    for _ in range(10):
        fs = [generator.integers(256, size=k).tolist() for _ in range(3)]
        fs.append([0] * k)  # the zero polynomial is a root too
        extra = np.array([[3, 0], [1, 0], [7, 0]])  # a factor without y
        q = bivariate_product([y_minus(f) for f in fs] + [extra])
        found = ld.roots(q, k)
        for f in fs:
            assert f in found


def test_roots_ignores_factors_of_too_high_degree():
    q = y_minus([1, 2, 3, 4])  # degree 3
    assert ld.roots(q, 3) == []
    assert ld.roots(q, 4) == [[1, 2, 3, 4]]


# --- decoding ---------------------------------------------------------------


@pytest.mark.parametrize("n_parity", [7, 10, 13, 17])
def test_list_contains_sent_word_up_to_the_radius(n_parity):
    generator = rng()
    n, k = 26, 26 - n_parity
    radius = ld.radius(n, k)
    for errors in range(radius + 1):
        sent = encoder.encode(generator.integers(256, size=k).tolist(), n_parity)
        found = ld.list_decode(corrupt(sent, errors, generator), n_parity)
        assert sent in found


def test_every_listed_word_is_a_codeword_within_the_radius():
    generator = rng()
    n_parity, k = 17, 9
    radius = ld.radius(26, k)
    for errors in range(8, 16):
        sent = encoder.encode(generator.integers(256, size=k).tolist(), n_parity)
        received = corrupt(sent, errors, generator)
        for word in ld.list_decode(received, n_parity):
            assert distance(word, received) <= radius
            assert not any(decoder.syndromes(word, n_parity))


def test_agrees_with_the_unique_decoder_within_half_the_distance():
    generator = rng()
    n_parity, k = 10, 16
    for errors in range(6):
        sent = encoder.encode(generator.integers(256, size=k).tolist(), n_parity)
        received = corrupt(sent, errors, generator)
        assert ld.list_decode(received, n_parity) == [decoder.decode(received, n_parity)]


def all_codewords(n, k):
    """Every codeword of the (n, k) code, as rows, for small k."""
    words = []
    for h in itertools.product(range(256), repeat=k):
        words.append(ld.from_polynomial(list(h), n))
    return np.array(words)


def test_list_equals_exhaustive_search_on_a_small_code():
    n, k = 8, 2
    n_parity = n - k
    codewords = all_codewords(n, k)
    radius = ld.radius(n, k)
    assert radius > n_parity // 2  # the list decoder must go further
    generator = rng()
    for errors in [radius - 1, radius, radius, radius + 1, n]:
        for _ in range(4):
            sent = codewords[generator.integers(len(codewords))].tolist()
            received = corrupt(sent, errors, generator)
            near = (codewords != np.array(received)).sum(axis=1) <= radius
            expected = sorted(codewords[near].tolist())
            assert ld.list_decode(received, n_parity) == expected


def test_finds_two_codewords_when_the_received_word_lies_between():
    # Two codewords at distance d(C) = 7, and a word 5 and 4 away from them.
    # Both are beyond t = 3, so unique decoding cannot return either.
    n, k = 8, 2
    n_parity = n - k
    a = ld.from_polynomial([0, 0], n)
    b = ld.from_polynomial([1, 1], n)  # 1 + x vanishes at alpha^0: last symbol
    assert distance(a, b) == 7 and b[-1] == 0
    received = a[:3] + b[3:7] + [9]
    assert (distance(received, a), distance(received, b)) == (5, 4)
    assert ld.radius(n, k) == 5
    found = ld.list_decode(received, n_parity)
    assert a in found and b in found
