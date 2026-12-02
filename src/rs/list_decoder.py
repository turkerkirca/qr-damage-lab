"""Guruswami-Sudan list decoding of the Reed-Solomon codes in `encoder`.

The unique decoder corrects up to t = (n - k) // 2 errors. Beyond that a received
word may lie close to several codewords, and the list decoder returns all
codewords within a larger radius, up to n - sqrt(n (k - 1)).

The code of `encoder` is defined by the roots of its generator. Here it is seen
as evaluations of polynomials: a word of length n is a codeword exactly when its
symbol of degree j equals v_j * h(alpha^j) for one polynomial h of degree < k,
with fixed nonzero multipliers v_j. The decoder then runs in two steps:

1. Interpolation: find a nonzero Q(x, y) of low weighted degree that vanishes
   with multiplicity r at every point (alpha^j, y_j / v_j).
2. Root finding: every h of degree < k that agrees with enough points makes
   y - h(x) divide Q. The Roth-Ruckenstein method finds all such h.
"""

import math
from collections.abc import Sequence

import numpy as np

from rs import gf256

_EXP = np.array(gf256.EXP, dtype=np.int64)
_LOG = np.array(gf256.LOG, dtype=np.int64)


# --- vectorised field arithmetic -------------------------------------------


def _mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Multiply arrays of field elements, elementwise."""
    a, b = np.broadcast_arrays(np.asarray(a), np.asarray(b))
    out = np.zeros(a.shape, dtype=np.int64)
    nonzero = (a != 0) & (b != 0)
    out[nonzero] = _EXP[_LOG[a[nonzero]] + _LOG[b[nonzero]]]
    return out


def _powers(base: int, exponents: np.ndarray) -> np.ndarray:
    """Return base ** e for an array of exponents e >= 0, with 0 ** 0 = 1."""
    exponents = np.asarray(exponents)
    if base == 0:
        return (exponents == 0).astype(np.int64)
    return _EXP[(_LOG[base] * exponents) % gf256.ORDER]


# --- the code as evaluations of polynomials --------------------------------


def evaluation_points(n: int) -> list[int]:
    """Return alpha^j for j = 0 .. n-1: the point of the symbol of degree j."""
    return [gf256.pow(gf256.ALPHA, j) for j in range(n)]


def column_multipliers(n: int) -> list[int]:
    """Return v_j = alpha^j * prod over s = n .. 254 of (alpha^j - alpha^s)."""
    multipliers = []
    for j, x in enumerate(evaluation_points(n)):
        v = x
        for s in range(n, gf256.ORDER):
            v = gf256.mul(v, x ^ gf256.pow(gf256.ALPHA, s))
        multipliers.append(v)
    return multipliers


def to_evaluations(word: Sequence[int]) -> list[int]:
    """Return y_j / v_j for j = 0 .. n-1 (the word is stored highest degree first)."""
    n = len(word)
    by_degree = list(reversed(word))
    return [gf256.div(y, v) for y, v in zip(by_degree, column_multipliers(n))]


def from_polynomial(h: Sequence[int], n: int) -> list[int]:
    """Return the codeword of h (lowest degree first), highest degree first."""
    values = []
    for x, v in zip(evaluation_points(n), column_multipliers(n)):
        value = 0
        for coefficient in reversed(h):  # Horner
            value = gf256.mul(value, x) ^ coefficient
        values.append(gf256.mul(v, value))
    return values[::-1]


def interpolate_message(values: Sequence[int], k: int) -> list[int]:
    """Return h of degree < k with h(alpha^j) = values[j] for j < k."""
    points = evaluation_points(len(values))[:k]
    matrix = np.array([[gf256.pow(x, e) for e in range(k)] for x in points])
    return _solve(matrix, np.array(values[:k]))


# --- linear algebra over GF(256) -------------------------------------------


def _row_reduce(matrix: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Return the reduced row echelon form and the pivot columns."""
    m = np.array(matrix, dtype=np.int64)
    pivots = []
    row = 0
    for col in range(m.shape[1]):
        if row == m.shape[0]:
            break
        candidates = np.nonzero(m[row:, col])[0]
        if len(candidates) == 0:
            continue
        swap = row + candidates[0]
        m[[row, swap]] = m[[swap, row]]
        m[row] = _mul(m[row], gf256.inv(int(m[row, col])))
        factors = m[:, col].copy()
        factors[row] = 0
        m ^= _mul(factors[:, None], m[row][None, :])
        pivots.append(col)
        row += 1
    return m, pivots


def null_vector(matrix: np.ndarray) -> list[int]:
    """Return a nonzero solution of matrix @ v = 0 (more columns than rank)."""
    reduced, pivots = _row_reduce(matrix)
    free = next(c for c in range(reduced.shape[1]) if c not in pivots)
    vector = np.zeros(reduced.shape[1], dtype=np.int64)
    vector[free] = 1
    for row, col in enumerate(pivots):
        vector[col] = reduced[row, free]  # minus is plus in characteristic 2
    return vector.tolist()


def _solve(matrix: np.ndarray, rhs: np.ndarray) -> list[int]:
    """Solve a square, invertible system."""
    augmented = np.concatenate([matrix, rhs[:, None]], axis=1)
    reduced, _ = _row_reduce(augmented)
    return reduced[:, -1].tolist()


# --- parameters --------------------------------------------------------------


def parameters(n: int, k: int, r: int) -> tuple[int, int]:
    """Return the weighted degree D and the decoding radius for multiplicity r.

    Q needs more monomials x^a y^b with a + (k-1) b <= D than there are
    constraints, n r (r+1) / 2. A polynomial h of degree < k that agrees with
    the received word in more than D / r places is then a root of Q.
    """
    if not 2 <= k < n:
        raise ValueError("need 2 <= k < n")
    w = k - 1
    constraints = n * r * (r + 1) // 2
    degree = 0
    while sum(degree - w * b + 1 for b in range(degree // w + 1)) <= constraints:
        degree += 1
    return degree, n - degree // r - 1


def best_multiplicity(n: int, k: int, largest: int = 6) -> int:
    """Return the smallest multiplicity up to `largest` that reaches the largest radius.

    The linear system has n r (r+1) / 2 rows, so large r is slow.
    """
    radii = [parameters(n, k, r)[1] for r in range(1, largest + 1)]
    return radii.index(max(radii)) + 1


def radius(n: int, k: int) -> int:
    """Return the radius of `list_decode` with the default multiplicity."""
    return parameters(n, k, best_multiplicity(n, k))[1]


# --- interpolation -------------------------------------------------------------


def interpolate(
    xs: Sequence[int], ys: Sequence[int], k: int, r: int, degree: int
) -> np.ndarray:
    """Return Q as an array [x degree, y degree], with multiplicity r at each point.

    Q has multiplicity r at (x0, y0) when every Hasse derivative of order
    u + v < r vanishes there:
        sum over a, b of C(a, u) C(b, v) q_ab x0^(a-u) y0^(b-v) = 0.
    Binomial coefficients are taken mod 2: C(a, u) is odd exactly when the
    bits of u are a subset of the bits of a (Lucas).
    """
    w = k - 1
    monomials = [
        (a, b) for b in range(degree // w + 1) for a in range(degree - w * b + 1)
    ]
    a_exp = np.array([a for a, _ in monomials])
    b_exp = np.array([b for _, b in monomials])
    rows = []
    for x0, y0 in zip(xs, ys):
        for u in range(r):
            for v in range(r - u):
                # C(a, u) = 0 when a < u, and then a & u != u, so this masks it too.
                odd = ((a_exp & u) == u) & ((b_exp & v) == v)
                x_powers = _powers(x0, np.maximum(a_exp - u, 0))
                y_powers = _powers(y0, np.maximum(b_exp - v, 0))
                rows.append(np.where(odd, _mul(x_powers, y_powers), 0))
    coefficients = null_vector(np.array(rows))
    q = np.zeros((degree + 1, degree // w + 1), dtype=np.int64)
    for (a, b), c in zip(monomials, coefficients):
        q[a, b] = c
    return q


# --- root finding ----------------------------------------------------------------


def _substitute(q: np.ndarray, gamma: int) -> np.ndarray:
    """Return Q(x, x y + gamma).

    (x y + gamma)^b = sum over c of C(b, c) x^c y^c gamma^(b-c).
    """
    a_size, b_size = q.shape
    out = np.zeros((a_size + b_size - 1, b_size), dtype=np.int64)
    for b in range(b_size):
        column = q[:, b]
        if not column.any():
            continue
        for c in range(b + 1):
            if (b & c) == c:  # C(b, c) is odd
                factor = gf256.pow(gamma, b - c)
                out[c : c + a_size, c] ^= _mul(column, factor)
    return out


def _y_roots(coefficients: np.ndarray) -> list[int]:
    """Return the field elements y with sum of coefficients[b] y^b = 0."""
    field = np.arange(256)
    total = np.zeros(256, dtype=np.int64)
    power = np.ones(256, dtype=np.int64)
    for c in coefficients:
        total ^= _mul(power, c)
        power = _mul(power, field)
    return np.nonzero(total == 0)[0].tolist()


def roots(q: np.ndarray, k: int) -> list[list[int]]:
    """Return every h of degree < k (lowest degree first) with Q(x, h(x)) = 0.

    Roth-Ruckenstein: if h = gamma + x h1, then h is a root of Q exactly when
    h1 is a root of Q(x, x y + gamma) / x^m, and gamma is a root of Q(0, y).
    """
    found = set()

    def search(q: np.ndarray, prefix: list[int]) -> None:
        if not q[:, 0].any():  # y divides Q, so the rest of h can be zero
            found.add(tuple(prefix + [0] * (k - len(prefix))))
        if len(prefix) == k:
            return
        rows = np.nonzero(q.any(axis=1))[0]
        q = q[rows[0] :]  # divide by the largest power of x
        for gamma in _y_roots(q[0]):
            search(_substitute(q, gamma), prefix + [gamma])

    search(np.asarray(q, dtype=np.int64), [])
    return sorted(list(h) for h in found)


# --- decoding ------------------------------------------------------------------


def list_decode(
    received: Sequence[int], n_parity: int, multiplicity: int | None = None
) -> list[list[int]]:
    """Return every codeword within the list decoding radius, sorted."""
    n = len(received)
    k = n - n_parity
    r = multiplicity or best_multiplicity(n, k)
    degree, limit = parameters(n, k, r)
    q = interpolate(evaluation_points(n), to_evaluations(received), k, r, degree)
    words = []
    for h in roots(q, k):
        word = from_polynomial(h, n)
        if sum(a != b for a, b in zip(word, received)) <= limit:
            words.append(word)
    return sorted(words)


def radius_bound(n: int, k: int) -> float:
    """Return the Johnson radius n - sqrt(n (k-1)), which the radius stays below."""
    return n - math.sqrt(n * (k - 1))
