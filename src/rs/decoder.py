"""Reed-Solomon decoder for errors and erasures.

Symbol i of a word of length n is the coefficient of x^(n-1-i), so it is
labelled by the field element alpha^(n-1-i). With E errors and R erasures,
decoding succeeds whenever 2E + R <= n_parity.

The steps are: syndromes, removal of the known erasures, Berlekamp-Massey (the
error locator), Chien search (its roots), and Forney (the error values).
"""

from collections.abc import Iterable, Sequence

from rs import gf256, poly
from rs.encoder import MAX_LENGTH


class DecodingError(Exception):
    """No codeword lies within the guaranteed correction radius."""


def _label(index: int, n: int) -> int:
    """Return the field element that labels symbol `index` of a word."""
    return gf256.pow(gf256.ALPHA, n - 1 - index)


def _locator(labels: Iterable[int]) -> poly.Poly:
    """Return the product of (1 - b*z) over the labels b."""
    result = [1]
    for b in labels:
        result = poly.mul(result, [b, 1])
    return result


def syndromes(received: Sequence[int], n_parity: int) -> list[int]:
    """Return S_i = y(alpha^i) for i = 0 .. n_parity - 1.

    All are zero exactly when the received word y is a codeword.
    """
    return [
        poly.evaluate(received, gf256.pow(gf256.ALPHA, i)) for i in range(n_parity)
    ]


def berlekamp_massey(sequence: Sequence[int]) -> tuple[poly.Poly, int]:
    """Return the shortest linear recurrence of the sequence, as (C, L).

    C(z) = 1 + c_1 z + ... + c_L z^L, and for every i >= L
    T_i + c_1 T_(i-1) + ... + c_L T_(i-L) = 0.
    """
    current, length = [1], 0
    # `previous` is the recurrence before the last change of length. It failed
    # with discrepancy `previous_gap`, `shift` steps ago.
    previous, previous_gap, shift = [1], 1, 1
    for i in range(len(sequence)):
        gap = 0  # by how much the current recurrence misses T_i (deg C <= L <= i)
        for s, c in enumerate(reversed(current)):
            gap = gf256.add(gap, gf256.mul(c, sequence[i - s]))
        if gap == 0:
            shift += 1
            continue
        # Cancel the gap with a shifted, rescaled copy of the older failure.
        factor = gf256.div(gap, previous_gap)
        corrected = poly.add(current, poly.scale(previous, factor) + [0] * shift)
        if 2 * length <= i:
            length = i + 1 - length
            previous, previous_gap, shift = current, gap, 1
        else:
            shift += 1
        current = corrected
    return current, length


def chien_search(locator: poly.Poly, n: int) -> list[int]:
    """Return the symbol indices whose label b satisfies locator(1/b) = 0.

    Labels are visited as alpha^0, alpha^1, ... Going from one to the next
    multiplies the term of degree s by alpha^(-s), so no powers are recomputed.
    """
    terms = list(reversed(locator))
    steps = [gf256.pow(gf256.ALPHA, -s) for s in range(len(terms))]
    indices = []
    for exponent in range(n):
        value = 0
        for term in terms:
            value = gf256.add(value, term)
        if value == 0:
            indices.append(n - 1 - exponent)
        terms = [gf256.mul(t, step) for t, step in zip(terms, steps)]
    return indices[::-1]


def _forney(locator: poly.Poly, evaluator: poly.Poly, label: int) -> int:
    """Return the error value at a label: b * Omega(1/b) / Lambda'(1/b)."""
    x = gf256.inv(label)
    numerator = gf256.mul(label, poly.evaluate(evaluator, x))
    return gf256.div(numerator, poly.evaluate(poly.derivative(locator), x))


def decode(
    received: Sequence[int], n_parity: int, erasures: Iterable[int] = ()
) -> list[int]:
    """Return the codeword nearest to `received`, message and parity included.

    `erasures` lists the indices of symbols known to be unreliable. Raises
    DecodingError if no codeword satisfies 2*errors + erasures <= n_parity.
    If there is one, it is unique. It need not be the one that was sent when
    the damage exceeded this bound.
    """
    n = len(received)
    erased = sorted(set(erasures))
    if n_parity < 1:
        raise ValueError("at least one parity symbol is required")
    if n <= n_parity:
        raise ValueError("word is too short for this many parity symbols")
    if n > MAX_LENGTH:
        raise ValueError(f"word is longer than {MAX_LENGTH} symbols")
    if any(not 0 <= symbol <= 255 for symbol in received):
        raise ValueError("every symbol must lie in 0..255")
    if any(not 0 <= i < n for i in erased):
        raise ValueError("erasure index lies outside the word")
    if len(erased) > n_parity:
        raise DecodingError("more erasures than parity symbols")

    syndrome_poly = poly.normalize(syndromes(received, n_parity)[::-1])
    erasure_locator = _locator(_label(i, n) for i in erased)

    # Multiplying by the erasure locator removes the erasures from the later
    # coefficients, which then depend on the unknown errors alone.
    product = poly.mul(syndrome_poly, erasure_locator)[-n_parity:]
    modified = [0] * (n_parity - len(product)) + product
    error_locator, n_errors = berlekamp_massey(modified[::-1][len(erased) :])
    if 2 * n_errors + len(erased) > n_parity:
        raise DecodingError("too many errors")

    errors = chien_search(error_locator, n)
    if len(errors) != n_errors or not set(errors).isdisjoint(erased):
        raise DecodingError("error locator has no valid set of positions")

    locator = poly.mul(error_locator, erasure_locator)
    evaluator = poly.normalize(poly.mul(syndrome_poly, locator)[-n_parity:])
    corrected = list(received)
    for i in errors + erased:
        value = _forney(locator, evaluator, _label(i, n))
        corrected[i] = gf256.add(corrected[i], value)
    return corrected
