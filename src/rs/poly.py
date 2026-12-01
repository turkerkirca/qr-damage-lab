"""Polynomials over GF(256).

A polynomial is a list of coefficients, highest degree first: [3, 0, 1] is
3x^2 + 1. This is the order in which QR codewords are transmitted. Results are
normalized (no leading zeros), and the zero polynomial is [0].
"""

from rs import gf256

Poly = list[int]


def normalize(p: Poly) -> Poly:
    """Return a copy of p without leading zeros."""
    for i, c in enumerate(p):
        if c != 0:
            return p[i:]
    return [0]


def degree(p: Poly) -> int:
    """Return the degree of p, with the convention deg 0 = -1."""
    p = normalize(p)
    return -1 if p == [0] else len(p) - 1


def evaluate(p: Poly, x: int) -> int:
    """Return p(x), by Horner's scheme."""
    result = 0
    for c in p:
        result = gf256.add(gf256.mul(result, x), c)
    return result


def add(p: Poly, q: Poly) -> Poly:
    """Return p + q. Equal to p - q in characteristic 2."""
    if len(p) < len(q):
        p, q = q, p
    result = list(p)
    offset = len(p) - len(q)
    for i, c in enumerate(q):
        result[offset + i] = gf256.add(result[offset + i], c)
    return normalize(result)


def scale(p: Poly, c: int) -> Poly:
    """Return c * p for a field element c."""
    return normalize([gf256.mul(a, c) for a in p])


def mul(p: Poly, q: Poly) -> Poly:
    """Return p * q."""
    p, q = normalize(p), normalize(q)
    result = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            result[i + j] = gf256.add(result[i + j], gf256.mul(a, b))
    return normalize(result)


def divmod(p: Poly, d: Poly) -> tuple[Poly, Poly]:
    """Return (q, r) with p = q*d + r and deg r < deg d, by long division."""
    d = normalize(d)
    if d == [0]:
        raise ZeroDivisionError("division by the zero polynomial")
    work = normalize(p)
    n_steps = len(work) - len(d) + 1
    if n_steps <= 0:
        return [0], work
    # Each step cancels the current leading term of `work`. Its quotient
    # coefficient is stored in the slot that has just become zero.
    for i in range(n_steps):
        factor = gf256.div(work[i], d[0])
        work[i] = factor
        for j in range(1, len(d)):
            work[i + j] = gf256.sub(work[i + j], gf256.mul(factor, d[j]))
    return normalize(work[:n_steps]), normalize(work[n_steps:])


def derivative(p: Poly) -> Poly:
    """Return the formal derivative of p.

    The coefficient of x^(k-1) is k times the coefficient of x^k. In
    characteristic 2 this keeps odd k and kills even k.
    """
    n = len(p) - 1
    return normalize([c if (n - i) % 2 else 0 for i, c in enumerate(p[:-1])])
