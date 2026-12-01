"""Arithmetic in the finite field GF(256), as used by QR codes.

A byte b7...b0 stands for the polynomial b7*x^7 + ... + b0 over GF(2). Products
are taken modulo the primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11D).

Because 0x11D is primitive, alpha = 2 (the polynomial x) generates all 255
nonzero elements. Writing a = alpha^i and b = alpha^j turns multiplication into
addition of exponents: a * b = alpha^(i + j).
"""

PRIMITIVE_POLY = 0x11D
ALPHA = 2
ORDER = 255  # size of the multiplicative group


def _build_tables() -> tuple[tuple[int, ...], tuple[int, ...]]:
    exp = [0] * (2 * ORDER)
    log = [0] * 256  # log[0] is a placeholder: zero has no logarithm
    value = 1
    for i in range(ORDER):
        # Two periods, so that EXP[i + j] needs no reduction modulo 255.
        exp[i] = exp[i + ORDER] = value
        log[value] = i
        # Multiply by alpha = x: shift left, then reduce if x^8 appeared.
        value <<= 1
        if value & 0x100:
            value ^= PRIMITIVE_POLY
    return tuple(exp), tuple(log)


EXP, LOG = _build_tables()


def add(a: int, b: int) -> int:
    """Return a + b. Coefficients add modulo 2, which is bitwise XOR."""
    return a ^ b


def sub(a: int, b: int) -> int:
    """Return a - b. Equal to a + b, since -1 = 1 in characteristic 2."""
    return a ^ b


def mul(a: int, b: int) -> int:
    """Return a * b."""
    if a == 0 or b == 0:
        return 0
    return EXP[LOG[a] + LOG[b]]


def inv(a: int) -> int:
    """Return the multiplicative inverse of a."""
    if a == 0:
        raise ZeroDivisionError("0 has no inverse in GF(256)")
    return EXP[ORDER - LOG[a]]


def div(a: int, b: int) -> int:
    """Return a / b."""
    if b == 0:
        raise ZeroDivisionError("division by zero in GF(256)")
    if a == 0:
        return 0
    return EXP[LOG[a] - LOG[b] + ORDER]


def pow(a: int, n: int) -> int:
    """Return a^n for any integer n, with the convention 0^0 = 1."""
    if a == 0:
        if n < 0:
            raise ZeroDivisionError("0 has no inverse in GF(256)")
        return 1 if n == 0 else 0
    return EXP[(LOG[a] * n) % ORDER]
