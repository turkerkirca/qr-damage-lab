"""Systematic Reed-Solomon encoder, with the parameters used by QR codes."""

from collections.abc import Sequence

from rs import gf256, poly

MAX_LENGTH = gf256.ORDER  # alpha has order 255, so it labels 255 positions


def generator(n_parity: int) -> poly.Poly:
    """Return g(x) = (x - alpha^0)(x - alpha^1)...(x - alpha^(n_parity - 1))."""
    if n_parity < 1:
        raise ValueError("at least one parity symbol is required")
    g = [1]
    for i in range(n_parity):
        g = poly.mul(g, [1, gf256.pow(gf256.ALPHA, i)])  # -a = a
    return g


def encode(message: Sequence[int], n_parity: int) -> list[int]:
    """Return the codeword: the message followed by n_parity parity symbols.

    The parity is the remainder of m(x) * x^n_parity divided by g(x). Adding it
    makes the codeword divisible by g(x).
    """
    if len(message) == 0:
        raise ValueError("message is empty")
    if len(message) + n_parity > MAX_LENGTH:
        raise ValueError(f"codeword is longer than {MAX_LENGTH} symbols")
    if any(not 0 <= symbol <= 255 for symbol in message):
        raise ValueError("every symbol must lie in 0..255")
    message = list(message)
    _, parity = poly.divmod(message + [0] * n_parity, generator(n_parity))
    # poly strips leading zeros, but the parity block has a fixed length.
    padding = [0] * (n_parity - len(parity))
    return message + padding + parity
