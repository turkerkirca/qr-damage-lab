# qr-damage-lab

**How much damage, and what kind, can a QR code survive?**

This project builds Reed–Solomon coding from scratch and uses Monte Carlo
damage experiments to compare its theoretical limits with simulation.

## Status

Phase 1 (done): arithmetic in the finite field GF(256), and polynomials over it.
Phase 2 (done): Reed–Solomon encoder, and decoder for errors and erasures.
The damage experiments come next.

## The field GF(256)

Each byte is a polynomial of degree at most 7 over GF(2). Addition is XOR.
Multiplication is taken modulo x⁸ + x⁴ + x³ + x² + 1 (`0x11D`), the polynomial
used by the QR standard. This polynomial is primitive, so α = 2 generates all
255 nonzero elements, and products reduce to adding discrete logarithms. The
tests compare all 65 536 products with an independent shift-and-reduce
multiplication. Associativity and distributivity are checked on random triples.

## Polynomials over GF(256)

A Reed–Solomon codeword is a polynomial with coefficients in GF(256).
Evaluation uses Horner's scheme, and long division gives the remainder that
becomes the parity symbols. The tests compare products with pointwise
multiplication at all 256 field elements, and reproduce generator polynomials
and a parity block published for QR codes.

## Encoder

The encoder is systematic: a codeword is the message followed by the remainder
of m(x)·xⁿ⁻ᵏ divided by g(x) = ∏ (x − αⁱ), i = 0 … n−k−1. The tests cross-check
it against the `reedsolo` library, which is used in tests only. They also list
all codewords of a small code to confirm that its minimum distance is n − k + 1.

## Decoder

The decoder computes syndromes, finds the error locator with Berlekamp–Massey,
its roots with a Chien search, and the error values with Forney's formula. Known
damage (erasures) is removed from the syndromes first. Decoding succeeds
whenever 2·errors + erasures ≤ n − k. Beyond that bound it either reports failure
or returns a different codeword that lies within the bound. The tests compare
the decoder with an exhaustive search over small codes, and with `reedsolo`
within the bound.

## Development

Requires Python 3.11 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```

## License

MIT
