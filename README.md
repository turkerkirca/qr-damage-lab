# qr-damage-lab

**How much damage, and what kind, can a QR code survive?**

This project builds Reed–Solomon coding from scratch and uses Monte Carlo
damage experiments to compare its theoretical limits with simulation.

## Status

Phase 1 (in progress): arithmetic in the finite field GF(256) is done.
Polynomials, the encoder/decoder and the damage experiments come next.

## The field GF(256)

Each byte is a polynomial of degree at most 7 over GF(2). Addition is XOR.
Multiplication is taken modulo x⁸ + x⁴ + x³ + x² + 1 (`0x11D`), the polynomial
used by the QR standard. This polynomial is primitive, so α = 2 generates all
255 nonzero elements, and products reduce to adding discrete logarithms. The
tests check the field axioms exhaustively, against an independent
shift-and-reduce multiplication.

## Development

Requires Python 3.11 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```

## License

MIT
