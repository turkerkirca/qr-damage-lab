# qr-damage-lab

**How much damage, and what kind, can a QR code survive?**

This project builds Reed–Solomon coding from scratch and uses Monte Carlo
damage experiments to compare its theoretical limits with simulation.

## Status

Phase 1 (done): arithmetic in the finite field GF(256), and polynomials over it.
Phase 2 (done): Reed–Solomon encoder, and decoder for errors and erasures.
Phase 3 (done): random damage, simulation against theory.
Phase 4 (done): burst damage, with and without interleaving.
The damage map comes next.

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

## Random damage: theory and simulation

Every module is flipped independently with probability p, so a symbol of 8
modules is damaged with probability p_s = 1 − (1 − p)⁸. A block of n symbols
decodes to the sent word exactly when at most t = ⌊(n − k)/2⌋ symbols are damaged:

P(success) = Σ_{j=0}^{t} C(n, j) · p_sʲ · (1 − p_s)ⁿ⁻ʲ

![Decoding success against module damage rate](figures/random_damage.png)

The experiment uses the single 26-symbol block of a version 1 QR code, with
10 000 trials for each of 40 damage rates and 4 levels. Where the normal
approximation is sound (at least 10 expected successes and failures), 121 of 125
points lie within 1.96 standard errors of the theory; about 119 are expected. No
trial was decoded to a wrong codeword.

| Level | Parity | t | p for 99% success | p for 50% success |
|---|---|---|---|---|
| L | 7 | 3 | 0.42% | 1.86% |
| M | 10 | 5 | 0.95% | 2.99% |
| Q | 13 | 6 | 1.26% | 3.58% |
| H | 17 | 8 | 1.99% | 4.87% |

Limitations: only the data block is damaged, not the finder, timing or format
patterns. The decoder uses the full capacity t. The QR standard reserves some
parity of small symbols for detecting wrong decodings (version 1-L is specified
to correct 2 symbols, not 3), so a standard reader can give up earlier.

To reproduce (takes a few minutes): `.venv/bin/python -m experiments.random_damage`

## Burst damage and interleaving

Stains (squares) and scratches (straight lines) are drawn on the real module grid
of a version 4 QR symbol and flip every module they cover. The same damage is
applied to the Reed–Solomon blocks interleaved, as the standard requires, and
simply concatenated. A third run scatters the same number of modules at random.

![Decoding success against burst size](figures/burst_damage.png)

1. **Scattered damage is the worst kind.** The code counts symbols, not modules,
   and a burst puts many damaged modules into few symbols. At level H, a 10 × 10
   stain damages 16 of 100 symbols on average and is always decoded. The same
   number of modules, scattered, damages 58 symbols and is decoded in 1% of trials.
2. **Interleaving matters for bursts.** Without it, a burst concentrates in one
   block. At level H, every stain up to 12 × 12 modules is decoded wherever it
   falls, against 5 × 5 without interleaving.

| Level | Blocks | t | Largest stain always decoded, interleaved | Not interleaved |
|---|---|---|---|---|
| M | 2 × 50 symbols | 9 | 7 × 7 | 5 × 5 |
| Q | 2 × 50 symbols | 13 | 11 × 11 | 7 × 7 |
| H | 4 × 25 symbols | 8 | 12 × 12 | 5 × 5 |

The table comes from trying every stain position. For scattered damage the line
is also exact: a generating function counts the module patterns that leave every
block decodable. The binomial formula is only approximate there, because a fixed
number of flipped modules is not independent. Of 33 simulated stain points that
can be tested, 31 lie within 1.96 standard errors of the exact value.

The module layout is checked against symbols made by the `qrcode` library (tests
only): reading their codewords through it gives valid Reed–Solomon blocks.

Limitations: damage inverts modules, while a real stain blackens them and leaves
about half unchanged. Function patterns are assumed to be read correctly, and
damage to them is ignored. Only levels with blocks of equal length are used.

To reproduce (takes several minutes): `.venv/bin/python -m experiments.burst_damage`

## Development

Requires Python 3.11 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```

## License

MIT
