# qr-damage-lab

**How much damage, and what kind, can a QR code survive?**

This project builds Reed–Solomon coding from scratch and uses Monte Carlo
damage experiments to compare its theoretical limits with simulation.
The core code uses only numpy.

## Results in brief

- **Random damage follows the theory.** With modules flipped independently, the
  binomial formula predicts decoding success; 121 of 125 simulated points lie
  within 1.96 standard errors of it. Level H survives 2% flipped modules 99% of
  the time.
- **Bursts are milder than scattered damage.** Reed–Solomon counts damaged
  symbols, not modules, and a stain puts many modules into few symbols.
- **Interleaving is what makes bursts harmless.** At level H of a version 4
  symbol, every stain up to 12 × 12 modules is decoded wherever it falls;
  without interleaving the limit is 5 × 5.
- **List decoding goes past half the minimum distance.** The Guruswami–Sudan
  decoder corrects 11 instead of 8 damaged symbols in the level H block of a
  version 1 symbol. In 7 200 trials it never returned more than one candidate.

## Layout

```
src/rs/           GF(256), polynomials, encoder, decoder, list decoder
src/qr/           where codewords sit in a QR symbol (versions 1 to 6)
src/experiments/  random damage, burst damage, damage map, list decoding
tests/            pytest suite; reedsolo and qrcode are used here only
notebooks/        one notebook that walks through everything
figures/          the figures in this README
```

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

## Damage map: where a stain hurts

A 13 × 13 stain, one size above the largest that is always decoded at level H,
is centred on every module of a version 4 symbol in turn. The map shows how many
more symbols the worst block could still lose. Every centre is computed exactly.

![Block layout and margin map, with and without interleaving](figures/damage_map.png)

With interleaving, the four blocks are mixed module by module, and the stain is
decoded from 94% of centres. The failures lie in thin horizontal bands in the
middle: there the stain damages 27 to 31 symbols, close to the 32 that the four
blocks can absorb together, and they do not split evenly, so one block takes 9 or
10. Without interleaving, each block is a solid region, and the same stain is
decoded from only 27% of centres. All of them lie within 6 modules of the edge,
where part of the stain falls outside the symbol or on function patterns.

To reproduce (takes seconds): `.venv/bin/python -m experiments.damage_map`

## List decoding beyond half the minimum distance

Beyond t errors a received word can lie close to several codewords, so no
decoder can promise a single answer. A list decoder returns all codewords within
a larger radius τ. This one follows Guruswami and Sudan:

1. The code is first rewritten as evaluations of polynomials: a word is a
   codeword exactly when its symbol of degree j is v_j · h(α^j) for one h of
   degree < k, with fixed multipliers v_j = α^j ∏_{s=n}^{254} (α^j − α^s).
2. **Interpolation:** solve a linear system over GF(256) for a nonzero Q(x, y)
   of low weighted degree that vanishes with multiplicity r at every point
   (α^j, y_j / v_j).
3. **Root finding:** every h that agrees with enough points makes y − h(x)
   divide Q. The Roth–Ruckenstein method finds them coefficient by coefficient.

Larger r gives a larger radius but a system with n·r(r+1)/2 equations. With r
at most 6, the radius for the 26-symbol block of version 1 is:

| Level | k | t (unique) | τ (list) | r | n − √(n(k−1)) |
|---|---|---|---|---|---|
| L | 19 | 3 | 4 | 5 | 4.37 |
| M | 16 | 5 | 5 | – | 6.25 (needs r = 10 to reach 6) |
| Q | 13 | 6 | 7 | 2 | 8.34 (needs r = 9 to reach 8) |
| H | 9 | 8 | 11 | 6 | 11.58 |

![Unique and list decoding under random damage](figures/list_decoding.png)

The sent word is in the list exactly when at most τ symbols are damaged, so the
binomial formula holds with τ in place of t. All 14 testable points lie within
1.96 standard errors of it. At level H with 5% of modules flipped, the unique
decoder succeeds in 45% of trials and the list decoder in 90%. In all 7 200
trials the list held at most one codeword, so in practice the list decoder
returned a unique answer even beyond t.

The tests compare the list with an exhaustive search over all 65 536 codewords
of an (8, 2) code, and check a word that lies between two codewords.

Limitations: a QR reader has no use for a list with several candidates unless
it can choose between them (for example by a checksum in the data). One decode
takes up to 0.7 s in pure Python. The radius proof gives only a lower bound,
τ > n − 1 − √(n(k−1)(1 + 1/r)); the upper limit was checked numerically.

To reproduce (takes about 35 minutes): `.venv/bin/python -m experiments.list_decoding`

## Notebook

[`notebooks/qr_damage_lab.ipynb`](notebooks/qr_damage_lab.ipynb) walks through
the field, the encoder and decoder, the experiments with smaller trial counts,
and a list decoding example. It runs end to end in under a minute.

## Limitations

- **Damage inverts modules.** A real stain or scratch blackens or whitens them,
  so about half the covered modules keep their value. The model is pessimistic.
- **Function patterns are assumed intact.** Finder, timing, alignment and format
  patterns are never damaged here. In practice, damage to them can stop a reader
  before error correction starts.
- **The decoder uses the full capacity t.** The standard reserves part of the
  parity of some small symbols to detect wrong decodings (version 1-L corrects 2
  symbols, not 3), so a standard reader can give up earlier.
- **Only blocks of equal length.** Levels whose blocks differ in length, such
  as version 5-Q, are not handled by the interleaver.
- **Versions 1 to 6 only.** Larger versions have more alignment patterns and
  version information, which the layout code does not draw.
- **No masking, no image processing.** Under the inversion model a mask does not
  change which symbols a damage pattern hits, since both are XOR patterns.
  Reading a camera image is out of scope.

## Sources

1. I. S. Reed and G. Solomon, "Polynomial codes over certain finite fields",
   *Journal of the SIAM* 8(2), 300–304, 1960.
2. E. R. Berlekamp, *Algebraic Coding Theory*, McGraw-Hill, 1968.
3. J. L. Massey, "Shift-register synthesis and BCH decoding", *IEEE Transactions
   on Information Theory* 15(1), 122–127, 1969.
4. R. T. Chien, "Cyclic decoding procedures for Bose–Chaudhuri–Hocquenghem
   codes", *IEEE Transactions on Information Theory* 10(4), 357–363, 1964.
5. G. D. Forney, "On decoding BCH codes", *IEEE Transactions on Information
   Theory* 11(4), 549–557, 1965.
6. S. Lin and D. J. Costello, *Error Control Coding*, 2nd ed., Pearson, 2004.
7. E. B. Wilson, "Probable inference, the law of succession, and statistical
   inference", *Journal of the American Statistical Association* 22(158),
   209–212, 1927.
8. ISO/IEC 18004:2015, *QR Code bar code symbology specification*. Not consulted
   directly: block sizes come from the
   [Thonky QR code tutorial](https://www.thonky.com/qr-code-tutorial/) and are
   checked against symbols made by the `qrcode` library.
9. M. Sudan, "Decoding of Reed Solomon codes beyond the error-correction
   bound", *Journal of Complexity* 13(1), 180–193, 1997.
10. V. Guruswami and M. Sudan, "Improved decoding of Reed–Solomon and
    algebraic-geometry codes", *IEEE Transactions on Information Theory* 45(6),
    1757–1767, 1999.
11. R. M. Roth and G. Ruckenstein, "Efficient decoding of Reed–Solomon codes
    beyond half the minimum distance", *IEEE Transactions on Information Theory*
    46(1), 246–257, 2000.
12. [Reed–Solomon codes for coders](https://en.wikiversity.org/wiki/Reed%E2%80%93Solomon_codes_for_coders),
   Wikiversity.

## Development

Requires Python 3.11 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,notebook]"
.venv/bin/pytest
.venv/bin/jupyter nbconvert --to notebook --execute notebooks/qr_damage_lab.ipynb --output /tmp/check.ipynb
```

## License

MIT
