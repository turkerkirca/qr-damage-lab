"""Burst damage: stains and scratches, with and without interleaving.

Damage is drawn on the module grid of a version 4 QR symbol and flips every
module it covers. The same damaged modules are applied to two layouts of the
same Reed-Solomon blocks: interleaved, as the QR standard requires, and simply
concatenated. A third run scatters an equal number of flipped modules at random.

Run `python -m experiments.burst_damage` to reproduce the figure and table.
"""

import math
from functools import cache
from pathlib import Path

import numpy as np

from experiments.random_damage import wilson_interval
from qr import layout
from rs import decoder, encoder

SEED = 2027
TRIALS = 2_000

VERSION = 4
N_CODEWORDS = layout.CODEWORDS[VERSION]
# Blocks and parity symbols per block. These levels have blocks of equal length.
LEVELS = {"M": (2, 18), "Q": (2, 26), "H": (4, 16)}

STAIN_SIDES = list(range(1, 21))
SCRATCH_WIDTHS = [0.5 * i for i in range(1, 13)]


# --- shapes on the module grid --------------------------------------------


def stain(size: int, side: int, rng: np.random.Generator) -> np.ndarray:
    """Return a square stain at a uniformly random place inside the symbol."""
    row, col = rng.integers(size - side + 1, size=2)
    mask = np.zeros((size, size), dtype=bool)
    mask[row : row + side, col : col + side] = True
    return mask


def scratch_through(
    size: int, width: float, row: float, col: float, angle: float
) -> np.ndarray:
    """Return a straight scratch through a point, across the whole symbol.

    It covers the modules whose centre is within width/2 of its centre line.
    Angle 0 is horizontal, and pi/4 runs from top left to bottom right.
    """
    rows, cols = np.mgrid[:size, :size]
    distance = np.abs((rows - row) * math.cos(angle) - (cols - col) * math.sin(angle))
    return distance <= width / 2 + 1e-9


def scratch(size: int, width: float, rng: np.random.Generator) -> np.ndarray:
    """Return a scratch through a random point, in a random direction."""
    row, col = rng.uniform(-0.5, size - 0.5, size=2)
    return scratch_through(size, width, row, col, rng.uniform(0, math.pi))


def codeword_hits(mask: np.ndarray, modules: np.ndarray) -> np.ndarray:
    """Return which bits of which codewords the mask covers, as [codeword, bit]."""
    return mask[modules[..., 0], modules[..., 1]]


def scatter(
    count: int, shape: tuple[int, int], rng: np.random.Generator
) -> np.ndarray:
    """Return `count` hits, placed uniformly at random."""
    hits = np.zeros(math.prod(shape), dtype=bool)
    hits[rng.choice(hits.size, size=count, replace=False)] = True
    return hits.reshape(shape)


# --- survival -------------------------------------------------------------


def block_errors(
    symbols: np.ndarray, n_blocks: int, interleaved: bool
) -> np.ndarray:
    """Return the number of damaged symbols in each block."""
    if interleaved:
        return symbols.reshape(-1, n_blocks).sum(axis=0)
    return symbols.reshape(n_blocks, -1).sum(axis=1)


def survives(
    symbols: np.ndarray, n_blocks: int, n_parity: int, interleaved: bool
) -> bool:
    """Return whether no block has more than t damaged symbols."""
    worst = block_errors(symbols, n_blocks, interleaved).max()
    return bool(worst <= n_parity // 2)


def decodes(
    hits: np.ndarray,
    n_blocks: int,
    n_parity: int,
    interleaved: bool,
    rng: np.random.Generator,
) -> bool:
    """Encode a random message, flip the hit modules, decode, and compare."""
    k = len(hits) // n_blocks - n_parity
    sent = [
        encoder.encode(rng.integers(256, size=k).tolist(), n_parity)
        for _ in range(n_blocks)
    ]
    stream = layout.interleave(sent) if interleaved else layout.concatenate(sent)
    masks = np.packbits(hits, axis=1)[:, 0]
    received = (np.array(stream, dtype=np.uint8) ^ masks).tolist()
    if interleaved:
        blocks = layout.deinterleave(received, n_blocks)
    else:
        blocks = layout.split(received, n_blocks)
    try:
        return [decoder.decode(block, n_parity) for block in blocks] == sent
    except decoder.DecodingError:
        return False


def exact_stain_survival(
    version: int, side: int, n_blocks: int, n_parity: int, interleaved: bool
) -> float:
    """Return the fraction of all stain positions that can be decoded."""
    size = layout.symbol_size(version)
    modules = layout.codeword_modules(version)
    results = []
    for row in range(size - side + 1):
        for col in range(size - side + 1):
            mask = np.zeros((size, size), dtype=bool)
            mask[row : row + side, col : col + side] = True
            symbols = codeword_hits(mask, modules).any(axis=1)
            results.append(survives(symbols, n_blocks, n_parity, interleaved))
    return float(np.mean(results))


def _multiply(a: list[int], b: list[int]) -> list[int]:
    """Return the product of two integer polynomials, lowest degree first."""
    result = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            result[i + j] += x * y
    return result


@cache
def _surviving_patterns(n_blocks: int, n: int, t: int) -> list[int]:
    """Return, for each number of hits, how many placements leave all blocks alive.

    A damaged symbol contributes (1 + z)^8 - 1, where z marks a hit module. One
    block contributes the sum over j <= t of C(n, j) * ((1 + z)^8 - 1)^j.
    """
    damaged = [0] + [math.comb(8, i) for i in range(1, 9)]
    block = [0] * (8 * t + 1)
    power = [1]
    for j in range(t + 1):
        for i, c in enumerate(power):
            block[i] += math.comb(n, j) * c
        power = _multiply(power, damaged)
    total = [1]
    for _ in range(n_blocks):
        total = _multiply(total, block)
    return total


def exact_scatter_survival(count: int, n_blocks: int, n: int, n_parity: int) -> float:
    """Return the decoding probability for `count` hits scattered at random.

    This is not the binomial formula: a fixed number of hits makes the modules
    dependent, which matters when the count is small.
    """
    patterns = _surviving_patterns(n_blocks, n, n_parity // 2)
    if count >= len(patterns):
        return 0.0
    return patterns[count] / math.comb(8 * n * n_blocks, count)


# --- experiment -----------------------------------------------------------


def run(trials: int = TRIALS) -> list[dict]:
    """Simulate both shapes, all sizes and all levels."""
    size = layout.symbol_size(VERSION)
    modules = layout.codeword_modules(VERSION)
    rows = []
    for level_index, (level, (n_blocks, n_parity)) in enumerate(LEVELS.items()):
        n = N_CODEWORDS // n_blocks
        for shape_index, (shape, draw, sizes) in enumerate(
            [("stain", stain, STAIN_SIDES), ("scratch", scratch, SCRATCH_WIDTHS)]
        ):
            for size_index, extent in enumerate(sizes):
                rng = np.random.default_rng(
                    [SEED, level_index, shape_index, size_index]
                )
                counts = {"interleaved": 0, "concatenated": 0, "scattered": 0}
                modules_hit = symbols_hit = scattered_symbols = mismatches = 0
                scattered_exact = []
                for _ in range(trials):
                    hits = codeword_hits(draw(size, extent, rng), modules)
                    spread = scatter(int(hits.sum()), hits.shape, rng)
                    for name, pattern, order in (
                        ("interleaved", hits, True),
                        ("concatenated", hits, False),
                        ("scattered", spread, True),
                    ):
                        ok = decodes(pattern, n_blocks, n_parity, order, rng)
                        counts[name] += ok
                        mismatches += ok != survives(
                            pattern.any(axis=1), n_blocks, n_parity, order
                        )
                    modules_hit += hits.sum()
                    symbols_hit += hits.any(axis=1).sum()
                    scattered_symbols += spread.any(axis=1).sum()
                    scattered_exact.append(
                        exact_scatter_survival(int(hits.sum()), n_blocks, n, n_parity)
                    )
                row = {
                    "level": level,
                    "shape": shape,
                    "extent": extent,
                    "counts": counts,
                    "exact": {"scattered": float(np.mean(scattered_exact))},
                    "modules": modules_hit / trials / (8 * N_CODEWORDS),
                    "symbols": symbols_hit / trials,
                    "scattered_symbols": scattered_symbols / trials,
                    "mismatches": mismatches,
                }
                if shape == "stain":
                    for name, order in (("interleaved", True), ("concatenated", False)):
                        row["exact"][name] = exact_stain_survival(
                            VERSION, extent, n_blocks, n_parity, order
                        )
                rows.append(row)
    return rows


def plot(rows: list[dict], trials: int, path: Path) -> None:
    """Draw survival against damage size for every level and shape."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, muted, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    series = {
        "interleaved": ("#2a78d6", "burst, interleaved blocks"),
        "concatenated": ("#eb6834", "burst, blocks not interleaved"),
        "scattered": ("#1baf7a", "same number of modules, scattered"),
    }
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})
    fig, axes = plt.subplots(
        len(LEVELS), 2, figsize=(9, 9.6), sharex="col", sharey=True, facecolor=surface
    )
    for axis_row, (level, (n_blocks, n_parity)) in zip(axes, LEVELS.items()):
        for axis, shape in zip(axis_row, ("stain", "scratch")):
            axis.set_facecolor(surface)
            axis.grid(color=grid, linewidth=0.8)
            axis.set_axisbelow(True)
            axis.tick_params(colors=muted, length=0)
            for spine in axis.spines.values():
                spine.set_visible(False)
            mine = [r for r in rows if (r["level"], r["shape"]) == (level, shape)]
            x = [r["extent"] for r in mine]
            for name, (color, label) in series.items():
                observed = np.array([r["counts"][name] for r in mine]) / trials
                bounds = [wilson_interval(r["counts"][name], trials) for r in mine]
                low, high = np.array(bounds).T
                if name in mine[0]["exact"]:
                    line = [r["exact"][name] for r in mine]
                else:
                    line = observed
                axis.plot(x, line, color=color, linewidth=2)
                axis.errorbar(
                    x, observed,
                    yerr=np.clip([observed - low, high - observed], 0, None),
                    fmt="o", color=color, markersize=6, markeredgecolor=surface,
                    markeredgewidth=1, elinewidth=1, label=label,
                )
            axis.set_ylim(-0.03, 1.05)
            axis.set_title(
                f"{level}: {n_blocks} blocks of {N_CODEWORDS // n_blocks}, "
                f"t = {n_parity // 2}",
                loc="left", color=ink, fontsize=10,
            )
        axis_row[0].set_ylabel("probability of decoding", color=muted)
    axes[-1][0].set_xlabel("side of square stain (modules)", color=muted)
    axes[-1][1].set_xlabel("width of scratch (modules)", color=muted)
    axes[-1][0].set_xticks([1, 5, 10, 15, 20])
    fig.suptitle(
        "Burst damage: what interleaving changes", x=0.02, y=0.985, ha="left",
        color=ink, fontweight="bold", fontsize=12,
    )
    fig.text(
        0.02, 0.945,
        f"QR version 4, {trials:,} trials per dot. Lines: exact probabilities for "
        "stains and scattered damage;\nfor scratches they only join the dots.",
        color=muted, va="center",
    )
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.93), ncols=3,
        frameon=False, labelcolor=muted,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)


def main() -> None:
    rows = run()
    plot(rows, TRIALS, Path("figures/burst_damage.png"))
    print(
        "level    shape  size  modules  symbols  scat.symbols"
        "  interleaved  concatenated  scattered  scat.exact"
    )
    for r in rows:
        c = {name: count / TRIALS for name, count in r["counts"].items()}
        print(
            f"{r['level']:>5}  {r['shape']:>7}  {r['extent']:4}   {r['modules']:6.2%}"
            f"  {r['symbols']:7.1f}  {r['scattered_symbols']:12.1f}"
            f"  {c['interleaved']:11.4f}  {c['concatenated']:12.4f}"
            f"  {c['scattered']:9.4f}  {r['exact']['scattered']:10.4f}"
        )
    z = []
    for r in rows:
        for name, exact in r["exact"].items():
            # Scattered trials have varying hit counts, so their spread is
            # smaller than this binomial error. Only stains are tested.
            if name != "scattered" and min(exact, 1 - exact) * TRIALS >= 10:
                error = math.sqrt(exact * (1 - exact) / TRIALS)
                z.append((r["counts"][name] / TRIALS - exact) / error)
    inside = sum(abs(value) <= 1.96 for value in z)
    print(f"stains within 1.96 standard errors of exact: {inside} of {len(z)} points")
    gap = max(abs(r["counts"]["scattered"] / TRIALS - r["exact"]["scattered"]) for r in rows)
    print(f"largest gap for scattered damage: {gap:.4f}")
    mismatches = sum(r["mismatches"] for r in rows)
    print(f"decoder disagreed with the symbol count: {mismatches}")


if __name__ == "__main__":
    main()
