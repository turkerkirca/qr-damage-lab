"""Random damage: Monte Carlo decoding success against the binomial theory.

Every module (black or white square) is flipped independently with probability
p. A symbol is 8 modules, and a block of n symbols decodes to the sent word
exactly when at most t = floor(n_parity / 2) of its symbols are damaged.

Run `python -m experiments.random_damage` to reproduce the figure and table.
"""

import math
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

from rs import decoder, encoder

SEED = 2026
TRIALS = 10_000

# QR version 1: a single block of 26 symbols.
BLOCK_LENGTH = 26
PARITY_SYMBOLS = {"L": 7, "M": 10, "Q": 13, "H": 17}


class Outcome(NamedTuple):
    """How many trials gave the sent word, another codeword, or a failure."""

    correct: int
    wrong: int
    failed: int


def symbol_error_probability(p: float) -> float:
    """Return the probability that at least one of 8 modules is flipped."""
    return 1 - (1 - p) ** 8


def success_probability(n: int, n_parity: int, p: float) -> float:
    """Return the probability that at most t of n symbols are damaged."""
    p_s = symbol_error_probability(p)
    t = n_parity // 2
    return sum(
        math.comb(n, j) * p_s**j * (1 - p_s) ** (n - j) for j in range(t + 1)
    )


def damage(word: Sequence[int], p: float, rng: np.random.Generator) -> list[int]:
    """Return the word with each module flipped independently with probability p."""
    flips = rng.random((len(word), 8)) < p
    masks = np.packbits(flips, axis=1)[:, 0]
    return (np.array(word, dtype=np.uint8) ^ masks).tolist()


def simulate(
    n: int, n_parity: int, p: float, trials: int, rng: np.random.Generator
) -> Outcome:
    """Encode, damage and decode random messages, and count the outcomes.

    The result is compared with the sent word. A decoder that reports no
    failure may still have found a different codeword.
    """
    correct = wrong = failed = 0
    for _ in range(trials):
        message = rng.integers(256, size=n - n_parity).tolist()
        sent = encoder.encode(message, n_parity)
        try:
            result = decoder.decode(damage(sent, p, rng), n_parity)
        except decoder.DecodingError:
            failed += 1
            continue
        if result == sent:
            correct += 1
        else:
            wrong += 1
    return Outcome(correct, wrong, failed)


def wilson_interval(
    successes: int, trials: int, z: float = 1.96
) -> tuple[float, float]:
    """Return the Wilson confidence interval for a success probability.

    Unlike estimate +/- z standard errors, it stays inside [0, 1] and does not
    collapse to a point at 0 or `trials` successes.
    """
    estimate = successes / trials
    scale = 1 + z**2 / trials
    centre = (estimate + z**2 / (2 * trials)) / scale
    half = z / scale * math.sqrt(
        estimate * (1 - estimate) / trials + z**2 / (4 * trials**2)
    )
    return max(0.0, centre - half), min(1.0, centre + half)


def run(trials: int = TRIALS) -> list[dict]:
    """Simulate every error correction level over a range of damage rates."""
    rows = []
    rates = np.round(np.arange(0.0025, 0.1001, 0.0025), 4).tolist()
    for level_index, (level, n_parity) in enumerate(PARITY_SYMBOLS.items()):
        for p_index, p in enumerate(rates):
            # One independent stream per point: results do not depend on order.
            rng = np.random.default_rng([SEED, level_index, p_index])
            outcome = simulate(BLOCK_LENGTH, n_parity, p, trials, rng)
            theory = success_probability(BLOCK_LENGTH, n_parity, p)
            rows.append(
                {"level": level, "p": p, "theory": theory, "outcome": outcome}
            )
    return rows


def plot(rows: list[dict], trials: int, path: Path) -> None:
    """Draw theory and simulation, and their difference in standard errors."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, muted, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    colors = {"L": "#2a78d6", "M": "#eb6834", "Q": "#1baf7a", "H": "#eda100"}
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(8, 7.2), sharex=True, height_ratios=[2.4, 1], facecolor=surface
    )
    for axis in (top, bottom):
        axis.set_facecolor(surface)
        axis.grid(color=grid, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=muted, length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)

    dense = np.linspace(0, 0.102, 400)
    for level, n_parity in PARITY_SYMBOLS.items():
        mine = [r for r in rows if r["level"] == level]
        p = np.array([r["p"] for r in mine])
        observed = np.array([r["outcome"].correct for r in mine]) / trials
        theory = np.array([r["theory"] for r in mine])
        bounds = [wilson_interval(r["outcome"].correct, trials) for r in mine]
        low, high = np.array(bounds).T
        curve = [success_probability(BLOCK_LENGTH, n_parity, x) for x in dense]
        label = f"{level}: {n_parity} parity symbols, t = {n_parity // 2}"
        top.plot(dense, curve, color=colors[level], linewidth=2)
        top.errorbar(
            p, observed, yerr=np.clip([observed - low, high - observed], 0, None),
            fmt="o", color=colors[level], markersize=6, markeredgecolor=surface,
            markeredgewidth=1, elinewidth=1, label=label,
        )
        # Direct label where the curve is half way down.
        half = dense[np.argmin(np.abs(np.array(curve) - 0.5))]
        top.annotate(
            level, (half, 0.5), xytext=(7, 4), textcoords="offset points",
            color=ink, fontweight="bold",
        )
        # Standardized difference, where the normal approximation is sound.
        usable = np.minimum(theory, 1 - theory) * trials >= 10
        error = np.sqrt(theory * (1 - theory) / trials)
        bottom.plot(
            p[usable], ((observed - theory)[usable] / error[usable]), "o",
            color=colors[level], markersize=6, markeredgecolor=surface,
        )

    top.set_ylabel("probability of correct decoding", color=muted)
    top.set_ylim(-0.02, 1.04)
    top.set_title(
        "Random damage: simulation follows the binomial theory\n",
        loc="left", color=ink, fontweight="bold",
    )
    top.text(
        0, 1.03,
        f"QR version 1 block. Lines: theory. Dots: {trials:,} trials each "
        "(95% interval: about a dot).",
        transform=top.transAxes, color=muted,
    )
    top.legend(frameon=False, labelcolor=muted, loc="upper right")
    bottom.axhspan(-1.96, 1.96, color="#0b0b0b", alpha=0.05, linewidth=0)
    bottom.axhline(0, color=muted, linewidth=1)
    bottom.set_ylim(-3.5, 3.5)
    bottom.set_yticks([-2, 0, 2])
    bottom.set_xlim(0, 0.102)
    bottom.set_ylabel("difference\n(standard errors)", color=muted)
    bottom.set_xlabel("probability p that a module is flipped", color=muted)
    fig.align_ylabels()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)


def main() -> None:
    rows = run()
    plot(rows, TRIALS, Path("figures/random_damage.png"))
    print("level       p  theory  observed   wrong")
    for r in rows:
        outcome = r["outcome"]
        print(
            f"{r['level']:>5}  {r['p']:.4f}  {r['theory']:.4f}"
            f"    {outcome.correct / TRIALS:.4f}  {outcome.wrong:6d}"
        )
    total_wrong = sum(r["outcome"].wrong for r in rows)
    print(f"wrong codewords: {total_wrong} in {len(rows) * TRIALS:,} trials")
    z = [
        (r["outcome"].correct / TRIALS - r["theory"])
        / math.sqrt(r["theory"] * (1 - r["theory"]) / TRIALS)
        for r in rows
        if min(r["theory"], 1 - r["theory"]) * TRIALS >= 10
    ]
    inside = sum(abs(value) <= 1.96 for value in z)
    print(f"within 1.96 standard errors: {inside} of {len(z)} points")
    print(
        f"mean z = {np.mean(z):.3f}, std z = {np.std(z):.3f}, "
        f"max |z| = {max(map(abs, z)):.2f}"
    )


if __name__ == "__main__":
    main()
