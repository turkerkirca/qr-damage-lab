"""List decoding: how much further Guruswami-Sudan reaches under random damage.

The setting is the same as in `random_damage`: the 26-symbol block of a version
1 QR code, and every module flipped independently with probability p. A trial
counts as a success when the sent word is in the list. The unique decoder is
run on the same received words for comparison.

Run `python -m experiments.list_decoding` to reproduce the figure and table.
"""

import math
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.random_damage import (
    BLOCK_LENGTH,
    PARITY_SYMBOLS,
    damage,
    success_probability,
    symbol_error_probability,
    wilson_interval,
)
from rs import decoder, encoder
from rs import list_decoder as ld

SEED = 2028
TRIALS = 300
RATES = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08]
# M gains nothing below multiplicity 10, which is too slow to simulate.
LEVELS = ["L", "Q", "H"]


def list_success_probability(n: int, n_parity: int, p: float) -> float:
    """Return the probability that the sent word is in the list.

    It is in the list exactly when at most `radius` symbols are damaged: then
    it agrees with the received word in more than D / r places and is a root of
    Q; with more damage, the final distance check removes it.
    """
    limit = ld.radius(n, n - n_parity)
    p_s = symbol_error_probability(p)
    return sum(
        math.comb(n, j) * p_s**j * (1 - p_s) ** (n - j) for j in range(limit + 1)
    )


def simulate(
    n: int, n_parity: int, p: float, trials: int, rng: np.random.Generator
) -> dict:
    """Run both decoders on the same damaged words."""
    k = n - n_parity
    result = {"in_list": 0, "missed": 0, "unique": 0, "list_sizes": Counter()}
    for _ in range(trials):
        sent = encoder.encode(rng.integers(256, size=k).tolist(), n_parity)
        received = damage(sent, p, rng)
        found = ld.list_decode(received, n_parity)
        result["list_sizes"][len(found)] += 1
        if sent in found:
            result["in_list"] += 1
        else:
            result["missed"] += 1
        try:
            result["unique"] += decoder.decode(received, n_parity) == sent
        except decoder.DecodingError:
            pass
    result["list_sizes"] = dict(sorted(result["list_sizes"].items()))
    return result


def run(trials: int = TRIALS) -> list[dict]:
    rows = []
    for level_index, level in enumerate(LEVELS):
        n_parity = PARITY_SYMBOLS[level]
        for p_index, p in enumerate(RATES):
            rng = np.random.default_rng([SEED, level_index, p_index])
            rows.append(
                {
                    "level": level,
                    "p": p,
                    "result": simulate(BLOCK_LENGTH, n_parity, p, trials, rng),
                    "list_theory": list_success_probability(BLOCK_LENGTH, n_parity, p),
                    "unique_theory": success_probability(BLOCK_LENGTH, n_parity, p),
                }
            )
    return rows


def plot(rows: list[dict], trials: int, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, muted, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    colors = {"L": "#2a78d6", "M": "#eb6834", "Q": "#1baf7a", "H": "#eda100"}
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})
    fig, axes = plt.subplots(
        1, len(LEVELS), figsize=(10, 4.2), sharey=True, facecolor=surface
    )
    rates = np.linspace(0, 0.09, 181)
    for axis, level in zip(axes, LEVELS):
        n_parity = PARITY_SYMBOLS[level]
        k = BLOCK_LENGTH - n_parity
        color = colors[level]
        axis.set_facecolor(surface)
        axis.grid(color=grid, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=muted, length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)
        unique = [success_probability(BLOCK_LENGTH, n_parity, p) for p in rates]
        listed = [list_success_probability(BLOCK_LENGTH, n_parity, p) for p in rates]
        axis.plot(rates * 100, unique, color=muted, linewidth=2, linestyle="--",
                  label="unique decoding, theory")
        axis.plot(rates * 100, listed, color=color, linewidth=2,
                  label="list decoding, theory")
        mine = [r for r in rows if r["level"] == level]
        x = np.array([r["p"] for r in mine]) * 100
        hits = [r["result"]["in_list"] for r in mine]
        observed = np.array(hits) / trials
        low, high = np.array([wilson_interval(h, trials) for h in hits]).T
        axis.errorbar(
            x, observed, yerr=np.clip([observed - low, high - observed], 0, None),
            fmt="o", color=color, markersize=6, markeredgecolor=surface,
            markeredgewidth=1, elinewidth=1, label="list decoding, simulated",
        )
        axis.set_title(
            f"{level}: corrects {n_parity // 2} → {ld.radius(BLOCK_LENGTH, k)} symbols"
            f" (r = {ld.best_multiplicity(BLOCK_LENGTH, k)})",
            loc="left", color=ink, fontsize=10,
        )
        axis.set_xlabel("modules flipped (%)", color=muted)
    axes[0].set_ylabel("probability the sent word is found", color=muted)
    fig.suptitle(
        "List decoding (Guruswami–Sudan) on the version 1 block of 26 symbols",
        x=0.01, y=0.98, ha="left", color=ink, fontweight="bold", fontsize=12,
    )
    fig.text(0.01, 0.905, f"{trials:,} trials per dot, same damaged words for both decoders.",
             color=muted)
    from matplotlib.lines import Line2D

    # Neutral swatches: each panel has its own colour.
    handles = [
        Line2D([], [], color=muted, linewidth=2, linestyle="--"),
        Line2D([], [], color=ink, linewidth=2),
        Line2D([], [], color=ink, marker="o", linestyle="none", markersize=6),
    ]
    labels = ["unique decoding, theory", "list decoding, theory",
              "list decoding, simulated (95% interval)"]
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, 0.89),
               ncols=3, frameon=False, labelcolor=muted)
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)


def main() -> None:
    print("radius by multiplicity r = 1 .. 12 (n = 26)")
    for level, n_parity in PARITY_SYMBOLS.items():
        k = BLOCK_LENGTH - n_parity
        radii = [ld.parameters(BLOCK_LENGTH, k, r)[1] for r in range(1, 13)]
        print(f"  {level}: t = {n_parity // 2}, radii {radii}, "
              f"bound {ld.radius_bound(BLOCK_LENGTH, k):.2f}")
    rows = run()
    plot(rows, TRIALS, Path("figures/list_decoding.png"))
    print("level       p   unique  unique.th   list  list.th  list sizes")
    z = []
    for r in rows:
        res = r["result"]
        print(
            f"{r['level']:>5}  {r['p']:.3f}  {res['unique'] / TRIALS:7.3f}"
            f"  {r['unique_theory']:9.3f}  {res['in_list'] / TRIALS:5.3f}"
            f"  {r['list_theory']:7.3f}  {res['list_sizes']}"
        )
        expected = r["list_theory"]
        if min(expected, 1 - expected) * TRIALS >= 10:
            z.append((res["in_list"] / TRIALS - expected)
                     / math.sqrt(expected * (1 - expected) / TRIALS))
    inside = sum(abs(v) <= 1.96 for v in z)
    print(f"list decoding within 1.96 standard errors: {inside} of {len(z)} points")
    longer = sum(
        c for r in rows for size, c in r["result"]["list_sizes"].items() if size > 1
    )
    print(f"lists with more than one word: {longer} of {len(rows) * TRIALS}")


if __name__ == "__main__":
    main()
