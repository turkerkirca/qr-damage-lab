"""Damage map: where on a QR symbol a stain does the most harm.

A square stain is centred on every module in turn. For each centre the map
shows the margin: how many more symbols the worst block could lose before the
symbol can no longer be decoded. A negative margin means decoding fails.

Everything here is computed exactly, without random trials.
Run `python -m experiments.damage_map` to reproduce the figure.
"""

from pathlib import Path

import numpy as np

from experiments.burst_damage import block_errors, codeword_hits
from qr import layout

VERSION = 4
LEVEL = "H"
N_BLOCKS, N_PARITY = 4, 16
SIDE = 13


def block_map(version: int, n_blocks: int, interleaved: bool) -> np.ndarray:
    """Return the block that owns each module, or -1 outside the codewords."""
    size = layout.symbol_size(version)
    modules = layout.codeword_modules(version)
    n_codewords = len(modules)
    index = np.arange(n_codewords)
    if interleaved:
        owner = index % n_blocks
    else:
        owner = index // (n_codewords // n_blocks)
    blocks = np.full((size, size), -1)
    blocks[modules[..., 0], modules[..., 1]] = owner[:, None]
    return blocks


def centred_stain(size: int, side: int, row: int, col: int) -> np.ndarray:
    """Return a square stain centred on a module, cut off at the symbol edge.

    A stain of even side has one more row above its centre than below, and one
    more column to the left than to the right.
    """
    top, left = row - side // 2, col - side // 2
    mask = np.zeros((size, size), dtype=bool)
    mask[max(top, 0) : top + side, max(left, 0) : left + side] = True
    return mask


def margin_map(
    version: int, side: int, n_blocks: int, n_parity: int, interleaved: bool
) -> np.ndarray:
    """Return t minus the damaged symbols of the worst block, for every centre."""
    size = layout.symbol_size(version)
    modules = layout.codeword_modules(version)
    t = n_parity // 2
    margin = np.empty((size, size), dtype=int)
    for row in range(size):
        for col in range(size):
            hits = codeword_hits(centred_stain(size, side, row, col), modules)
            worst = block_errors(hits.any(axis=1), n_blocks, interleaved).max()
            margin[row, col] = t - worst
    return margin


def plot(path: Path, side: int = SIDE) -> dict[str, float]:
    """Draw the block layout and the margin map, with and without interleaving.

    Returns the share of centres from which the symbol is still decoded.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Rectangle

    surface, ink, muted = "#fcfcfb", "#0b0b0b", "#52514e"
    function = "#d9d8d4"
    # Not blue or orange, which the margin scale uses.
    block_colors = ["#1baf7a", "#eda100", "#e87ba4", "#6250d6"]
    # Diverging: orange below zero (decoding fails), blue above, grey at zero.
    failing = ["#a63f0c", "#d0571b", "#eb6834", "#f4a77f", "#fad5c0"]
    spare = ["#c9ddf5", "#93bdec", "#5a9be2", "#2a78d6", "#1a5aa8", "#103f78"]
    t = N_PARITY // 2

    size = layout.symbol_size(VERSION)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(9, 9.4), facecolor=surface)
    shares = {}
    for axis_row, (name, interleaved) in zip(
        axes, (("interleaved", True), ("not interleaved", False))
    ):
        blocks = block_map(VERSION, N_BLOCKS, interleaved)
        layout_axis, margin_axis = axis_row
        layout_axis.imshow(
            blocks,
            cmap=ListedColormap([function] + block_colors),
            norm=BoundaryNorm(np.arange(-1.5, N_BLOCKS), N_BLOCKS + 1),
            interpolation="nearest",
        )
        layout_axis.set_title(
            f"Which block owns each module ({name})", loc="left", color=ink, fontsize=10
        )

        margin = margin_map(VERSION, side, N_BLOCKS, N_PARITY, interleaved)
        shares[name] = float(np.mean(margin >= 0))
        low = -len(failing)
        clipped = np.clip(margin, low, len(spare))
        margin_axis.imshow(
            clipped,
            cmap=ListedColormap(failing + ["#e4e3df"] + spare),
            norm=BoundaryNorm(
                np.arange(low - 0.5, len(spare) + 1), len(failing) + 1 + len(spare)
            ),
            interpolation="nearest",
        )
        # The stain size, drawn in the bottom left corner.
        margin_axis.add_patch(
            Rectangle((-0.5, size - 0.5 - side), side, side, fill=False,
                      edgecolor=ink, linewidth=1.5, linestyle="--")
        )
        margin_axis.set_title(
            f"Spare symbols after a {side} × {side} stain ({name})\n"
            f"decoded from {shares[name]:.0%} of centres",
            loc="left", color=ink, fontsize=10,
        )
        for axis in axis_row:
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)

    block_handles = [
        Rectangle((0, 0), 1, 1, color=c, label=f"block {i + 1}")
        for i, c in enumerate(block_colors)
    ] + [Rectangle((0, 0), 1, 1, color=function, label="function pattern")]
    axes[1][0].legend(
        handles=block_handles, loc="upper center", bbox_to_anchor=(0.5, -0.02),
        ncols=3, frameon=False, labelcolor=muted, fontsize=9,
    )
    scale = fig.add_axes((0.56, 0.055, 0.38, 0.018))
    levels = np.arange(-len(failing), len(spare) + 1)
    scale.imshow(
        levels[None, :],
        cmap=ListedColormap(failing + ["#e4e3df"] + spare),
        aspect="auto",
    )
    scale.set_yticks([])
    scale.set_xticks(range(len(levels)))
    labels = [str(v) for v in levels]
    labels[0], labels[-1] = f"≤{levels[0]}", f"≥{levels[-1]}"
    scale.set_xticklabels(labels, color=muted, fontsize=8)
    scale.tick_params(length=0)
    for spine in scale.spines.values():
        spine.set_visible(False)
    scale.set_title(
        "spare symbols in the worst block (below 0: not decoded)",
        color=muted, fontsize=9, loc="left",
    )

    fig.suptitle(
        "Damage map: where a stain hurts", x=0.02, y=0.985, ha="left",
        color=ink, fontweight="bold", fontsize=12,
    )
    fig.text(
        0.02, 0.95,
        f"QR version {VERSION}, level {LEVEL}: {N_BLOCKS} blocks, each corrects "
        f"t = {t} symbols. Each pixel on the right is the centre of a stain;\n"
        "the dashed square shows its size. Exact: every centre is computed.",
        color=muted, va="center",
    )
    fig.subplots_adjust(left=0.03, right=0.97, top=0.88, bottom=0.13, hspace=0.22, wspace=0.08)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)
    return shares


def main() -> None:
    shares = plot(Path("figures/damage_map.png"))
    for name, share in shares.items():
        print(f"{SIDE} x {SIDE} stain, {name}: decoded from {share:.1%} of centres")


if __name__ == "__main__":
    main()
