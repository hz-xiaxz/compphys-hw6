"""Simulated annealing for the dimer covering problem (Newman Exercise 10.11)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle
from numba import njit

from plotstyle import use_science

ROOT = Path(__file__).resolve().parent
SIDE = 50
T_START, T_STOP = 2.0, 0.04
EARLY_STEP = 10_000
TAUS = (10_000, 30_000, 100_000, 300_000, 1_000_000)
SEEDS = tuple(range(602, 622))


def lattice_edges(side):
    """All undirected nearest-neighbor bonds with open boundaries."""
    sites = np.arange(side * side, dtype=np.int32).reshape(side, side)
    first = np.concatenate((sites[:, :-1].ravel(), sites[:-1, :].ravel()))
    second = np.concatenate((sites[:, 1:].ravel(), sites[1:, :].ravel()))
    return np.column_stack((first, second))


@njit
def anneal(n_sites, edges, tau, seed):
    np.random.seed(seed)
    # partner[s] = -1 for an empty site, otherwise the site at the other end.
    partner = np.full(n_sites, -1, dtype=np.int32)
    steps = int(np.ceil(tau * np.log(T_START / T_STOP)))
    early = partner.copy()
    for step in range(1, steps + 1):
        a, b = edges[np.random.randint(len(edges))]
        if partner[a] == -1 and partner[b] == -1:
            partner[a], partner[b] = b, a
        elif partner[a] == b:
            temperature = T_START * np.exp(-step / tau)
            if np.random.random() < np.exp(-1.0 / temperature):
                partner[a], partner[b] = -1, -1
        if step == EARLY_STEP:
            early = partner.copy()
    return early, partner, steps


def count_dimers(partner, side):
    sites = np.flatnonzero(partner >= 0)
    mates = partner[sites]
    assert np.array_equal(partner[mates], sites)
    distance = np.abs(sites // side - mates // side) + np.abs(sites % side - mates % side)
    assert np.all(distance == 1)
    assert len(sites) % 2 == 0
    return len(sites) // 2


def draw_lattice(ax, partner, title):
    horizontal, vertical, empty = [], [], []
    for site, mate in enumerate(partner):
        row, col = divmod(site, SIDE)
        if mate < 0:
            empty.append(Rectangle((col, row), 1, 1))
        elif mate == site + 1:
            horizontal.append(Rectangle((col + 0.04, row + 0.04), 1.92, 0.92))
        elif mate == site + SIDE:
            vertical.append(Rectangle((col + 0.04, row + 0.04), 0.92, 1.92))
    ax.add_collection(PatchCollection(empty, facecolor="#f2eadb", edgecolor="none"))
    ax.add_collection(PatchCollection(horizontal, facecolor="#20627b", edgecolor="none"))
    ax.add_collection(PatchCollection(vertical, facecolor="#7a709d", edgecolor="none"))
    ax.set(xlim=(0, SIDE), ylim=(0, SIDE), aspect="equal", title=title,
           xticks=[], yticks=[])
    ax.grid(False)


def main():
    use_science()
    edges = lattice_edges(SIDE)
    maximum = SIDE * SIDE // 2
    print(f"{SIDE} x {SIDE}, {len(edges)} bonds, {len(SEEDS)} seeds per schedule")
    print(f"T0 = {T_START:g}, Tf = {T_STOP:g}, maximum possible = {maximum} dimers")
    print("tau       proposals   mean N_D    SD      min    max    mean coverage")
    for tau in TAUS:
        counts = []
        for seed in SEEDS:
            early, final, steps = anneal(SIDE * SIDE, edges, tau, seed)
            counts.append(count_dimers(final, SIDE))
            if tau == TAUS[-1] and seed == SEEDS[0]:
                snapshots = (early, final)
        counts = np.asarray(counts)
        print(f"{tau:7d} {steps:11d} {counts.mean():10.2f} {counts.std(ddof=1):6.2f} "
              f"{counts.min():7d} {counts.max():6d} {counts.mean() / maximum:13.2%}")

    early, final = snapshots
    early_count = count_dimers(early, SIDE)
    final_count = count_dimers(final, SIDE)
    print(f"Snapshot run (seed {SEEDS[0]}, tau = {TAUS[-1]}): "
          f"{early_count} dimers at {EARLY_STEP:,}, {final_count} at {steps:,}")
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.75), layout="constrained")
    draw_lattice(left, early, f"Step {EARLY_STEP:,} ({early_count:,} dimers)")
    draw_lattice(right, final, f"Step {steps:,} ({final_count:,} dimers)")
    fig.savefig(ROOT / "figs/problem2_dimers.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
