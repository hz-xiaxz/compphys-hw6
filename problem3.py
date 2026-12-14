"""Generate Gaussian noise with an LCG and measure its spectrum and walk."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.fft import rfft

from plotstyle import use_science

ROOT = Path(__file__).resolve().parent
SAMPLES = 10_000
SEED = 603
MULTIPLIER, INCREMENT, MODULUS = 1_664_525, 1_013_904_223, 2**32


def lcg(size, seed):
    state = seed % MODULUS
    uniform = np.empty(size)
    for i in range(size):
        state = (MULTIPLIER * state + INCREMENT) % MODULUS
        uniform[i] = state / MODULUS
    return uniform


def gaussian(size, seed):
    radial, angular = lcg(2 * ((size + 1) // 2), seed).reshape(-1, 2).T
    radius = np.sqrt(-2 * np.log1p(-radial))
    angle = 2 * np.pi * angular
    pairs = np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))
    return pairs.ravel()[:size]


def power_spectrum(values):
    """HW3 Problem 1 real DFT and squared modulus, with the same normalization."""
    coefficients = rfft(values)
    power = np.abs(coefficients) ** 2
    k = np.arange(len(coefficients))
    return k, power


def log_bin(k, power, edges):
    """Average power arithmetically and place each bin at its geometric mean k."""
    centers, means = [], []
    for left, right in zip(edges[:-1], edges[1:]):
        mask = (k >= left) & (k < right)
        if np.any(mask):
            centers.append(np.exp(np.log(k[mask]).mean()))
            means.append(power[mask].mean())
    return np.array(centers), np.array(means)


def main():
    use_science()
    normal = gaussian(SAMPLES, SEED)
    walk = np.cumsum(normal)
    print(f"LCG: a = {MULTIPLIER}, c = {INCREMENT}, m = {MODULUS}, seed = {SEED}")
    print(f"{SAMPLES:,} draws: mean = {normal.mean():.6f}, sample SD = {normal.std(ddof=1):.6f}")
    beyond_three = np.count_nonzero(np.abs(normal) > 3)
    print(f"|z| > 3: {beyond_three} draws (standard normal expectation: 27.0)")
    print(f"Random walk endpoint: {walk[-1]:.6f}")

    fig, ax = plt.subplots(figsize=(5.4, 3.25), layout="constrained")
    ax.hist(normal, bins=np.arange(-4.5, 4.51, 0.25), density=True,
            histtype="step", lw=1.4, label="Box--Muller samples")
    x = np.linspace(-4.5, 4.5, 400)
    ax.plot(x, np.exp(-x**2 / 2) / np.sqrt(2 * np.pi), "--", color="C3", label="Standard normal")
    ax.set(yscale="log", ylim=(1e-5, 0.7), xlabel="Gaussian value", ylabel="Probability density")
    ax.legend()
    fig.savefig(ROOT / "figs/problem3_gaussian.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 2.9), layout="constrained")
    ax.plot(np.arange(SAMPLES + 1), np.r_[0.0, walk], lw=0.85)
    ax.set(xlabel=r"Iteration $i$", ylabel=r"Position $x_i$")
    fig.savefig(ROOT / "figs/problem3_walk.png")
    plt.close(fig)

    k, white_power = power_spectrum(normal)
    _, walk_power = power_spectrum(walk)
    # Omit DC and Nyquist. Include separate edges for the fitted low-k band.
    edges = np.unique(np.r_[np.geomspace(1, 8, 5), np.geomspace(8, 500, 15),
                            np.geomspace(500, len(k) - 1, 9)])
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), sharex=True, layout="constrained")
    for ax, power, exponent, title in zip(
        axes, (white_power, walk_power), (0, -2), ("Gaussian samples", "Random walk")
    ):
        centers, means = log_bin(k[1:-1], power[1:-1], edges)
        fit = (centers >= 8) & (centers < 500)
        slope, intercept = np.polyfit(np.log(centers[fit]), np.log(means[fit]), 1)
        print(f"{title}: slope {slope:+.4f} over 8 <= k < 500 ({fit.sum()} log bins)")
        fit_k = np.geomspace(8, 500, 180)
        # Ensemble expectation for the unnormalized DFT, at low k.
        amplitude = SAMPLES if exponent == 0 else SAMPLES**3 / (2 * np.pi**2)
        ax.loglog(k[1:-1], power[1:-1], ".", color="0.72", ms=1.6, alpha=0.55,
                  rasterized=True, label="Individual modes")
        ax.loglog(centers, means, "o", color="C0", ms=3.2, label="Log-bin averages")
        ax.loglog(k[1:-1], amplitude * k[1:-1].astype(float)**exponent, "--",
                  color="C3", lw=1.2, label=rf"Expected $k^{{{exponent}}}$")
        ax.loglog(fit_k, np.exp(intercept) * fit_k**slope, color="0.2", lw=1.1,
                  label=rf"Fitted slope ${slope:+.2f}$")
        ax.set(xlabel=r"Mode $k$", title=title)
        ax.legend(loc="lower left" if exponent == 0 else "upper right", fontsize=6.5)
    axes[0].set_ylabel(r"Power $|c_k|^2$")
    fig.savefig(ROOT / "figs/problem3_spectra.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
