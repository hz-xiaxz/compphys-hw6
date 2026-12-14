"""Fit the HW2 stellar mass function with four independent Metropolis chains."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from scipy.special import ndtri
from scipy.stats import rankdata

from hw2_fit import gradient_descent, num_hessian, schechter
from plotstyle import use_science

ROOT = Path(__file__).resolve().parent
LABELS = (r"$\log_{10}\phi^*$", r"$\log_{10}M^*$", r"$\alpha$")
LOWER = np.array([-8.0, 9.0, -3.0])
UPPER = np.array([0.0, 13.0, 1.0])
WARMUP = 3_000
DRAWS = 20_000


def sample_chain(log_posterior, start, proposal, rng):
    """Random-walk Metropolis with a fixed Gaussian proposal."""
    state = start.copy()
    current = log_posterior(state)
    displacements = rng.standard_normal((WARMUP + DRAWS, start.size)) @ proposal.T
    thresholds = np.log(rng.random(WARMUP + DRAWS))
    draws = np.empty_like(displacements)
    accepted = np.zeros(len(draws), dtype=bool)
    for i, (displacement, threshold) in enumerate(zip(displacements, thresholds)):
        candidate = state + displacement
        proposed = log_posterior(candidate)
        if threshold < proposed - current:
            state, current = candidate, proposed
            accepted[i] = True
        draws[i] = state
    return draws, accepted[WARMUP:].mean()


def rank_normalize(values):
    ranks = rankdata(values, axis=None).reshape(values.shape)
    return ndtri((ranks - 3 / 8) / (values.size + 1 / 4))


def chain_variances(chains):
    draws = chains.shape[1]
    within = chains.var(axis=1, ddof=1).mean()
    between = draws * chains.mean(axis=1).var(ddof=1)
    pooled = (draws - 1) / draws * within + between / draws
    return within, pooled


def effective_sample_size(chains):
    """Multichain ESS using Geyer's initial monotone sequence of lag pairs."""
    draws = chains.shape[1]
    within, pooled = chain_variances(chains)
    centered = chains - chains.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(centered, n=2 * draws, axis=1)
    autocovariance = np.fft.irfft(np.abs(spectrum) ** 2, axis=1)[:, :draws] / draws
    rho = 1.0 - (within - autocovariance.mean(axis=0)) / pooled
    rho[0] = 1.0
    pairs = rho[:2 * (draws // 2)].reshape(-1, 2).sum(axis=1)
    nonpositive = np.flatnonzero(pairs <= 0)
    end = nonpositive[0] if nonpositive.size else len(pairs)
    integrated_time = 2 * np.minimum.accumulate(pairs[:end]).sum() - 1
    return chains.size / max(integrated_time, 1 / np.log10(chains.size))


def chain_diagnostics(chains):
    """Rank-based split R-hat and bulk and tail ESS (Vehtari et al.)."""
    half = chains.shape[1] // 2
    split = np.concatenate((chains[:, :half], chains[:, -half:]))
    ranks = rank_normalize(split)
    folded_ranks = rank_normalize(np.abs(split - np.median(split)))
    rank_within, rank_pooled = chain_variances(ranks)
    folded_within, folded_pooled = chain_variances(folded_ranks)
    rank_rhat = np.sqrt(rank_pooled / rank_within)
    folded_rhat = np.sqrt(folded_pooled / folded_within)
    low, high = np.quantile(split, [0.05, 0.95])
    bulk = effective_sample_size(ranks)
    tail = min(effective_sample_size(split <= low), effective_sample_size(split <= high))
    return rank_rhat, folded_rhat, max(rank_rhat, folded_rhat), bulk, tail


def corner_plot(samples, best, quantiles):
    fig, axes = plt.subplots(3, 3, figsize=(7, 6.3), layout="constrained")
    bounds = np.quantile(samples, [0.001, 0.999], axis=0).T
    for row, grid_row in enumerate(axes):
        for col, ax in enumerate(grid_row):
            if col > row:
                ax.set_visible(False)
                continue
            ax.set_xlim(bounds[col])
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.tick_params(labelbottom=row == 2)
            ax.grid(False)
            if row == 2:
                ax.set_xlabel(LABELS[col])
            if row == col:
                low, median, high = quantiles[:, row]
                ax.hist(samples[:, row], bins=45, density=True, color="C0",
                        alpha=0.7, range=tuple(bounds[row]))
                for q in (low, median, high):
                    ax.axvline(q, color="C0", linestyle=":", lw=1)
                ax.axvline(best[row], color="C3", lw=1.4)
                ax.set_title(rf"${median:.3f}^{{+{high - median:.3f}}}_{{-{median - low:.3f}}}$")
                ax.set_yticks([])
                continue
            ax.set_ylim(bounds[row])
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.tick_params(labelleft=col == 0)
            if col == 0:
                ax.set_ylabel(LABELS[row])
            ax.hist2d(samples[:, col], samples[:, row], bins=50, cmap="Blues",
                      range=[bounds[col], bounds[row]])
            ax.plot(best[col], best[row], marker="x", color="C3", ms=6, mew=1.4)
    fig.savefig(ROOT / "figs/problem1_corner.png")
    plt.close(fig)


def main():
    use_science()
    logm, observed, error = np.loadtxt(ROOT / "smf_cosmos.dat", unpack=True)

    def chi2(p):
        return np.sum(((schechter(logm, p) - observed) / error) ** 2)

    def log_posterior(p):
        if np.any(p < LOWER) or np.any(p > UPPER):
            return -np.inf
        return -0.5 * chi2(p)

    path, _ = gradient_descent(chi2, (-2.0, 10.5, -0.5), gamma=1e-6, max_step=0.2)
    best = path[-1]
    covariance = 2 * np.linalg.inv(num_hessian(chi2, best))
    scale = np.linalg.cholesky(covariance)
    proposal = 2.38 / np.sqrt(best.size) * scale
    offsets = np.array([[-4, -4, 4], [-4, 4, -4], [4, -4, -4], [4, 4, 4]])
    starts = best + offsets @ scale.T
    runs = [sample_chain(log_posterior, start, proposal, np.random.default_rng(seed))
            for start, seed in zip(starts, np.random.SeedSequence(601).spawn(len(starts)))]
    chains = np.array([draws for draws, _ in runs])
    post = chains[:, WARMUP:]
    samples = post.reshape(-1, best.size)
    quantiles = np.quantile(samples, [0.16, 0.50, 0.84], axis=0)
    names = ("log10 phi*", "log10 M*", "alpha")
    log_prob = np.array([log_posterior(p) for p in samples]).reshape(post.shape[:2])
    diagnostics = np.array([chain_diagnostics(series) for series in (*post.transpose(2, 0, 1), log_prob)])

    print(f"Gradient descent: {len(path) - 1} steps; chi^2 = {chi2(best):.6f} "
          f"for {len(logm) - best.size} dof")
    print(f"Four chains; {WARMUP:,} warmup and {DRAWS:,} retained draws per chain")
    print("Acceptance:", ", ".join(f"{acceptance:.3f}" for _, acceptance in runs))
    print("parameter       HW2 fit        p16     median        p84")
    for name, fit, (low, mid, high) in zip(names, best, quantiles.T):
        print(f"{name:12s} {fit:10.5f} {low:10.5f} {mid:10.5f} {high:10.5f}")
    print("\nparameter       rank R-hat    fold R-hat    max R-hat    bulk ESS    tail ESS")
    for name, (rank, folded, maximum, bulk, tail) in zip((*names, "log posterior"), diagnostics):
        print(f"{name:14s} {rank:11.6f} {folded:13.6f} {maximum:12.6f} {bulk:11.0f} {tail:11.0f}")
    if np.any(diagnostics[:, 2] >= 1.01) or np.any(diagnostics[:, 3:] < 400):
        raise RuntimeError("At least one variable failed the R-hat or ESS threshold.")

    corner_plot(samples, best, quantiles)
    grid = np.linspace(logm.min() - 0.1, logm.max() + 0.1, 180)
    models = np.array([schechter(grid, p) for p in samples[::8]])
    low, mid, high = np.quantile(models, [0.16, 0.5, 0.84], axis=0)
    fig, ax = plt.subplots(figsize=(5.7, 3.4), layout="constrained")
    ax.fill_between(grid, low, high, color="C0", alpha=0.26, label="Central model interval")
    ax.plot(grid, mid, color="C0", lw=1.3, label="Posterior median model")
    ax.plot(grid, schechter(grid, best), "--", color="C3", lw=1.1, label="HW2 gradient descent")
    ax.errorbar(logm, observed, yerr=error, fmt="k.", capsize=2, label="COSMOS data")
    ax.set(yscale="log", xlabel=r"$\log_{10}(M_{\rm gal})$",
           ylabel=r"$n(M_{\rm gal})$ [dex$^{-1}$ (Mpc/$h$)$^{-3}$]")
    ax.legend()
    fig.savefig(ROOT / "figs/problem1_fit.png")
    plt.close(fig)

    fig, axes = plt.subplots(3, 2, figsize=(7.2, 4.6), sharex="col", layout="constrained",
                             gridspec_kw={"width_ratios": [1.65, 1]})
    steps = np.arange(chains.shape[1])
    shown = np.r_[steps[:150], steps[150::8]]
    rank_edges = np.linspace(0, 1, 13)
    for i, (ax, ranks_ax) in enumerate(axes):
        ax.axvspan(0, WARMUP - 0.5, color="0.88", zorder=0)
        ranks = (rankdata(post[:, :, i], axis=None).reshape(post.shape[:2]) - 0.5) / len(samples)
        ranks_ax.axhline(1, color="0.4", lw=0.8, linestyle="--")
        for j, chain in enumerate(chains):
            ax.plot(shown, chain[shown, i], color=f"C{j}", lw=0.55, alpha=0.72,
                    label=f"Chain {j + 1}")
            counts, _ = np.histogram(ranks[j], bins=rank_edges)
            ranks_ax.stairs(counts / (DRAWS / (len(rank_edges) - 1)), rank_edges,
                            color=f"C{j}", lw=0.9, baseline=None)
        ax.set_ylabel(LABELS[i])
        ranks_ax.set(xlim=(0, 1), ylim=(0.75, 1.25), yticks=[0.8, 1.0, 1.2])
    axes[0, 0].legend(loc="upper right", ncols=4, fontsize=7)
    axes[0, 1].set_title("Relative rank count by chain")
    axes[-1, 0].set(xlim=(0, steps[-1]), xlabel="Metropolis step")
    axes[-1, 1].set_xlabel("Pooled post-warm-up rank fraction")
    fig.savefig(ROOT / "figs/problem1_traces.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
