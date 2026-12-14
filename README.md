# Computational Physics — Homework 6

A Metropolis fit of the COSMOS stellar mass function, simulated annealing
for dimer covering (Newman 10.11), and the power spectra of Gaussian
noise and a random walk.

## Running

The project uses [uv](https://docs.astral.sh/uv/). Figures use
[SciencePlots](https://github.com/garrettj403/SciencePlots) with LaTeX text.
`plotstyle.py` falls back to Matplotlib mathtext when LaTeX is unavailable.

```bash
uv sync --locked
uv run python problem1.py | tee results/problem1_output.txt
uv run python problem2.py | tee results/problem2_output.txt
uv run python problem3.py | tee results/problem3_output.txt
(cd writeup && latexmk -pdf hw6_writeup.tex)
```

Figures go to `figs/` and printed output to `results/`. The writeup
(Summary / Methods / Results / Code) is
[`writeup/hw6_writeup.pdf`](writeup/hw6_writeup.pdf), built from
[`writeup/hw6_writeup.tex`](writeup/hw6_writeup.tex).

| File | Contents |
| --- | --- |
| `problem1.py` | Four Metropolis chains, a corner plot, and convergence checks |
| `hw2_fit.py` | Schechter function and gradient-descent routines from HW2 |
| `problem2.py` | Dimer annealing on a 50 × 50 lattice |
| `problem3.py` | Linear congruential generator, Box–Muller transform, and the HW3 DFT calculation |
| `smf_cosmos.dat` | The 12 COSMOS stellar mass-function bins from Homework 2 |
| `comp_phys_hw6.pdf` | The assignment |

---

## Problem 1 — Schechter fit by MCMC

The likelihood uses the same 12 measurements and error bars as Homework 2.
I ran four Metropolis chains with 3,000 warm-up steps and 20,000 retained
draws each. Their proposal follows the curvature of the χ² surface near
the old fit, where χ² = 2.9081 for 9 degrees of freedom.

The corner plot shows the trade-off between the characteristic mass and
the overall density. Raising the mass moves the exponential cutoff to
the right, and lowering the normalisation compensates for part of that
increase. The fitted curves from gradient descent and MCMC nearly
overlap. The largest rank-normalised split R̂ is **1.00086** across the three parameters
and the log posterior. Bulk ESS is at least 5,907 and tail ESS at least
7,752 for these four variables. The rank histograms check that all four
chains explore the same parts of the posterior. The nine marginal
percentiles agree with direct grid integration to within 0.0015.

![Problem 1 posterior](figs/problem1_corner.png)
![Problem 1 stellar mass function](figs/problem1_fit.png)
![Problem 1 chain traces and rank histograms](figs/problem1_traces.png)

---

## Problem 2 — dimer covering (Newman 10.11)

On the open 50 × 50 lattice, a new dimer lowers the energy by one and
a removal is accepted with probability exp(−1/T). I cooled from T = 2
to 0.04 with T(t) = 2 exp(−t/τ), using 20 seeds for each τ.

Mean coverage rises from **91.82% at τ = 10,000** to **96.30% at
τ = 1,000,000**. Cooling slowly lets dimers come off and rearrange
around vacancies for longer. The best run places 1,210 of the 1,250
dimers in a full tiling. The snapshots show seed 602 at 10,000 proposals and after cooling.

![Problem 2 early and final states for seed 602](figs/problem2_dimers.png)

---

## Problem 3 — Gaussian numbers and a random walk

**(a, b)** The LCG uses a = 1,664,525, c = 1,013,904,223, m = 2³²,
and seed 603. Box–Muller yields 10,000 Gaussian values with mean
−0.00517 and sample standard deviation 0.99681. The logarithmic
histogram shows 28 draws beyond |z| = 3, against 27 expected.

**(c–e)** I used the HW3 real DFT on the Gaussian values and on their
cumulative sum. Independent increments have flat mean power. Taking
a first difference in Fourier space multiplies the walk spectrum
by a factor proportional to k² at low k, so the walk itself has
power proportional to k⁻². Fits over 8 ≤ k < 500 give slopes of
**−0.087** for the increments and **−2.093** for the walk.

![Problem 3 histogram](figs/problem3_gaussian.png)
![Problem 3 random walk](figs/problem3_walk.png)
![Problem 3 power spectra](figs/problem3_spectra.png)
