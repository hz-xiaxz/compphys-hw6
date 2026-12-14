"""Numerical gradient descent and Schechter model reused from HW2 Problem 3."""

import numpy as np

LN10 = np.log(10.0)


def num_grad(f, x, h=1e-6):
    """Central-difference gradient, O(h^2) truncation error."""
    x = np.asarray(x, dtype=float)
    g = np.empty_like(x)
    for k in range(x.size):
        e = np.zeros_like(x)
        e[k] = h
        g[k] = (f(x + e) - f(x - e)) / (2.0 * h)
    return g


def gradient_descent(f, x0, gamma=0.1, adaptive=True, tol=1e-12, gtol=1e-8,
                     maxiter=100_000, h=1e-6, max_step=None):
    """Minimise f from x0.  Returns the path (n_iter+1, dim) and f along it.

    Stops when the gradient norm falls below gtol or a step lowers f by less
    than tol (relative).  With adaptive=False gamma is held fixed.  max_step
    caps the length of a single step, so that a huge gradient far from the
    minimum cannot throw the walker onto a distant plateau.
    """
    x = np.asarray(x0, dtype=float)
    fx = f(x)
    path, fvals = [x.copy()], [fx]
    for _ in range(maxiter):
        g = num_grad(f, x, h)
        if np.linalg.norm(g) < gtol:
            break
        while True:
            step = gamma * g
            if max_step is not None and np.linalg.norm(step) > max_step:
                step *= max_step / np.linalg.norm(step)
            x_new = x - step
            f_new = f(x_new)
            if not adaptive or f_new < fx:
                break
            gamma *= 0.5                         # overshoot: shorten and retry
            if gamma < 1e-20:
                return np.array(path), np.array(fvals)
        done = abs(fx - f_new) <= tol * max(abs(fx), 1e-300)
        x, fx = x_new, f_new
        path.append(x.copy())
        fvals.append(fx)
        if adaptive:
            gamma *= 1.2
        if done:
            break
    return np.array(path), np.array(fvals)


def num_hessian(f, x, h=1e-4):
    x = np.asarray(x, dtype=float)
    n = x.size
    H = np.empty((n, n))
    E = np.eye(n) * h
    for i in range(n):
        for j in range(n):
            H[i, j] = (f(x + E[i] + E[j]) - f(x + E[i] - E[j])
                       - f(x - E[i] + E[j]) + f(x - E[i] - E[j])) / (4 * h * h)
    return H


def schechter(logm, p):
    """n(M) = phi* (M/M*)^(alpha+1) exp(-M/M*) ln 10, per dex per (Mpc/h)^3."""
    log_phi, log_ms, alpha = p
    x = 10.0 ** (logm - log_ms)            # M / M*
    return 10.0 ** log_phi * x ** (alpha + 1.0) * np.exp(-x) * LN10
