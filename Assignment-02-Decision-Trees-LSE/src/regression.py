"""Least squares three ways (normal equation, batch GD, incremental GD).

Everything is written with NumPy only. np.linalg.solve is used for the normal
equation; lstsq / polyfit / sklearn are NOT used for the reported results.

Cost (as in the lecture):  J(theta) = 1/2 * sum_i (h_theta(x_i) - y_i)^2
"""
from collections import namedtuple

import numpy as np

# Stopping reasons (assignment, General Rules)
STOP_EPS = "(i) J - J* < eps"
STOP_NMAX = "(ii) Nmax reached"
STOP_DIVERGED = "(iii) diverged"

GDResult = namedtuple("GDResult", "theta n_steps reason history")


# ------------------------------------------------------------------ data helpers
def design_matrix(features):
    """Add the column x0 = 1 in front of the (m, n) feature matrix -> (m, n+1)."""
    features = np.asarray(features, dtype=float)
    return np.hstack([np.ones((features.shape[0], 1)), features])


def cost(X, y, theta):
    """J(theta) = 1/2 (X theta - y)^T (X theta - y)."""
    r = X @ theta - y
    return 0.5 * float(r @ r)


def normal_equation(X, y):
    """Solve X^T X theta = X^T y with np.linalg.solve (no explicit inverse)."""
    return np.linalg.solve(X.T @ X, X.T @ y)


# ------------------------------------------------------------------ feature scaling
def standardize(features, ddof=1):
    """Standardize each feature column: (x - mean) / std. The column of ones is
    NOT part of `features`, so it is never scaled. Returns (scaled, mean, std)."""
    features = np.asarray(features, dtype=float)
    mu = features.mean(axis=0)
    sigma = features.std(axis=0, ddof=ddof)
    return (features - mu) / sigma, mu, sigma


def unscale_theta(theta_s, mu, sigma):
    """Convert theta learned on standardized features back to original units.

    With z_j = (x_j - mu_j) / sigma_j:
        theta_j(orig) = theta_j(scaled) / sigma_j            (j >= 1)
        theta_0(orig) = theta_0(scaled) - sum_j theta_j(scaled) * mu_j / sigma_j
    """
    theta_s = np.asarray(theta_s, dtype=float)
    slopes = theta_s[1:] / sigma
    intercept = theta_s[0] - float(np.sum(slopes * mu))
    return np.concatenate([[intercept], slopes])


# ------------------------------------------------------------------ gradient descent
def _check_stop(theta, X, y, j_star, eps, step, n_max):
    """Return (stop_reason or None, J). Divergence is checked first, then eps, then Nmax."""
    j = cost(X, y, theta)
    if not np.isfinite(j) or j > 1e12:
        return STOP_DIVERGED, j
    if j - j_star < eps:
        return STOP_EPS, j
    if step >= n_max:
        return STOP_NMAX, j
    return None, j


def batch_gd(X, y, alpha, j_star, eps=0.01, n_max=10_000):
    """Batch gradient descent: theta <- theta - alpha * X^T (X theta - y).
    One iteration = one update using ALL examples. Starts from theta = 0."""
    theta = np.zeros(X.shape[1])
    history = [cost(X, y, theta)]
    reason, _ = _check_stop(theta, X, y, j_star, eps, 0, n_max)
    step = 0
    while reason is None:
        theta = theta - alpha * (X.T @ (X @ theta - y))
        step += 1
        reason, j = _check_stop(theta, X, y, j_star, eps, step, n_max)
        history.append(j)
    return GDResult(theta, step, reason, np.array(history))


def incremental_gd(X, y, alpha, j_star, seed, eps=0.01, n_max=10_000):
    """Incremental (stochastic) gradient descent. In every epoch the examples are
    visited in a NEW random order; each example updates theta immediately:
        theta <- theta - alpha * (theta^T x_i - y_i) * x_i
    The stopping criterion is checked after every epoch. Starts from theta = 0."""
    rng = np.random.default_rng(seed)
    m = X.shape[0]
    theta = np.zeros(X.shape[1])
    history = [cost(X, y, theta)]
    reason, _ = _check_stop(theta, X, y, j_star, eps, 0, n_max)
    epoch = 0
    while reason is None:
        for i in rng.permutation(m):
            theta = theta - alpha * (X[i] @ theta - y[i]) * X[i]
        epoch += 1
        reason, j = _check_stop(theta, X, y, j_star, eps, epoch, n_max)
        history.append(j)
    return GDResult(theta, epoch, reason, np.array(history))
