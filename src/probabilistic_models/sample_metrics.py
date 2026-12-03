""" Sample-based metrics of a predictive distribution (from Emese, unchanged).

    samples : (S, N) array, S draws from the predictive distribution of each of the N targets
    y       : (N,)   array, reference values

    Every function returns the mean over the N targets (RMSE: root of the mean
    squared error), so results of row chunks can be combined by weighted averages
    (see ProbabilisticModel.evaluate_samples).
"""
import numpy as np
from scipy.special import logsumexp


def mae(samples, y):
    return np.mean(np.abs(samples.mean(axis=0) - y))


def rmse(samples, y):
    return np.sqrt(np.mean((samples.mean(axis=0) - y) ** 2))


def crps(samples, y):
    """(unbiased) CRPS from draws: mean|x_i - y| - 1/(2m(m-1)) sum_ij |x_i - x_j|, via ranks (O(m log m))."""
    m = samples.shape[0]
    rank = np.argsort(np.argsort(samples, axis=0), axis=0)      # rank of each draw, 0 ... m-1
    per_target = (2 / (m * (m - 1))) * np.sum((samples - y) * ((m - 1) * (y < samples) - rank), axis=0)
    return np.mean(per_target)                                  # mean over the N targets


def nll(samples, y):
    """Negative log of a Gaussian kernel density estimate of the draws (Silverman bandwidth), evaluated at y."""
    S = samples.shape[0]
    h = 1.06 * samples.std(axis=0, ddof=1) * S ** (-0.2)
    z = (y - samples) / h
    return -np.mean(logsumexp(-0.5 * z ** 2, axis=0) - np.log(S * h * np.sqrt(2 * np.pi)))


def interval(samples, level=0.95):
    a = 100 * (1 - level) / 2
    return np.percentile(samples, [a, 100 - a], axis=0)         # lower, upper


def coverage(samples, y, level=0.95):
    lo, hi = interval(samples, level)
    return np.mean((y >= lo) & (y <= hi))


def mpiw(samples, level=0.95):
    lo, hi = interval(samples, level)
    return np.mean(hi - lo)
