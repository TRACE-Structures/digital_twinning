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
    """Compute mean absolute error over predictive targets.

    Parameters
    ----------
    samples : numpy.ndarray, shape (n_samples, n_targets)
        Predictive samples for each target.
    y : array-like, shape (n_targets,)
        Reference target values.

    Returns
    -------
    float
        Mean absolute error across targets.
    """
    return np.mean(np.abs(samples.mean(axis=0) - y))


def rmse(samples, y):
    """Compute root mean squared error over predictive targets.

    Parameters
    ----------
    samples : numpy.ndarray, shape (n_samples, n_targets)
        Predictive samples for each target.
    y : array-like, shape (n_targets,)
        Reference target values.

    Returns
    -------
    float
        Root mean squared error across targets.
    """
    return np.sqrt(np.mean((samples.mean(axis=0) - y) ** 2))


def crps(samples, y):
    """Compute an unbiased CRPS estimate from predictive draws.

    Parameters
    ----------
    samples : numpy.ndarray, shape (n_samples, n_targets)
        Predictive samples for each target.
    y : array-like, shape (n_targets,)
        Reference target values.

    Returns
    -------
    float
        Mean continuous-ranked probability score across targets.
    """
    m = samples.shape[0]
    rank = np.argsort(np.argsort(samples, axis=0), axis=0)      # rank of each draw, 0 ... m-1
    per_target = (2 / (m * (m - 1))) * np.sum((samples - y) * ((m - 1) * (y < samples) - rank), axis=0)
    return np.mean(per_target)                                  # mean over the N targets


def nll(samples, y):
    """Compute negative log-density from Gaussian-kernel predictive draws.

    Parameters
    ----------
    samples : numpy.ndarray, shape (n_samples, n_targets)
        Predictive samples for each target.
    y : array-like, shape (n_targets,)
        Reference target values.

    Returns
    -------
    float
        Mean negative log-density across targets.
    """
    S = samples.shape[0]
    h = 1.06 * samples.std(axis=0, ddof=1) * S ** (-0.2)
    z = (y - samples) / h
    return -np.mean(logsumexp(-0.5 * z ** 2, axis=0) - np.log(S * h * np.sqrt(2 * np.pi)))


def interval(samples, level=0.95):
    """Compute equal-tailed predictive intervals.

    Parameters
    ----------
    samples : numpy.ndarray, shape (n_samples, n_targets)
        Predictive samples for each target.
    level : float, optional
        Central probability interval level between zero and one.

    Returns
    -------
    lower : numpy.ndarray, shape (n_targets,)
        Lower interval bounds.
    upper : numpy.ndarray, shape (n_targets,)
        Upper interval bounds.
    """
    a = 100 * (1 - level) / 2
    return np.percentile(samples, [a, 100 - a], axis=0)         # lower, upper


def coverage(samples, y, level=0.95):
    """Compute empirical coverage of predictive intervals.

    Parameters
    ----------
    samples : numpy.ndarray, shape (n_samples, n_targets)
        Predictive samples for each target.
    y : array-like, shape (n_targets,)
        Reference target values.
    level : float, optional
        Central probability interval level between zero and one.

    Returns
    -------
    float
        Fraction of observations contained in the intervals.
    """
    lo, hi = interval(samples, level)
    return np.mean((y >= lo) & (y <= hi))


def mpiw(samples, level=0.95):
    """Compute mean predictive interval width.

    Parameters
    ----------
    samples : numpy.ndarray, shape (n_samples, n_targets)
        Predictive samples for each target.
    level : float, optional
        Central probability interval level between zero and one.

    Returns
    -------
    float
        Mean interval width across targets.
    """
    lo, hi = interval(samples, level)
    return np.mean(hi - lo)
