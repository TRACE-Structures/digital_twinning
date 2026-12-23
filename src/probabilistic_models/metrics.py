""" Model-independent scores for probabilistic predictions.

    Pure numpy / scipy functions, no model inside, so they can be tested on
    known distributions. Conventions:
        n : number of test rows,  D : number of outputs,
        M : samples per row,      K : mixture components,  T : quantile levels.
    All functions work in whatever units they are given; ProbabilisticModel.
    evaluate_probabilistic passes outputs normalized by the training std, so the
    scores of different outputs (and of different models) are comparable.

    Scores (lower is better, all strictly proper):
        crps_gaussian_mixture   exact CRPS of a 1-D Gaussian mixture (MDN)
        crps_samples            fair (unbiased) CRPS from samples (CRPS model)
        crps_quantiles          CRPS from a quantile grid (TabPFN bar distribution)
        crps_climatology        CRPS of the training distribution (reference for skill)
        energy_score            multivariate CRPS from samples
        variogram_score         multivariate, sensitive to the dependence structure
    Calibration / sharpness:
        pit_from_samples, coverage_from_pit, clopper_pearson
    Comparison:
        gaussian_copula_logpdf, paired_comparison
"""
import numpy as np
from scipy import stats
from scipy.special import ndtr

SQRT_2PI = np.sqrt(2.0 * np.pi)


# ---------------------------------------------------------------------- #
#  Univariate CRPS                                                         #
# ---------------------------------------------------------------------- #
def _A(mu, var):
    """ E|X| for X ~ N(mu, var): 2 sigma phi(mu/sigma) + mu (2 Phi(mu/sigma) - 1). """
    sigma = np.sqrt(var)
    t = mu / sigma
    return 2.0 * sigma * np.exp(-0.5 * t ** 2) / SQRT_2PI + mu * (2.0 * ndtr(t) - 1.0)


def crps_gaussian_mixture(w, mu, sigma, y):
    """ Exact CRPS of 1-D Gaussian mixtures (Grimit et al., 2006).

        CRPS = sum_k w_k A(y - mu_k, s_k^2) - 1/2 sum_kl w_k w_l A(mu_k - mu_l, s_k^2 + s_l^2)

        Parameters
        ----------
        w, mu, sigma : array, shape (..., K)
            Weights (summing to 1), means and standard deviations.
        y : array, shape (...)

        Returns
        -------
        array, shape (...)
    """
    w, mu, sigma, y = (np.asarray(a, dtype=float) for a in (w, mu, sigma, y))
    var = sigma ** 2
    first = (w * _A(y[..., None] - mu, var)).sum(-1)
    dmu = mu[..., :, None] - mu[..., None, :]
    dvar = var[..., :, None] + var[..., None, :]
    second = (w[..., :, None] * w[..., None, :] * _A(dmu, dvar)).sum((-1, -2))
    return first - 0.5 * second


def crps_samples(samples, y, axis=-1):
    """ Fair (unbiased) CRPS estimate from samples, O(M log M) per row.

        CRPS = E|X - y| - 1/2 E|X - X'|, with the pair term averaged over the
        M (M - 1) distinct pairs, so the estimate is unbiased for the CRPS of
        the distribution the samples come from (not of the empirical one).

        Parameters
        ----------
        samples : array, shape (..., M) (sample axis given by `axis`)
        y : array, shape (...)
    """
    x = np.sort(np.moveaxis(np.asarray(samples, dtype=float), axis, -1), axis=-1)
    y = np.asarray(y, dtype=float)
    M = x.shape[-1]
    if M < 2:
        raise ValueError("need at least two samples")
    abs_err = np.abs(x - y[..., None]).mean(-1)
    # sum_{i,j} |x_i - x_j| = 2 sum_i (2i - M - 1) x_(i)   (i = 1..M, sorted)
    coef = 2.0 * np.arange(1, M + 1) - M - 1
    spread = (x * coef).sum(-1) / (M * (M - 1))       # = 1/2 E|X - X'| (fair)
    return abs_err - spread


def crps_quantiles(quantiles, taus, y):
    """ CRPS from quantiles on an equally spaced midpoint grid of levels.

        CRPS = 2 int_0^1 rho_tau(y - q_tau) d tau, rho = pinball loss. With
        taus = (i - 1/2) / T the midpoint rule gives 2 * mean over the grid.

        Parameters
        ----------
        quantiles : array, shape (..., T)
        taus : array, shape (T,)
        y : array, shape (...)
    """
    q = np.asarray(quantiles, dtype=float)
    taus = np.asarray(taus, dtype=float)
    diff = np.asarray(y, dtype=float)[..., None] - q
    pinball = np.maximum(taus * diff, (taus - 1.0) * diff)
    return 2.0 * pinball.mean(-1)


def midpoint_levels(T=1000):
    """ Quantile levels (i - 1/2) / T, i = 1..T, for crps_quantiles. """
    return (np.arange(T) + 0.5) / T


def crps_climatology(train, y):
    """ CRPS of the empirical training distribution (inputs ignored), for skill scores.

        Exact CRPS of the empirical distribution of `train` (one output), via
        sorting and prefix sums: O((N + n) log N).

        Parameters
        ----------
        train : array, shape (N,)
        y : array, shape (n,)
    """
    x = np.sort(np.asarray(train, dtype=float))
    y = np.asarray(y, dtype=float)
    N = len(x)
    c = np.concatenate(([0.0], np.cumsum(x)))
    k = np.searchsorted(x, y)
    abs_err = (y * k - c[k] + (c[N] - c[k]) - y * (N - k)) / N
    spread = (x * (2.0 * np.arange(1, N + 1) - N - 1)).sum() / N ** 2
    return abs_err - spread


# ---------------------------------------------------------------------- #
#  Multivariate scores                                                     #
# ---------------------------------------------------------------------- #
def energy_score(samples, y):
    """ Energy score (multivariate CRPS) from samples, unbiased, O(M) per row.

        ES = E||X - y|| - 1/2 E||X - X'||. The second term uses the pairs
        (X_i, X_{i+1}) of the i.i.d. samples, which is unbiased without the
        O(M^2) pair sum. For D = 1 it estimates the CRPS.

        Parameters
        ----------
        samples : array, shape (n, M, D)
        y : array, shape (n, D)
    """
    S = np.asarray(samples, dtype=float)
    y = np.asarray(y, dtype=float)
    term1 = np.linalg.norm(S - y[:, None, :], axis=-1).mean(-1)
    term2 = np.linalg.norm(S - np.roll(S, 1, axis=1), axis=-1).mean(-1)
    return term1 - 0.5 * term2


def variogram_score(samples, y, p=0.5, weights=None):
    """ Variogram score of order p (Scheuerer & Hamill, 2015).

        VS = sum_{j<k} w_jk ( |y_j - y_k|^p - E|X_j - X_k|^p )^2.
        Unlike the energy score it reacts clearly to a wrong correlation structure.
        It depends on the units, so pass normalized outputs. Needs D >= 2
        (returns zeros otherwise).

        Parameters
        ----------
        samples : array, shape (n, M, D)
        y : array, shape (n, D)
        p : float
            Order (0.5 is the usual robust choice).
        weights : array, shape (D, D), optional
            Pair weights w_jk (default 1).
    """
    S = np.asarray(samples, dtype=float)
    y = np.asarray(y, dtype=float)
    n, _, D = S.shape
    out = np.zeros(n)
    for j in range(D):
        for k in range(j + 1, D):
            wjk = 1.0 if weights is None else weights[j, k]
            vy = np.abs(y[:, j] - y[:, k]) ** p
            vx = (np.abs(S[:, :, j] - S[:, :, k]) ** p).mean(-1)
            out += wjk * (vy - vx) ** 2
    return out


def gaussian_copula_logpdf(z, R):
    """ Log density of a Gaussian copula with correlation R at normal scores z.

        log c = -1/2 log|R| - 1/2 z^T (R^-1 - I) z.

        Parameters
        ----------
        z : array, shape (n, D)
            Normal scores Phi^-1(F_j(y_j)).
        R : array, shape (D, D)
    """
    z = np.asarray(z, dtype=float)
    L = np.linalg.cholesky(R)
    w = np.linalg.solve(L, z.T).T                       # w = L^-1 z,  w^T w = z^T R^-1 z
    logdet = 2.0 * np.log(np.diag(L)).sum()
    return -0.5 * logdet - 0.5 * ((w ** 2).sum(-1) - (z ** 2).sum(-1))


# ---------------------------------------------------------------------- #
#  Calibration and sharpness                                               #
# ---------------------------------------------------------------------- #
def pit_from_samples(samples, y, axis=1):
    """ Probability integral transform u = F(y) estimated from samples (mid-ranks).

        Parameters
        ----------
        samples : array, shape (n, M, D) (sample axis given by `axis`)
        y : array, shape (n, D)

        Returns
        -------
        array, shape (n, D), values in (0, 1)
    """
    S = np.moveaxis(np.asarray(samples, dtype=float), axis, -1)        # (n, D, M)
    y = np.asarray(y, dtype=float)[..., None]
    M = S.shape[-1]
    below = (S < y).sum(-1)
    ties = (S == y).sum(-1)
    return (below + 0.5 * ties + 0.5) / (M + 1)


def inside_central_interval(u, level):
    """ True where y lies in the central (equal-tailed) interval of the given level.

        y in [q_{(1-L)/2}, q_{(1+L)/2}]  <=>  (1-L)/2 <= u <= (1+L)/2, with u = F(y).
    """
    lo = 0.5 * (1.0 - level)
    return (u >= lo) & (u <= 1.0 - lo)


def coverage_from_pit(u, levels):
    """Compute empirical coverage from probability-integral-transform values.

    Parameters
    ----------
    u : array-like, shape (n_rows, n_targets)
        PIT values for observations and targets.
    levels : array-like
        Central interval levels to evaluate.

    Returns
    -------
    numpy.ndarray, shape (n_levels, n_targets)
        Empirical coverage at each requested level.
    """
    u = np.asarray(u, dtype=float)
    u = u.reshape(len(u), -1)
    return np.stack([inside_central_interval(u, L).mean(0) for L in levels])


def clopper_pearson(k, n, conf=0.95):
    """ Exact binomial confidence interval of a proportion k / n (e.g. a coverage). """
    k, n = np.asarray(k), np.asarray(n)
    a = 1.0 - conf
    lo = np.where(k > 0, stats.beta.ppf(a / 2, k, n - k + 1), 0.0)
    hi = np.where(k < n, stats.beta.ppf(1 - a / 2, k + 1, n - k), 1.0)
    return lo, hi


# ---------------------------------------------------------------------- #
#  Comparing two models on the same rows                                   #
# ---------------------------------------------------------------------- #
def paired_comparison(scores_a, scores_b, n_boot=5000, conf=0.95, seed=0):
    """Compare per-row scores from two models on the same test rows.

    Parameters
    ----------
    scores_a : array-like, shape (n_rows,)
        Scores for model A.
    scores_b : array-like, shape (n_rows,)
        Scores for model B.
    n_boot : int, optional
        Number of bootstrap resamples.
    conf : float, optional
        Confidence level for the interval.
    seed : int, optional
        Random seed used by the bootstrap.

    Returns
    -------
    dict
        Paired mean-difference, bootstrap confidence interval, and p-value.

    Notes
    -----
    ``d_i = scores_a[i] - scores_b[i]``; negative differences favor model A
    when lower scores indicate better predictions.
            mean_diff, ci_low, ci_high (bootstrap percentile interval of the mean
            difference), p_value (paired t-test), win_rate (fraction of rows where
            A < B), n.
    """
    a, b = np.asarray(scores_a, dtype=float), np.asarray(scores_b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    d = a[ok] - b[ok]
    n = len(d)
    if n < 2:
        return dict(mean_diff=np.nan, ci_low=np.nan, ci_high=np.nan, p_value=np.nan, win_rate=np.nan, n=n)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for start in range(0, n_boot, 500):                 # bounded memory for large n
        m = min(500, n_boot - start)
        boot[start:start + m] = d[rng.integers(0, n, size=(m, n))].mean(1)
    alpha = 1.0 - conf
    p = stats.ttest_1samp(d, 0.0).pvalue if np.any(d != d[0]) else (1.0 if d[0] == 0 else 0.0)
    return dict(mean_diff=float(d.mean()), ci_low=float(np.quantile(boot, alpha / 2)),
                ci_high=float(np.quantile(boot, 1 - alpha / 2)), p_value=float(p),
                win_rate=float((d < 0).mean()), n=n)
