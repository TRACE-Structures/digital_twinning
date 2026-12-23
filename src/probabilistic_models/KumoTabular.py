"""Tabular probabilistic marginal and copula models built with Kumo."""

from .MarginalCopulaModel import MarginalCopulaModel, Marginal
import warnings
import numpy as np
import torch
from scipy.special import ndtr, ndtri

# Kumo Tabular regression output: 999 quantiles q001 ... q999 at the levels 0.001 ... 0.999.
LEVELS = np.arange(1, 1000) / 1000.0
Z_KNOTS = ndtri(LEVELS)
_LOG_SQRT_2PI = 0.5 * np.log(2 * np.pi)


def _phi(z):
    """ Standard normal density, 0 at +-inf. """
    with np.errstate(over='ignore', invalid='ignore'):
        return np.where(np.isfinite(z), np.exp(-0.5 * np.square(z)) / np.sqrt(2 * np.pi), 0.0)


class QuantileMarginal(Marginal):
    """ Continuous distribution of one output for n rows from its 999 predicted quantiles
        (scaled space, float64).

        The quantile function is piecewise linear in the normal score z = Phi^-1(tau)
        between the knots tau = 0.001 ... 0.999, and continued linearly in z beyond
        them (Gaussian tails, slopes from the outer 1% of the quantiles). Hence:
        - the predicted quantiles are reproduced exactly;
        - CDF, normal scores, density, mean and variance are exact for this
          distribution (closed forms, no sampling); normal scores stay exact far in
          the tails, so large deviations (e.g. damage) are mapped without clipping;
        - a Gaussian predictive distribution is represented exactly.

        Parameters
        ----------
        q : array, shape (n, 999)
            Predicted quantiles (sorted; ties are separated by a negligible ramp).
        tail_knots : int
            Knots used for the tail slopes (default 9: tau 0.001 to 0.010, 0.990 to 0.999).
    """
    def __init__(self, q, tail_knots=9):
        """Initialize a normal-score quantile marginal.

        Parameters
        ----------
        q : numpy.ndarray, shape (n_rows, 999)
            Predicted quantiles in the scaled output space.
        tail_knots : int, optional
            Number of outer quantile knots used for Gaussian tail slopes.
        """
        q = np.asarray(q, dtype=float)
        if q.ndim != 2 or q.shape[1] != len(LEVELS):
            raise ValueError(f"expected quantiles of shape (n, {len(LEVELS)}), got {q.shape}")
        # Strictly increasing: steps below `tiny` (ties, unsorted pairs) are raised to
        # `tiny`; strictly increasing rows stay unchanged.
        ramp = (1e-9 * np.maximum(q[:, -1] - q[:, 0], 1e-12))[:, None] * np.arange(q.shape[1])
        self.q = np.maximum.accumulate(q - ramp, axis=1) + ramp
        t = tail_knots
        self.slope_left = (self.q[:, t] - self.q[:, 0]) / (Z_KNOTS[t] - Z_KNOTS[0])
        self.slope_right = (self.q[:, -1] - self.q[:, -1 - t]) / (Z_KNOTS[-1] - Z_KNOTS[-1 - t])

    # -- quantile function of the normal score ---------------------------------
    def _value(self, z):
        """ Quantile function at normal scores z, shape (n, T) -> (n, T). """
        K = len(Z_KNOTS)
        k = np.clip(np.searchsorted(Z_KNOTS, z), 1, K - 1)
        rows = np.arange(self.q.shape[0])[:, None]
        z0, z1 = Z_KNOTS[k - 1], Z_KNOTS[k]
        q0, q1 = self.q[rows, k - 1], self.q[rows, k]
        v = q0 + (q1 - q0) * (z - z0) / (z1 - z0)
        v = np.where(z < Z_KNOTS[0], self.q[:, :1] + self.slope_left[:, None] * (z - Z_KNOTS[0]), v)
        return np.where(z > Z_KNOTS[-1], self.q[:, -1:] + self.slope_right[:, None] * (z - Z_KNOTS[-1]), v)

    def _segment(self, y):
        """ Normal score and slope dQ/dz of every row at y, (n,) each. """
        y = np.asarray(y, dtype=float).reshape(-1)
        K, rows = len(Z_KNOTS), np.arange(len(y))
        k = (self.q < y[:, None]).sum(1)                                       # knots below y
        kk = np.clip(k, 1, K - 1)
        slope = (self.q[rows, kk] - self.q[rows, kk - 1]) / (Z_KNOTS[kk] - Z_KNOTS[kk - 1])
        z = Z_KNOTS[kk - 1] + (y - self.q[rows, kk - 1]) / slope
        z = np.where(k == 0, Z_KNOTS[0] + (y - self.q[:, 0]) / self.slope_left, z)
        z = np.where(k == K, Z_KNOTS[-1] + (y - self.q[:, -1]) / self.slope_right, z)
        slope = np.where(k == 0, self.slope_left, np.where(k == K, self.slope_right, slope))
        return z, slope

    # -- Marginal interface -------------------------------------------------------
    def score(self, y, eps=None):
        """Return normal scores for observed values."""
        return self._segment(y)[0]

    def quantile_from_score(self, z, eps=None):
        """Return values corresponding to normal-score quantiles."""
        return self._value(np.asarray(z, dtype=float).reshape(-1, 1))[:, 0]

    def cdf(self, y):
        """Return cumulative probabilities for observed values."""
        return ndtr(self.score(y))

    def icdf(self, p):
        """Return values at cumulative probability levels."""
        p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
        if p.ndim == 1:
            p = np.broadcast_to(p, (self.q.shape[0], len(p)))
        return self._value(ndtri(p))

    def logpdf(self, y):
        """Return log probability density at observed values."""
        z, slope = self._segment(y)
        return -0.5 * z ** 2 - _LOG_SQRT_2PI - np.log(slope)

    def median(self):
        """Return marginal median values."""
        return self.q[:, 499].copy()                                          # tau = 0.5

    def _pieces(self):
        """ Q(z) = a + b z on the segments [lo, hi] (tails included), shapes (n, K+1). """
        lo = np.concatenate(([-np.inf], Z_KNOTS))
        hi = np.concatenate((Z_KNOTS, [np.inf]))
        inner = np.diff(self.q, axis=1) / np.diff(Z_KNOTS)
        b = np.concatenate((self.slope_left[:, None], inner, self.slope_right[:, None]), axis=1)
        start = np.concatenate((self.q[:, :1], self.q), axis=1)              # value at the left end ...
        z_start = np.concatenate(([Z_KNOTS[0]], Z_KNOTS))                    # ... of each segment
        return b, start - b * z_start, lo, hi

    def _moments(self, shift):
        """ E[Q - shift] and E[(Q - shift)^2] in closed form. """
        b, a, lo, hi = self._pieces()
        a = a - shift[:, None]
        dP = ndtr(hi) - ndtr(lo)
        dphi = _phi(lo) - _phi(hi)                                           # int z phi(z) dz
        with np.errstate(invalid='ignore'):
            zphi = np.where(np.isfinite(lo), lo * _phi(lo), 0.0) - np.where(np.isfinite(hi), hi * _phi(hi), 0.0)
        m1 = (a * dP + b * dphi).sum(1)
        m2 = (a ** 2 * dP + 2 * a * b * dphi + b ** 2 * (dP + zphi)).sum(1)
        return m1, m2

    def mean(self):
        """Return marginal mean values."""
        m1, _ = self._moments(np.zeros(self.q.shape[0]))
        return m1

    def variance(self):
        """Return marginal variance values."""
        mu = self.mean()
        m1, m2 = self._moments(mu)                                           # centred: no cancellation
        return np.maximum(m2 - m1 ** 2, 0.0)


class KumoTabular(MarginalCopulaModel):
    """ NVIDIA Kumo Tabular (v1.0, weights revision v1.0.1) as a probabilistic model.

        Kumo Tabular is an in-context tabular foundation model: the training rows are
        the context and every query row gets 999 predicted quantiles of its target in
        one forward pass, without training. It predicts one target at a time, so
        every output j gets its own marginal p(f_j | x) (a QuantileMarginal) and the
        dependence between the outputs is a Gaussian copula, exactly as for TabPFN
        (see MarginalCopulaModel, which holds training, prediction, sampling,
        evaluation and effect removal).

        Forward mode (inverse=False): input = parameters q, output = QoIs.
        Inverse mode (inverse=True):  input = QoIs, output = parameters q.

        Licences: weights OpenMDW-1.1 (commercial use permitted), code
        (structured-data-models) Apache-2.0. Pretraining scope: up to 60,000 context
        rows and 100 columns. Needs `pip install structured-data-models`
        (Python >= 3.11, torch >= 2.7); the weights are downloaded from Hugging Face
        (nvidia/Kumo-Tabular) on first use. Runs on the CPU unless a device such as
        'cuda:1' is given; the large model is slow on the CPU.

        Parameters
        ----------
        Q, QoI_names, inverse :
            As for the other model types.
        size : {'small', 'medium', 'large'}
            Model size, about 28M / 62M / 215M parameters (default 'large').
        n_estimators : int
            Ensemble members (different preprocessing / column order), default 8.
        random_state : int
            Seed of the preprocessing randomness; fixed seed -> reproducible predictions.
        query_chunk_size : int
            Query rows per call (default 2048); the context is encoded once per output.
        estimator_batch_size : int or None
            Ensemble members run together (default 1; None: all; memory grows with it).
        half_precision : bool
            float16 autocast on CUDA (default True), as in NVIDIA's example.
        pretrained : bool
            Load the pretrained weights (default True; False only for tests).
    """

    _TRANSIENT = ('context', '_network')
    _LABEL = 'KumoTabular'
    MAX_CONTEXT_ROWS, MAX_COLUMNS = 60_000, 100       # pretraining scope

    def __init__(self, Q, QoI_names, inverse=False, size='large', n_estimators=8, random_state=0,
                 query_chunk_size=2048, estimator_batch_size=1, half_precision=True, pretrained=True):
        """Initialize a Kumo Tabular marginal-copula model."""
        if size not in ('small', 'medium', 'large'):
            raise ValueError(f"size must be 'small', 'medium' or 'large', got '{size}'")
        self.Q = Q
        self.QoI_names = QoI_names
        self.inverse = inverse
        self.size = size
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.query_chunk_size = query_chunk_size
        self.estimator_batch_size = estimator_batch_size
        self.half_precision = half_precision
        self.pretrained = pretrained
        self.point_estimate = 'mean'
        self.predict_device = 'cpu'
        if inverse:
            self.input_names, self.output_names = list(QoI_names), list(Q.variable_names())
        else:
            self.input_names, self.output_names = list(Q.variable_names()), list(QoI_names)

    # ------------------------------------------------------------------ #
    #  Network, context and marginals (see MarginalCopulaModel)            #
    # ------------------------------------------------------------------ #
    def _get_network(self):
        """ The sdm KumoTabular regressor, loaded once and kept on the CPU between calls. """
        net = getattr(self, '_network', None)
        if net is None:
            import sdm
            net = sdm.models.KumoTabular(task='regression', size=self.size, pretrained=self.pretrained, device='cpu')
            self._network = net
        return net

    def _fit_context(self, X, Y, device):
        """Prepare scaled training arrays as Kumo in-context data."""
        if X.shape[0] > self.MAX_CONTEXT_ROWS or X.shape[1] > self.MAX_COLUMNS:
            warnings.warn(f"{X.shape[0]} context rows x {X.shape[1]} columns exceeds Kumo Tabular's pretraining "
                          f"scope ({self.MAX_CONTEXT_ROWS} rows, {self.MAX_COLUMNS} columns); quality may drop.")
        return {'X': np.asarray(X, dtype=np.float32).copy(), 'Y': np.asarray(Y, dtype=np.float32).copy()}

    def _marginal(self, context, j, X, device=None):
        """Create a quantile marginal for one output and queried inputs."""
        return QuantileMarginal(self._quantiles(context['X'], context['Y'][:, j], X, device))

    def _quantiles(self, X_context, y_context, X_query, device=None):
        """ 999 quantiles (n_query, 999) of one target, scaled space, float64 on the CPU. """
        import sdm
        dev = torch.device(device or getattr(self, 'predict_device', 'cpu'))
        net = self._get_network()
        cols = [f'x{i}' for i in range(X_context.shape[1])]
        table = lambda a, c: sdm.TableTensor.from_tensor(torch.as_tensor(np.asarray(a, dtype=np.float32),
                                                                         device=dev), columns=c)
        out = []
        try:
            net.to(dev)
            with torch.amp.autocast(dev.type, dtype=torch.float16, enabled=self.half_precision and dev.type == 'cuda'):
                net.fit(table(X_context, cols), table(np.reshape(y_context, (-1, 1)), ['target']),
                        num_estimators=self.n_estimators, estimator_batch_size=self.estimator_batch_size,
                        generator=torch.Generator(device=dev).manual_seed(self.random_state))
                for start in range(0, len(X_query), self.query_chunk_size):
                    pred = net.predict(table(X_query[start:start + self.query_chunk_size], cols))
                    out.append(pred.numerical.reshape(-1, len(LEVELS)).double().cpu().numpy())
        finally:
            net.clear()
            net.to('cpu')
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return np.concatenate(out)