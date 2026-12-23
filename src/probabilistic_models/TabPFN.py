"""TabPFN-backed marginal and copula probabilistic models."""

from .MarginalCopulaModel import MarginalCopulaModel, Marginal
import copy
import numpy as np
import torch


def bar_icdf_grid(criterion, logits, p):
    """ Quantiles of a TabPFN FullSupportBarDistribution for several levels per row.

        Same as criterion.icdf (half-normal tails included), vectorized.

        Parameters
        ----------
        logits : torch.Tensor, shape (n, num_bars)
        p : array-like, shape (T,) (same levels for all rows) or (n, T)

        Returns
        -------
        torch.Tensor, shape (n, T)
    """
    p = torch.as_tensor(p, dtype=logits.dtype, device=logits.device).clamp(1e-12, 1 - 1e-12)
    if p.ndim == 1:
        p = p.expand(logits.shape[0], -1)
    p = p.contiguous()
    probs = logits.softmax(-1)
    cum = torch.cumsum(probs, -1)
    idx = torch.searchsorted(cum, p).clamp(0, criterion.num_bars - 1)                  # (n, T)
    before = torch.cat((torch.zeros_like(cum[:, :1]), cum[:, :-1]), -1).gather(-1, idx)
    cond = ((p - before) / probs.gather(-1, idx).clamp_min(1e-30)).clamp(0.0, 1.0)
    widths, borders = criterion.bucket_widths, criterion.borders
    values = borders[idx] + widths[idx] * cond
    left = criterion.halfnormal_with_p_weight_before(widths[0])
    right = criterion.halfnormal_with_p_weight_before(widths[-1])
    values = torch.where(idx == 0, borders[1] - left.icdf(1.0 - cond), values)
    return torch.where(idx == criterion.num_bars - 1, borders[-2] + right.icdf(cond), values)


def bar_icdf(criterion, logits, p):
    """Evaluate quantiles for a TabPFN bar distribution.

    Parameters
    ----------
    criterion : FullSupportBarDistribution
        TabPFN criterion defining distribution breakpoints.
    logits : torch.Tensor
        Bar-distribution logits.
    p : array-like
        Cumulative probability levels.

    Returns
    -------
    torch.Tensor
        Quantiles for the requested probability levels.
    """
    """ Per-row inverse CDF: p holds one probability per row, shape (n,). """
    p = torch.as_tensor(p, dtype=logits.dtype, device=logits.device)
    return bar_icdf_grid(criterion, logits, p[:, None])[:, 0]


def bar_logpdf(criterion, logits, y):
    """Evaluate log density for a TabPFN bar distribution.

    Parameters
    ----------
    criterion : FullSupportBarDistribution
        TabPFN criterion defining distribution breakpoints.
    logits : torch.Tensor
        Bar-distribution logits.
    y : array-like, shape (n_rows, 1)
        Target values.

    Returns
    -------
    torch.Tensor, shape (n_rows,)
        Log-density values.
    """
    with torch.no_grad():
        return -criterion(logits, torch.as_tensor(y, dtype=logits.dtype).reshape(-1))


class BarMarginal(Marginal):
    """ TabPFN bar distribution (half-normal tails) of one output for n rows, scaled space, float64. """

    def __init__(self, logits, criterion):
        """Initialize a TabPFN bar-distribution marginal.

        Parameters
        ----------
        logits : torch.Tensor
            TabPFN bar-distribution logits.
        criterion : FullSupportBarDistribution
            TabPFN criterion defining the distribution.
        """
        self.logits, self.criterion = logits, criterion

    def _y(self, y):
        """Convert target values to a Tensor in the marginal's dtype and shape."""
        return torch.as_tensor(np.asarray(y, dtype=float).reshape(-1, 1), dtype=self.logits.dtype)

    def cdf(self, y):
        """Return cumulative probabilities for observed values."""
        return self.criterion.cdf(self.logits, self._y(y))[:, 0].double().numpy()

    def icdf(self, p):
        """Return values at cumulative probability levels."""
        return bar_icdf_grid(self.criterion, self.logits, p).double().numpy()

    def mean(self):
        """Return marginal mean values."""
        return self.criterion.mean(self.logits).double().numpy()

    def median(self):
        """Return marginal median values."""
        return self.criterion.median(self.logits).double().numpy()

    def variance(self):
        """Return marginal variance values."""
        return self.criterion.variance(self.logits).double().numpy()

    def logpdf(self, y):
        """Return log probability density at observed values."""
        return bar_logpdf(self.criterion, self.logits, np.asarray(y, dtype=float)).double().numpy()


class TabPFN(MarginalCopulaModel):
    """ TabPFN (v2) regressors as a probabilistic model.

        One TabPFNRegressor per output gives the full conditional marginal
        distribution p(f_j | x) of every output (a bar distribution with half-normal
        tails), in context: "training" only stores the data. The dependence between
        the outputs is a Gaussian copula (see MarginalCopulaModel, which holds
        training, prediction, sampling, evaluation and effect removal).

        Forward mode (inverse=False): input = parameters q, output = QoIs.
        Inverse mode (inverse=True):  input = QoIs, output = parameters q.

        Everything runs on the CPU unless a device such as 'cuda:1' is given. TabPFN
        is slow on the CPU and, for v2, refuses more than 1000 training rows there
        unless the environment variable TABPFN_ALLOW_CPU_LARGE_DATASET=true is set.
    """

    _TRANSIENT = ('context', 'regressors')       # 'regressors': files pickled before the refactoring
    _LABEL = 'TabPFN'

    def __init__(self, Q, QoI_names, inverse=False, n_estimators=8, random_state=0, version='v2',
                 ignore_pretraining_limits=False):
        """Initialize a TabPFN marginal-copula model."""
        self.Q = Q
        self.QoI_names = QoI_names
        self.inverse = inverse
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.version = version
        self.ignore_pretraining_limits = ignore_pretraining_limits
        self.point_estimate = 'mean'
        self.predict_device = 'cpu'
        if inverse:
            self.input_names, self.output_names = list(QoI_names), list(Q.variable_names())
        else:
            self.input_names, self.output_names = list(Q.variable_names()), list(QoI_names)

    @property
    def regressors(self):
        """ The fitted TabPFNRegressor of every output (the model's context). """
        return self.context

    # ------------------------------------------------------------------ #
    #  Context and marginals (see MarginalCopulaModel)                     #
    # ------------------------------------------------------------------ #
    def _new_regressor(self, device='cpu'):
        """Create a configured TabPFN regressor for one output."""
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion
        return TabPFNRegressor.create_default_for_version(
            ModelVersion(self.version), device=device, n_estimators=self.n_estimators,
            random_state=self.random_state, ignore_pretraining_limits=self.ignore_pretraining_limits)

    def _fit_context(self, X, Y, device):
        """Fit one TabPFN regressor for each scaled output."""
        regressors = []
        for j in range(Y.shape[1]):
            reg = self._new_regressor(device)
            reg.fit(X, Y[:, j])
            reg.to('cpu')                         # kept on the CPU between calls
            regressors.append(reg)
        return regressors

    def _full(self, regressors, j, X, device=None):
        """ (logits, criterion) of output j in the scaled output space, on the CPU, in float64.

            float64: in float32, probabilities within ~6e-8 of 1 round to 1, so the
            right tail of icdf gives inf and the eps clipping of the CDF (1 - 1e-12)
            has no effect. The criterion is the regressor's own object, so it is
            copied before the cast instead of being changed in place.
        """
        device = device or getattr(self, 'predict_device', 'cpu')
        reg = regressors[j]
        try:
            reg.to(device)
            out = reg.predict(X, output_type='full')
        finally:
            reg.to('cpu')
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        criterion = copy.deepcopy(out['criterion']).to('cpu', torch.float64)
        logits = torch.as_tensor(out['logits']).to('cpu', torch.float64)
        if logits.shape[-1] != criterion.num_bars:
            raise ValueError(f"Output '{self.output_names[j]}' is constant in the training data; remove it.")
        return logits, criterion

    def _marginal(self, context, j, X, device=None):
        """Create a bar-distribution marginal for one output and inputs."""
        return BarMarginal(*self._full(context, j, X, device))

