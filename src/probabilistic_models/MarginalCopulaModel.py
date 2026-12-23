""" Models built from 1-D marginals and a Gaussian copula (TabPFN, KumoTabular).

    Marginal            : predictive distribution of one output for n rows
    MarginalCopulaModel : shared training, prediction, sampling, evaluation and
                          effect removal of such models
"""
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.linalg import solve_triangular
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from .ProbabilisticModel import ProbabilisticModel
from . import metrics as M


class Marginal:
    """ Predictive distribution of ONE output for n input rows, in the scaled output space.

        Subclasses implement cdf, icdf, mean, median, variance and logpdf; score and
        quantile_from_score have generic versions through the CDF, which a subclass
        can replace by exact ones (normal scores stay exact far in the tails).
        All methods return float64 numpy arrays.
    """
    def cdf(self, y):                  # (n,) -> (n,)
        """Evaluate cumulative probabilities.

        Parameters
        ----------
        y : array-like, shape (n_rows,)
            Values in the scaled output space.

        Returns
        -------
        numpy.ndarray, shape (n_rows,)
            Cumulative probabilities.
        """
        raise NotImplementedError

    def icdf(self, p):                 # (T,) or (n, T) -> (n, T)
        """Evaluate inverse cumulative probabilities.

        Parameters
        ----------
        p : array-like
            Probability levels in the scaled output space.

        Returns
        -------
        numpy.ndarray
            Quantile values corresponding to ``p``.
        """
        raise NotImplementedError

    def mean(self):                    # (n,)
        """Return the predictive mean for each input row."""
        raise NotImplementedError

    def median(self):                  # (n,)
        """Return the predictive median for each input row."""
        raise NotImplementedError

    def variance(self):                # (n,)
        """Return the predictive variance for each input row."""
        raise NotImplementedError

    def logpdf(self, y):               # (n,) -> (n,)
        """Evaluate log probability density.

        Parameters
        ----------
        y : array-like, shape (n_rows,)
            Values in the scaled output space.

        Returns
        -------
        numpy.ndarray, shape (n_rows,)
            Log-density values.
        """
        raise NotImplementedError

    def score(self, y, eps=1e-12):
        """ Normal score Phi^-1(F(y)) of every row, (n,). """
        return ndtri(np.clip(self.cdf(y), eps, 1 - eps))

    def quantile_from_score(self, z, eps=1e-12):
        """ Value with normal score z in every row, (n,) -> (n,). """
        return self.icdf(np.clip(ndtr(np.asarray(z, dtype=float)), eps, 1 - eps)[:, None])[:, 0]


class MarginalCopulaModel(ProbabilisticModel):
    """ Shared part of models that predict each output separately (TabPFN, KumoTabular).

        Every output j gets its own conditional distribution p(f_j | x) (a Marginal);
        the dependence between the outputs is a Gaussian copula with a constant
        correlation R, estimated from out-of-fold normal scores of the training data.

        Subclasses implement
            _fit_context(X, Y, device) -> context   (X, Y scaled; e.g. fitted regressors)
            _marginal(context, j, X, device) -> Marginal of output j for the rows X
        and list in _TRANSIENT the attributes that are not pickled (rebuilt from the
        stored training data on loading).

        Effect removal: since R does not depend on x, the copula cancels in the
        mapping, which becomes an exact per-output quantile mapping
            f_ref,j = F_j^-1( F_j(f_j | x_obs) | x_ref ).
        R is used for the joint scores w = A^-1 z (R = A A^T), i.e. for the alarm
        distance d2 = z^T R^-1 z.
    """

    POINT_ESTIMATES = ('mean', 'median')
    _SAVED_ATTRS = ()
    _TRANSIENT = ('context',)
    _LABEL = 'MarginalCopulaModel'

    def _fit_context(self, X, Y, device):
        """Build model context from scaled training inputs and outputs."""
        raise NotImplementedError

    def _marginal(self, context, j, X, device=None):
        """Return the predictive marginal for one output and input rows."""
        raise NotImplementedError

    def _config(self):
        """Return serializable model configuration information."""
        raise NotImplementedError     # no '.pt' format: save_model(format='pickle') only

    def train_and_validate(self, xi_train, yt_train, xi_val, yt_val, **params):
        """Validate that training uses the marginal-copula interface."""
        raise NotImplementedError(f"{type(self).__name__} is not trained with a loss; use train().")

    def _marginals(self, features, device=None):
        """ Marginal of every output for the (physical) input rows `features`. """
        X = self.q_scaler.transform(features)
        return [self._marginal(self.context, j, X, device) for j in range(len(self.output_names))]

    def _copula_factor(self):
        """Return the Cholesky factor of the fitted Gaussian copula correlation."""
        D = len(self.output_names)
        return np.linalg.cholesky(self.copula_corr + 1e-10 * np.eye(D))

    # ------------------------------------------------------------------ #
    #  Training                                                            #
    # ------------------------------------------------------------------ #
    def train(self, q, y, device='cpu', k_fold=None, split_type=None, random_seed=1997, train_test_ratio=None,
              **params):
        """ Store the data as context and estimate the output copula.

            Parameters
            ----------
            q, y : array-like
                Model inputs and outputs (all rows are used as context).
            device : str, optional
                'cpu' (default) or an explicit GPU such as 'cuda:1'.
            k_fold : int, optional
                Folds for the out-of-fold normal scores that give the copula
                correlation R (default None: 5 folds). In-sample scores would be too
                narrow, because the model sees the training rows in its context.
            split_type, train_test_ratio : optional
                Accepted for the same call as MDN / CRPS, but not used: there is no
                early stopping, so no validation split is needed and all rows are
                used as context.
            random_seed : int, optional
                Seed of the folds.
        """
        k_fold = 5 if k_fold is None else int(k_fold)
        if k_fold < 2:
            raise ValueError("k_fold must be at least 2 (out-of-fold scores for the copula).")
        self._check_finite(q, y)
        sd = np.asarray(y, dtype=float).std(axis=0)
        if np.any(sd == 0):
            raise ValueError(f"Constant output(s) {[n for n, s in zip(self.output_names, sd) if s == 0]}; remove them.")
        self.clear_predictive_cache()
        self.samples, self.QoI = q, y
        self.q_scaler = StandardScaler().fit(q)
        self.y_scaler = StandardScaler().fit(y)
        X = self.q_scaler.transform(q)
        Y = self.y_scaler.transform(y)
        self.train_config = dict(params, device=str(device), k_fold=k_fold, random_seed=random_seed)

        print(f"----- Training started for '{self._LABEL}' model ({len(Y)} context rows, {Y.shape[1]} outputs) -----")
        oof = np.empty(Y.shape)
        for fold, (tr, va) in enumerate(KFold(k_fold, shuffle=True, random_state=random_seed).split(X)):
            print(f"Copula fold {fold + 1}/{k_fold}")
            context = self._fit_context(X[tr], Y[tr], device)
            for j in range(Y.shape[1]):
                oof[va, j] = self._marginal(context, j, X[va], device).score(Y[va, j])
            del context
        self.oof_scores = oof
        self.copula_corr = np.corrcoef(oof.T) if Y.shape[1] > 1 else np.ones((1, 1))
        self.context = self._fit_context(X, Y, device)
        print(f"----- Training ended for '{self._LABEL}' model -----")

    # ------------------------------------------------------------------ #
    #  Prediction                                                          #
    # ------------------------------------------------------------------ #
    def predict(self, features, point=None, device=None):
        """Predict marginal point estimates in physical units.

        Parameters
        ----------
        features : pandas.DataFrame or array-like
            Input rows in physical units.
        point : {"mean", "median"}, optional
            Point estimate used for each marginal.
        device : str or torch.device, optional
            Device used for model evaluation.

        Returns
        -------
        numpy.ndarray, shape (n_rows, n_outputs)
            Point predictions in physical output units.
        """
        point = point or self.point_estimate
        if point not in self.POINT_ESTIMATES:
            raise ValueError(f"point must be one of {self.POINT_ESTIMATES}, got '{point}'")
        z = np.stack([m.mean() if point == 'mean' else m.median() for m in self._marginals(features, device)], 1)
        return self.y_scaler.inverse_transform(z)

    def predict_mean_and_var(self, features, device=None):
        """Predict marginal means and variances for physical input rows.

        Parameters
        ----------
        features : pandas.DataFrame or array-like
            Input rows in physical units.
        device : str or torch.device, optional
            Device used for model evaluation.

        Returns
        -------
        mean : numpy.ndarray, shape (n_rows, n_outputs)
            Marginal means in physical output units.
        var : numpy.ndarray, shape (n_rows, n_outputs)
            Marginal variances in physical output units.
        """
        margs = self._marginals(features, device)
        mean = np.stack([m.mean() for m in margs], 1)
        var = np.stack([m.variance() for m in margs], 1)
        return self.y_scaler.inverse_transform(mean), var * self.y_scaler.scale_ ** 2

    def _predictive(self, features, n_samples, seed, device=None):
        """ Mean (n, D) and joint samples (n, n_samples, D), physical units, from ONE
            model pass per output; marginals from the model, dependence from the
            copula (see ProbabilisticModel.predictive). """
        margs = self._marginals(features, device)
        n, D = len(features), len(margs)
        rng = np.random.default_rng(seed)
        u = ndtr(rng.standard_normal((n, n_samples, D)) @ self._copula_factor().T)
        mean = np.stack([m.mean() for m in margs], 1)
        out = np.stack([m.icdf(u[:, :, j]) for j, m in enumerate(margs)], 2)
        scale, shift = self.y_scaler.scale_, self.y_scaler.mean_
        return mean * scale + shift, out * scale + shift

    def sample(self, features, n_samples=2000, seed=None, device=None):
        """Generate joint predictive samples.

        Parameters
        ----------
        features : pandas.DataFrame or array-like
            Input rows in physical units.
        n_samples : int, optional
            Number of joint samples per input row.
        seed : int, optional
            Random seed used for sampling.
        device : str or torch.device, optional
            Device used for model evaluation.

        Returns
        -------
        numpy.ndarray, shape (n_rows, n_samples, n_outputs)
            Joint predictive samples in physical output units.
        """
        return self._predictive(self._input_frame(features), n_samples, seed, device=device)[1]

    def inference(self, features, n_samples=2000, seed=None, device=None):
        """Return joint predictive samples for one or more input rows.

        Parameters
        ----------
        features : pandas.DataFrame or array-like
            Input rows in physical units.
        n_samples : int, optional
            Number of joint samples per input row.
        seed : int, optional
            Random seed used for sampling.
        device : str or torch.device, optional
            Device used for model evaluation.

        Returns
        -------
        numpy.ndarray
            Shape ``(n_samples, n_outputs)`` for one row or
            ``(n_rows, n_samples, n_outputs)`` for multiple rows.
        """
        out = self.sample(features, n_samples=n_samples, seed=seed, device=device)
        return out[0] if out.shape[0] == 1 else out

    def _predictive_summary(self, features, Z, probs, n_samples, seed, device=None, n_crps_levels=1000, eps=1e-12):
        """ Exact quantities of the marginals (one pass per output): CRPS by the quantile
            integral on n_crps_levels levels, PIT, quantiles, mean, median, and the joint
            density = product of the marginal densities times the Gaussian copula
            density. Samples use the copula, as in sample(). """
        margs = self._marginals(features, device)
        n, D = Z.shape
        taus = M.midpoint_levels(n_crps_levels)
        rng = np.random.default_rng(seed)
        A = self._copula_factor()
        u_s = ndtr(rng.standard_normal((n, n_samples, D)) @ A.T)
        out = {k: np.empty((n, D)) for k in ('crps', 'pit', 'mean', 'median')}
        out['quantiles'] = np.empty((n, len(probs), D))
        out['samples'] = np.empty((n, n_samples, D))
        scores = np.empty((n, D))
        log_marg = np.zeros(n)
        for j, m in enumerate(margs):
            out['crps'][:, j] = M.crps_quantiles(m.icdf(taus), taus, Z[:, j])
            out['pit'][:, j] = m.cdf(Z[:, j])
            out['quantiles'][:, :, j] = m.icdf(probs)
            out['mean'][:, j] = m.mean()
            out['median'][:, j] = m.median()
            out['samples'][:, :, j] = m.icdf(u_s[:, :, j])
            scores[:, j] = m.score(Z[:, j], eps)
            log_marg += m.logpdf(Z[:, j])
        out['logpdf'] = log_marg + (M.gaussian_copula_logpdf(scores, self.copula_corr + 1e-10 * np.eye(D))
                                    if D > 1 else 0.0)
        return out

    def evaluate_model(self, y_train, X_test, y_test, verbose=False, point='mean', device='cpu'):
        """ Evaluate a forward model with the same metrics as MDN / CRPS (see _evaluate_model). """
        if self.inverse:
            raise NotImplementedError("evaluate_model is only available for forward models (inverse=False).")
        if point not in self.POINT_ESTIMATES:
            raise ValueError(f"point must be one of {self.POINT_ESTIMATES}, got '{point}'")
        saved = (self.point_estimate, getattr(self, 'predict_device', 'cpu'))
        self.point_estimate, self.predict_device = point, device
        try:
            return self._evaluate_model(y_train, X_test, y_test, verbose=verbose)
        finally:
            self.point_estimate, self.predict_device = saved

    # ------------------------------------------------------------------ #
    #  Effect removal (see ProbabilisticModel.map_to_reference)            #
    # ------------------------------------------------------------------ #
    def _reference_map(self, q_obs, z_obs, q_ref, device=None, eps=1e-12):
        """ Per-output quantile mapping through the marginals.

            Returns the mapped (scaled) outputs, the joint copula scores
            w = A^-1 z and the marginal scores z of the measurements.
        """
        X_obs = self.q_scaler.transform(q_obs)
        X_ref = self.q_scaler.transform(q_ref)
        D = z_obs.shape[1]
        marginal = np.empty((len(X_obs), D))
        z_ref = np.empty((len(X_obs), D))
        for j in range(D):
            marginal[:, j] = self._marginal(self.context, j, X_obs, device).score(z_obs[:, j], eps)
            z_ref[:, j] = self._marginal(self.context, j, X_ref, device).quantile_from_score(marginal[:, j], eps)
        joint = solve_triangular(self._copula_factor(), marginal.T, lower=True).T
        return z_ref, joint, marginal

    # ------------------------------------------------------------------ #
    #  Pickling: the context is rebuilt from the stored training data      #
    # ------------------------------------------------------------------ #
    def __getstate__(self):
        """Return state without transient context that can be rebuilt."""
        state = super().__getstate__()
        for attr in self._TRANSIENT:
            state.pop(attr, None)
        return state

    def __setstate__(self, state):
        """Restore state and rebuild transient marginal context."""
        self.__dict__.update(state)
        if hasattr(self, 'q_scaler'):
            self.context = self._fit_context(self.q_scaler.transform(self.samples),
                                             self.y_scaler.transform(self.QoI), 'cpu')
