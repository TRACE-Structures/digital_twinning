""" Comparison of probabilistic models (MDN, CRPS, TabPFN, KumoTabular, ...).

    evaluate_samples       : MAE, RMSE, CRPS, NLL, coverage, MPIW per output from
                             predictive draws (sample_metrics.py), the same for every model
    compare_models         : evaluate_samples of several models on several splits, one table
    style_metrics          : formatted view of that table
    evaluate_probabilistic : proper scores with exact quantities where the model
                             provides them (_predictive_summary), else from samples

    The models also offer evaluate_samples / evaluate_probabilistic as methods,
    which call the functions here.
"""
import numpy as np
import pandas as pd
from . import metrics as M
from . import sample_metrics as SM


def evaluate_samples(model, X, y, n_samples=2000, seed=1997, level=0.95, chunk_size=None, device=None,
                     cache=True, **options):
    """ MAE, RMSE, CRPS, NLL, coverage and MPIW of every output, from predictive draws.

        Same numbers for every model type: all metrics are computed from the
        draws of predictive() with the functions of sample_metrics.py (no exact
        quantities), in physical units.

        Parameters
        ----------
        X : pd.DataFrame or array, shape (n, n_inputs)
        y : pd.DataFrame or array, shape (n, D); columns matched by name if possible.
        n_samples, seed, device, cache, **options :
            See predictive().
        level : float
            Level of the central interval (coverage, MPIW), default 0.95.
        chunk_size : int, optional
            Rows per predictive() call (default None: all at once, ~ n * n_samples * D
            floats in memory). Chunk k uses seed + its first row, and the results
            are combined exactly (weighted means; RMSE through its square).

        Returns
        -------
        pd.DataFrame, index 'output', columns MAE, RMSE, CRPS, NLL,
        'coverage <level>', 'MPIW <level>'.
    """
    names = list(model.output_names)
    Y = model._output_array(y, 'y')
    if len(X) != len(Y):
        raise ValueError(f"X has {len(X)} rows, y has {len(Y)}")
    model._check_finite(X, Y)
    n = len(Y)
    step = n if chunk_size is None else int(chunk_size)
    cov, width = f'coverage {level:.0%}', f'MPIW {level:.0%}'
    totals = {c: np.zeros(len(names)) for c in ('MAE', 'MSE', 'CRPS', 'NLL', cov, width)}
    X_arr = X if isinstance(X, pd.DataFrame) else np.asarray(X)
    for start in range(0, n, step):
        sl = slice(start, start + step)
        Xc = X_arr.iloc[sl] if isinstance(X_arr, pd.DataFrame) else X_arr[sl]
        _, draws = model.predictive(Xc, n_samples=n_samples, seed=None if seed is None else seed + start,
                                   device=device, cache=cache, **options)
        w = len(Y[sl]) / n
        for d in range(len(names)):
            samples, y_d = draws[:, :, d].T, Y[sl, d]          # (S, N_chunk), (N_chunk,)
            totals['MAE'][d] += w * SM.mae(samples, y_d)
            totals['MSE'][d] += w * SM.rmse(samples, y_d) ** 2
            totals['CRPS'][d] += w * SM.crps(samples, y_d)
            totals['NLL'][d] += w * SM.nll(samples, y_d)
            totals[cov][d] += w * SM.coverage(samples, y_d, level)
            totals[width][d] += w * SM.mpiw(samples, level)
    table = pd.DataFrame(totals, index=pd.Index(names, name='output'))
    table.insert(1, 'RMSE', np.sqrt(table.pop('MSE')))
    return table


def compare_models(models, splits, n_samples=2000, seed=1997, level=0.95, **kwargs):
    """ evaluate_samples of every model on every split, in one table.

        Parameters
        ----------
        models : dict
            label -> trained model (MDN, CRPS, TabPFN, ...), all with the same outputs.
        splits : dict
            split name -> (X, y); the dict order fixes the order of the splits.
        n_samples, seed, level, **kwargs :
            Passed to evaluate_samples (e.g. chunk_size, device, cache).

        Returns
        -------
        pd.DataFrame indexed by (output, split, model), sorted by output and split.
        Show it with style_metrics(table, level).
    """
    outputs = {label: list(m.output_names) for label, m in models.items()}
    if len({tuple(o) for o in outputs.values()}) > 1:
        raise ValueError(f"The models have different outputs: {outputs}")
    frames = []
    for label, model in models.items():
        for split, (X_s, y_s) in splits.items():
            t = evaluate_samples(model, X_s, y_s, n_samples=n_samples, seed=seed, level=level, **kwargs)
            frames.append(t.reset_index().assign(split=split, model=label))
    table = pd.concat(frames, ignore_index=True)
    table['split'] = pd.Categorical(table['split'], categories=list(splits), ordered=True)
    return table.sort_values(['output', 'split'], kind='stable').set_index(['output', 'split', 'model'])


def style_metrics(table, level=0.95):
    """ Formatted view of a compare_models table (for notebooks). """
    return table.style.format({'MAE': '{:.4f}', 'RMSE': '{:.4f}', 'CRPS': '{:.4f}', 'NLL': '{:.3f}',
                               f'coverage {level:.0%}': '{:.1%}', f'MPIW {level:.0%}': '{:.4f}'})


def evaluate_probabilistic(model, X_test, y_test, y_train, levels=(0.5, 0.8, 0.9, 0.95, 0.99), n_samples=5000,
                           seed=0, chunk_size=512, variogram_p=0.5, conf=0.95, device=None, verbose=False,
                           return_details=False):
    """ Evaluate the predictive distribution on a test set with proper scores.

        Works for every model type and direction (forward: X = parameters,
        y = QoIs; inverse: X = QoIs, y = parameters). Exact quantities are used
        where the model provides them (MDN: all; TabPFN: all, with a Gaussian
        copula for the dependence; CRPS model: none, everything from samples).

        Units: all '_norm' scores use outputs divided by the std of y_train
        (ddof=0). Give every compared model the SAME y_train, then the numbers
        are directly comparable between models and between outputs.

        Parameters
        ----------
        X_test : pd.DataFrame or array, shape (n, n_inputs)
        y_test : pd.DataFrame or array, shape (n, D)
        y_train : pd.DataFrame or array
            Training outputs: normalization and climatological reference.
        levels : tuple of float
            Nominal levels of the central prediction intervals.
        n_samples : int
            Samples per test row for the sample-based scores (default 5000).
        seed : int
            Seed of the samples (chunk k uses seed + first row of the chunk).
        chunk_size : int
            Test rows per pass (memory ~ chunk_size * n_samples * D). TabPFN
            re-reads its whole context on every pass: use a large chunk there.
        variogram_p : float
            Order of the variogram score (default 0.5).
        conf : float
            Confidence of the Clopper-Pearson intervals of the coverages.
        device : str, optional
            Device of the network passes (default: the model's predict device).
        verbose : bool
            Print the per-output table and the summary, in the style of evaluate_model.
        return_details : bool
            Also return a third element with the per-row data (default False).

        Returns
        -------
        list
            [per_output, summary] as PredictiveModel.evaluate_model, or
            [per_output, summary, details] with return_details=True.

            per_output : pd.DataFrame indexed by 'Output_Name', one row per output
                CRPS, CRPS_norm, CRPSS, RMSE, NRMSE, MAE, NMAE, Pearson,
                cov_<L>, width_<L>, width_norm_<L>
            summary : dict of headline numbers (mean over outputs / rows)
                CRPS_norm, CRPSS, ES_norm, VS_norm, NLL_norm, NRMSE, NMAE,
                cov_<L>, width_norm_<L>, n_test, exact_<quantity>
            details : dict
                'coverage'  : pd.DataFrame, rows (output, level): coverage, CP interval, widths
                'rows'      : pd.DataFrame, per-test-row scores for paired comparisons
                              (CRPS_norm, ES_norm, VS_norm, NLL_norm, SE_norm, AE_norm)
                'crps_rows' : pd.DataFrame (n, D), per-row normalized CRPS of every output
                'pit'       : pd.DataFrame (n, D), PIT values (histogram: calibration)
    """
    if not hasattr(model, 'y_scaler'):
        raise RuntimeError("The model is not trained yet.")
    names = list(model.output_names)
    Y = model._output_array(y_test, 'y_test')
    Ytr = model._output_array(y_train, 'y_train')
    n, D = Y.shape
    if len(X_test) != n:
        raise ValueError(f"X_test has {len(X_test)} rows, y_test has {n}")
    index = y_test.index if isinstance(y_test, (pd.DataFrame, pd.Series)) else pd.RangeIndex(n)
    model._check_finite(X_test, Y)

    mu_tr, sd_tr = Ytr.mean(0), Ytr.std(0)
    if np.any(sd_tr == 0):
        raise ValueError(f"Constant output(s) in y_train: {[c for c, s in zip(names, sd_tr) if s == 0]}")
    m_mean, m_scale = np.asarray(model.y_scaler.mean_, float), np.asarray(model.y_scaler.scale_, float)
    to_norm = lambda z: (z * m_scale + m_mean - mu_tr) / sd_tr        # model-scaled -> normalized
    Z = (Y - m_mean) / m_scale
    Yn = (Y - mu_tr) / sd_tr

    levels = tuple(float(L) for L in levels)
    probs = np.array(sorted({p for L in levels for p in (0.5 * (1 - L), 0.5 * (1 + L))}))

    keys = ('crps', 'pit', 'quantiles', 'mean', 'median', 'es', 'vs', 'logpdf')
    acc = {k: [] for k in keys}
    exact = {}
    for start in range(0, n, chunk_size):
        sl = slice(start, start + chunk_size)
        Xc = X_test.iloc[sl] if isinstance(X_test, pd.DataFrame) else np.asarray(X_test)[sl]
        Zc = Z[sl]
        ex = model._predictive_summary(Xc, Zc, probs, n_samples, seed + start, device=device)
        for k in ('samples', 'crps', 'pit', 'quantiles', 'logpdf', 'mean', 'median'):
            exact[k] = exact.get(k, True) and k in ex
        S = ex.get('samples')
        if S is None:
            S = (np.asarray(model.sample(Xc, n_samples=n_samples, seed=seed + start, device=device))
                 - m_mean) / m_scale
        S = np.asarray(S, dtype=float)
        acc['crps'].append(ex['crps'] if 'crps' in ex else M.crps_samples(S, Zc, axis=1))
        acc['pit'].append(ex['pit'] if 'pit' in ex else M.pit_from_samples(S, Zc))
        acc['quantiles'].append(ex['quantiles'] if 'quantiles' in ex
                                else np.moveaxis(np.quantile(S, probs, axis=1), 0, 1))
        acc['mean'].append(ex['mean'] if 'mean' in ex else S.mean(1))
        acc['median'].append(ex['median'] if 'median' in ex else np.median(S, axis=1))
        acc['logpdf'].append(ex['logpdf'] if 'logpdf' in ex else np.full(len(Zc), np.nan))
        Sn = to_norm(S)
        acc['es'].append(M.energy_score(Sn, Yn[sl]))
        acc['vs'].append(M.variogram_score(Sn, Yn[sl], p=variogram_p) if D > 1 else np.full(len(Zc), np.nan))
        del S, Sn
    res = {k: np.concatenate(v) for k, v in acc.items()}

    # ---- conversions to physical / normalized units ----
    crps_norm = res['crps'] * m_scale / sd_tr                          # (n, D)
    quant = res['quantiles'] * m_scale + m_mean                        # (n, P, D) physical
    mean_pred = res['mean'] * m_scale + m_mean
    median_pred = res['median'] * m_scale + m_mean
    nll_norm = -(res['logpdf'] - np.log(m_scale).sum() + np.log(sd_tr).sum())
    pit = res['pit']
    crps_clim = np.stack([M.crps_climatology(Ytr[:, j], Y[:, j]) for j in range(D)], 1) / sd_tr

    # ---- per output ----
    err_mean, err_med = mean_pred - Y, median_pred - Y
    per = pd.DataFrame(index=pd.Index(names, name='Output_Name'))
    per['CRPS'] = crps_norm.mean(0) * sd_tr
    per['CRPS_norm'] = crps_norm.mean(0)
    per['CRPSS'] = 1.0 - crps_norm.mean(0) / crps_clim.mean(0)
    per['RMSE'] = np.sqrt((err_mean ** 2).mean(0))
    per['NRMSE'] = per['RMSE'] / sd_tr
    per['MAE'] = np.abs(err_med).mean(0)
    per['NMAE'] = per['MAE'] / sd_tr
    per['Pearson'] = [np.corrcoef(Y[:, j], mean_pred[:, j])[0, 1] if np.std(mean_pred[:, j]) > 0 else np.nan
                      for j in range(D)]
    cov_rows = []
    for L in levels:
        inside = M.inside_central_interval(pit, L)                     # (n, D)
        k = inside.sum(0)
        lo, hi = M.clopper_pearson(k, n, conf)
        width = quant[:, np.searchsorted(probs, 0.5 * (1 + L))] - quant[:, np.searchsorted(probs, 0.5 * (1 - L))]
        tag = f'{100 * L:g}'
        per[f'cov_{tag}'] = k / n
        per[f'width_{tag}'] = width.mean(0)
        per[f'width_norm_{tag}'] = width.mean(0) / sd_tr
        for j, name in enumerate(names):
            cov_rows.append(dict(output=name, level=L, coverage=k[j] / n, ci_low=lo[j], ci_high=hi[j],
                                 width=width[:, j].mean(), width_norm=width[:, j].mean() / sd_tr[j]))
    coverage = pd.DataFrame(cov_rows).set_index(['output', 'level'])

    # ---- per row (for paired comparisons) ----
    rows = pd.DataFrame({'CRPS_norm': crps_norm.mean(1), 'ES_norm': res['es'], 'VS_norm': res['vs'],
                         'NLL_norm': nll_norm, 'SE_norm': ((err_mean / sd_tr) ** 2).mean(1),
                         'AE_norm': np.abs(err_med / sd_tr).mean(1)}, index=index)

    summary = {'CRPS_norm': float(crps_norm.mean()), 'CRPSS': float(per['CRPSS'].mean()),
               'ES_norm': float(res['es'].mean()),
               'VS_norm': float(res['vs'].mean()) if D > 1 else np.nan,
               'NLL_norm': float(nll_norm.mean()),
               'NRMSE': float(per['NRMSE'].mean()), 'NMAE': float(per['NMAE'].mean())}
    for L in levels:
        tag = f'{100 * L:g}'
        summary[f'cov_{tag}'] = float(per[f'cov_{tag}'].mean())
        summary[f'width_norm_{tag}'] = float(per[f'width_norm_{tag}'].mean())
    summary['n_test'] = n
    summary.update({f'exact_{k}': bool(v) for k, v in exact.items() if k != 'samples'})

    if verbose:
        print(f"\n--- Probabilistic evaluation of {type(model).__name__} ({n} test rows) ---")
        print("\n--- Individual Output Metrics (Table) ---")
        print(per.round(3))
        print("\n--- Summary Metrics ---")
        for key, value in summary.items():
            print(f"{key}: {value:.3f}" if isinstance(value, float) else f"{key}: {value}")

    if not return_details:
        return [per, summary]
    details = {'coverage': coverage, 'rows': rows,
               'crps_rows': pd.DataFrame(crps_norm, index=index, columns=names),
               'pit': pd.DataFrame(pit, index=index, columns=names)}
    return [per, summary, details]
