""" Fair comparison of probabilistic model types (MDN, CRPS, TabPFN, ...).

    Every model is trained on exactly the same rows and evaluated on the same
    held-out rows of K outer folds, optionally for several training seeds and
    training-set sizes (learning curve). The per-row scores of all models are
    then compared pairwise against the best model.
"""
import time
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold

from .metrics import paired_comparison

ROW_METRICS = ('CRPS_norm', 'ES_norm', 'VS_norm', 'NLL_norm', 'SE_norm', 'AE_norm')
HEADLINE = ('CRPS_norm', 'CRPSS', 'ES_norm', 'VS_norm', 'NLL_norm', 'NRMSE', 'NMAE')


def compare_models(factories, X, Y, n_folds=5, seeds=(0,), train_fractions=(1.0,), train_kwargs=None,
                   eval_kwargs=None, model_eval_kwargs=None, reference_metric='CRPS_norm', random_state=0,
                   n_boot=5000, verbose=True):
    """ Cross-validated comparison of several model types on the same data.

        Parameters
        ----------
        factories : dict {name: callable(seed) -> untrained ProbabilisticModel}
            One constructor per model type. The seed lets the factory set e.g.
            TabPFN's random_state; torch / numpy are also seeded before each fit.
        X, Y : pd.DataFrame
            Model inputs and outputs (forward: parameters, QoIs; inverse: QoIs,
            parameters). All factories must build models of the same direction.
        n_folds : int
            Outer folds; each row is a test row exactly once (default 5).
        seeds : tuple of int
            Training seeds per fold (network initialization, TabPFN random_state).
        train_fractions : tuple of float
            Fractions of the training fold that are used (learning curve). The
            subsets are nested and identical for all models.
        train_kwargs : dict {name: dict}, optional
            Keyword arguments of model.train per model type.
        eval_kwargs : dict, optional
            Keyword arguments of evaluate_probabilistic for all models
            (e.g. n_samples, levels, device).
        model_eval_kwargs : dict {name: dict}, optional
            Per-model overrides of eval_kwargs (e.g. {'TabPFN': {'chunk_size': 5000}}).
        reference_metric : str
            Per-row metric that selects the best model for the paired comparisons.
        random_state : int
            Seed of the folds and the training subsets.
        n_boot : int
            Bootstrap resamples of the paired comparisons.

        Returns
        -------
        dict with
            'folds'    : one row per (model, fold, seed, fraction): summary numbers,
                         n_train, train / evaluation time
            'summary'  : mean and std over folds and seeds per (model, fraction)
            'paired'   : paired differences of every model against the best one, per
                         fraction and metric, on all test rows pooled over the folds
                         (scores averaged over the seeds first); fold_win_rate is the
                         fraction of (fold, seed) runs in which the model beats the best
            'rows'     : per-test-row scores of every run (long format)
            'coverage' : per-output coverage of every run (reliability diagram data)
    """
    train_kwargs = train_kwargs or {}
    eval_kwargs = eval_kwargs or {}
    model_eval_kwargs = model_eval_kwargs or {}
    if not isinstance(X, pd.DataFrame) or not isinstance(Y, pd.DataFrame):
        raise TypeError("X and Y must be DataFrames")
    if len(X) != len(Y):
        raise ValueError("X and Y have different numbers of rows")

    records, rows, coverages = [], [], []
    folds = KFold(n_folds, shuffle=True, random_state=random_state).split(X)
    for fold, (tr, te) in enumerate(folds):
        X_te, Y_te = X.iloc[te], Y.iloc[te]
        order = np.random.default_rng(random_state + fold).permutation(tr)
        for frac in train_fractions:
            idx = np.sort(order[:max(2, int(round(frac * len(tr))))])
            X_tr, Y_tr = X.iloc[idx], Y.iloc[idx]
            for name, make in factories.items():
                for seed in seeds:
                    if verbose:
                        print(f"=== fold {fold + 1}/{n_folds} | fraction {frac:g} ({len(idx)} rows) | "
                              f"{name} | seed {seed} ===")
                    torch.manual_seed(seed)
                    np.random.seed(seed)
                    model = make(seed)
                    t0 = time.perf_counter()
                    model.train(X_tr, Y_tr, **train_kwargs.get(name, {}))
                    t_train = time.perf_counter() - t0
                    t0 = time.perf_counter()
                    ev = model.evaluate_probabilistic(X_te, Y_te, Y_tr,
                                                      **{**eval_kwargs, **model_eval_kwargs.get(name, {})})
                    t_eval = time.perf_counter() - t0
                    tags = dict(model=name, fold=fold, seed=seed, train_fraction=frac)
                    records.append({**tags, 'n_train': len(idx), 'train_time_s': t_train,
                                    'eval_time_s': t_eval, **ev['summary']})
                    r = ev['rows'].reset_index(drop=True)
                    r.insert(0, 'row', te)
                    rows.append(r.assign(**tags))
                    coverages.append(ev['coverage'].reset_index().assign(**tags))

    folds_df = pd.DataFrame(records)
    rows_df = pd.concat(rows, ignore_index=True)
    coverage_df = pd.concat(coverages, ignore_index=True)

    numeric = [c for c in folds_df.columns if c not in ('model', 'fold', 'seed', 'train_fraction')
               and pd.api.types.is_numeric_dtype(folds_df[c]) and not c.startswith('exact_')]
    summary = folds_df.groupby(['train_fraction', 'model'])[numeric].agg(['mean', 'std'])

    paired = _paired_against_best(folds_df, rows_df, reference_metric, n_boot, random_state)

    if verbose:
        cols = [c for c in HEADLINE if c in folds_df] + [c for c in folds_df if c.startswith('cov_')]
        print("\n--- Mean over folds and seeds ---")
        print(folds_df.groupby(['train_fraction', 'model'])[cols].mean().round(4).to_string())
        if len(paired):
            print(f"\n--- Paired differences against the best model by {reference_metric} "
                  f"(negative = better than the best) ---")
            print(paired.round(4).to_string(index=False))

    return {'folds': folds_df, 'summary': summary, 'paired': paired, 'rows': rows_df, 'coverage': coverage_df}


def compare_trained_models(models, X_test, Y_test, Y_train, eval_kwargs=None, model_eval_kwargs=None,
                           reference_metric='CRPS_norm', n_boot=5000, seed=0, verbose=True):
    """ Compare models that are already trained, on one common held-out test set.

        No training happens here, so the comparison is only as fair as the
        training was: all models should have seen the same training rows
        (Y_train), and none of them the test rows. Both are checked where the
        model still holds its training data (pickled models; '.pt' files hold none).

        Parameters
        ----------
        models : dict {name: trained ProbabilisticModel}
        X_test, Y_test : pd.DataFrame
            Common test inputs and outputs.
        Y_train : pd.DataFrame
            The common training outputs: normalization and climatology reference.
        eval_kwargs, model_eval_kwargs, reference_metric, n_boot, verbose :
            As in compare_models.
        seed : int
            Seed of the evaluation samples and of the bootstrap.

        Returns
        -------
        dict with
            'summary'      : one row per model (headline numbers, n_train, eval time)
            'per_output'   : per-output tables of all models (model, output) rows
            'coverage'     : coverage per (model, output, level)
            'paired'       : paired differences against the best model (fold_win_rate is
                             NaN: there is a single test set)
            'rows'         : per-test-row scores of all models
            'evaluations'  : the full evaluate_probabilistic result of every model
    """
    eval_kwargs = dict(eval_kwargs or {})
    eval_kwargs.setdefault('seed', seed)
    model_eval_kwargs = model_eval_kwargs or {}
    _check_trained_models(models, X_test, Y_train)

    records, rows, evaluations = [], [], {}
    for name, model in models.items():
        if verbose:
            print(f"=== evaluating {name} ===")
        t0 = time.perf_counter()
        ev = model.evaluate_probabilistic(X_test, Y_test, Y_train, **{**eval_kwargs, **model_eval_kwargs.get(name, {})})
        evaluations[name] = ev
        stored = getattr(model, 'samples', None)
        records.append({'model': name, 'fold': 0, 'seed': 0, 'train_fraction': 1.0,
                        'n_train': len(stored) if stored is not None else np.nan,
                        'refit_full': getattr(model, 'train_config', {}).get('refit_full', np.nan),
                        'eval_time_s': time.perf_counter() - t0, **ev['summary']})
        r = ev['rows'].reset_index(drop=True)
        r.insert(0, 'row', np.arange(len(r)))
        rows.append(r.assign(model=name, fold=0, seed=0, train_fraction=1.0))

    folds_df = pd.DataFrame(records)
    rows_df = pd.concat(rows, ignore_index=True)
    paired = _paired_against_best(folds_df, rows_df, reference_metric, n_boot, seed)
    if len(paired):
        paired = paired.drop(columns=['train_fraction']).assign(fold_win_rate=np.nan)
    summary = folds_df.drop(columns=['fold', 'seed', 'train_fraction']).set_index('model')
    per_output = pd.concat({n: ev['per_output'] for n, ev in evaluations.items()}, names=['model'])
    coverage = pd.concat({n: ev['coverage'] for n, ev in evaluations.items()}, names=['model'])

    if verbose:
        cols = ['n_train'] + [c for c in HEADLINE if c in summary] + [c for c in summary if c.startswith('cov_')]
        print("\n--- Test-set scores ---")
        print(summary[cols].round(4).to_string())
        if len(paired):
            print(f"\n--- Paired differences against the best model by {reference_metric} "
                  f"(negative = better than the best) ---")
            print(paired.drop(columns='fold_win_rate').round(4).to_string(index=False))

    return {'summary': summary, 'per_output': per_output, 'coverage': coverage, 'paired': paired,
            'rows': rows_df, 'evaluations': evaluations}


def _check_trained_models(models, X_test, Y_train):
    """ Warn if the trained models are not comparable (different direction, training
        rows or outputs, or test rows seen in training). """
    import warnings
    if not models:
        raise ValueError("no models given")
    for name, m in models.items():
        if not hasattr(m, 'y_scaler'):
            raise RuntimeError(f"model '{name}' is not trained")
    if len({bool(getattr(m, 'inverse', False)) for m in models.values()}) > 1:
        raise ValueError("forward and inverse models cannot be compared on the same test set")
    if len({tuple(m.output_names) for m in models.values()}) > 1:
        raise ValueError("the models have different outputs")
    sizes = {}
    for name, m in models.items():
        stored = getattr(m, 'samples', None)
        if stored is None:
            continue                       # e.g. loaded from a '.pt' file: nothing to check
        sizes[name] = len(stored)
        if isinstance(stored, pd.DataFrame) and isinstance(X_test, pd.DataFrame):
            overlap = stored.index.intersection(X_test.index)
            if len(overlap):
                warnings.warn(f"'{name}' was trained on {len(overlap)} of the test rows "
                              f"(index labels e.g. {list(overlap[:5])}): its scores are optimistic.")
        if getattr(m, 'train_config', {}).get('refit_full') is False:
            warnings.warn(f"'{name}' was trained with refit_full=False: its final network saw only "
                          f"train_test_ratio of the training rows.")
    if len(set(sizes.values())) > 1:
        warnings.warn(f"The models were trained on different numbers of rows {sizes}; "
                      f"the comparison is not on equal data.")
    if sizes and len(Y_train) not in sizes.values():
        warnings.warn(f"Y_train has {len(Y_train)} rows, the models hold {sizes}: pass the training "
                      f"outputs the models were trained on.")


def _paired_against_best(folds_df, rows_df, reference_metric, n_boot, seed):
    out = []
    for frac, rows in rows_df.groupby('train_fraction'):
        # average over the seeds, then one score per (model, test row)
        per_row = rows.groupby(['model', 'row'])[list(ROW_METRICS)].mean()
        ref = per_row[reference_metric].groupby('model').mean()
        best = ref.idxmin()
        runs = folds_df[folds_df.train_fraction == frac].set_index(['fold', 'seed', 'model'])[reference_metric]
        runs = runs.unstack('model')
        for model in ref.index:
            if model == best:
                continue
            fold_wins = float((runs[model] < runs[best]).mean())
            for metric in ROW_METRICS:
                a, b = per_row.loc[model, metric], per_row.loc[best, metric]
                a, b = a.align(b, join='inner')
                if a.notna().sum() == 0 or b.notna().sum() == 0:
                    continue                    # e.g. NLL of a model without a density
                res = paired_comparison(a.to_numpy(), b.to_numpy(), n_boot=n_boot, seed=seed)
                out.append(dict(train_fraction=frac, model=model, vs=best, metric=metric, **res,
                                fold_win_rate=fold_wins if metric == reference_metric else np.nan))
    return pd.DataFrame(out)
