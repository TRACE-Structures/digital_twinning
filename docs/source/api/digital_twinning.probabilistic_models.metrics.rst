Probabilistic Metrics
====================

Strictly proper scoring rules and calibration metrics for evaluating
probabilistic models. These are model-independent functions that work with
any probabilistic predictions expressed as Gaussian mixtures, samples, or
quantiles.

Scoring rules
~~~~~~~~~~~~~

* :func:`crps_gaussian_mixture` -- exact CRPS for 1-D Gaussian mixtures (MDN)
* :func:`crps_samples` -- unbiased CRPS from samples
* :func:`crps_quantiles` -- CRPS from a quantile grid (TabPFN bar distribution)
* :func:`crps_climatology` -- CRPS reference score for the training distribution
* :func:`energy_score` -- multivariate CRPS from samples
* :func:`variogram_score` -- multivariate score sensitive to dependence structure
* :func:`gaussian_copula_logpdf` -- log PDF of a Gaussian copula

Calibration and coverage
~~~~~~~~~~~~~~~~~~~~~~~~

* :func:`pit_from_samples` -- probability integral transform from samples
* :func:`coverage_from_pit` -- coverage probability at a given level
* :func:`clopper_pearson` -- Clopper-Pearson confidence interval for coverage

.. currentmodule:: digital_twinning.probabilistic_models.metrics

.. autofunction:: crps_gaussian_mixture

.. autofunction:: crps_samples

.. autofunction:: crps_quantiles

.. autofunction:: crps_climatology

.. autofunction:: energy_score

.. autofunction:: variogram_score

.. autofunction:: pit_from_samples

.. autofunction:: coverage_from_pit

.. autofunction:: clopper_pearson

.. autofunction:: gaussian_copula_logpdf

.. autofunction:: paired_comparison
