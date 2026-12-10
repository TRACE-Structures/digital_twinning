Model Comparison
===============

Utilities for comparing multiple probabilistic models on shared datasets.
These functions evaluate all model types using consistent metrics and provide
formatted comparison tables.

Evaluation functions
~~~~~~~~~~~~~~~~~~~~

* :func:`evaluate_samples` -- compute MAE, RMSE, CRPS, NLL, coverage, and MPIW
* :func:`compare_models` -- evaluate multiple models on multiple data splits
* :func:`style_metrics` -- format a comparison table for display
* :func:`evaluate_probabilistic` -- proper scores using exact quantities where available

.. currentmodule:: digital_twinning.probabilistic_models.model_comparison

.. autofunction:: evaluate_samples

.. autofunction:: compare_models

.. autofunction:: style_metrics

.. autofunction:: evaluate_probabilistic
