Probabilistic models
====================

Probabilistic models represent conditional output distributions rather than a
single point prediction. They expose an ``inference`` interface for sampling
outputs conditioned on input features and share a common base class.

.. rubric:: Models

* :class:`~digital_twinning.probabilistic_models.ProbabilisticModel` defines
  the shared probabilistic-model contract.
* :class:`~digital_twinning.probabilistic_models.MDN` models a conditional
  distribution with a mixture density network.
* :class:`~digital_twinning.probabilistic_models.CRPS` trains a probabilistic
  neural model using the Continuous Ranked Probability Score.
* :class:`~digital_twinning.probabilistic_models.TabPFN` provides tabular prior
  function networks for probabilistic regression.
* :class:`~digital_twinning.probabilistic_models.MarginalCopulaModel` combines
  marginal distributions with a Gaussian copula for flexible multivariate modeling.

.. rubric:: Choosing a model

Use ``MDN`` when a mixture representation of the conditional distribution is
appropriate. Use ``CRPS`` when training with the Continuous Ranked Probability
Score is preferred. Use ``TabPFN`` for tabular data or ``MarginalCopulaModel``
for copula-based approaches. The model pages document constructors, training
options, and inference methods.

.. rubric:: Evaluation and comparison

* :func:`~digital_twinning.probabilistic_models.evaluate_samples` -- compute
  MAE, RMSE, CRPS, NLL, coverage, and MPIW from predictive samples
* :func:`~digital_twinning.probabilistic_models.compare_models` -- evaluate
  multiple models on shared datasets
* :mod:`~digital_twinning.probabilistic_models.metrics` -- strictly proper
  scoring rules and calibration metrics
* :mod:`~digital_twinning.probabilistic_models.sample_metrics` -- metrics
  computed from samples for all model types

.. toctree::
   :caption: Probabilistic models
   :maxdepth: 1

   digital_twinning.probabilistic_models.probabilistic_model
   digital_twinning.probabilistic_models.mdn_model
   digital_twinning.probabilistic_models.crps_model
   digital_twinning.probabilistic_models.tabpfn_model
   digital_twinning.probabilistic_models.marginal_copula_model
   digital_twinning.probabilistic_models.metrics
   digital_twinning.probabilistic_models.sample_metrics
   digital_twinning.probabilistic_models.model_comparison
   digital_twinning.probabilistic_models.plotting_functions
