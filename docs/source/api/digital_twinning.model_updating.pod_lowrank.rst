POD Low-Rank
===========

Proper Orthogonal Decomposition (POD) representation of model outputs for
efficient Bayesian model updating. Implements dimensionality reduction via
Karhunen-Loève expansion as described in Stanić et al. (2026).

The POD approach reduces the dimensionality of the measurement space by
projecting measurements onto a low-dimensional subspace defined by the
dominant modes of output variance.

.. currentmodule:: digital_twinning.model_updating.PODLowRank

.. autoclass:: PODLowRank
   :members:
   :show-inheritance:
   :special-members: __init__

.. autoclass:: BlockPOD
   :members:
   :show-inheritance:
   :special-members: __init__

.. autoclass:: ReducedGaussianLikelihood
   :members:
   :show-inheritance:
   :special-members: __init__
