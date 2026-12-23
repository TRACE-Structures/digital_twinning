Reference Mapping
=================

Mapping measured outputs to a reference condition by removing environmental
effects. This module implements transformation of measurements to a standard
operating point using inverse probability integral transforms.

The mapping transforms a measured output at observed environmental conditions
to the equivalent value at reference conditions:

    f_ref = F^{-1}( F(f_obs | x_obs) | x_ref )

This exact transformation preserves percentiles and works in model-independent
space far in the tails without clipping.

Approaches
~~~~~~~~~~

* **Mixture density networks** -- exact Rosenblatt transform (Algorithm 1)
* **Sample-based models** -- empirical marginals and Gaussian copula

.. currentmodule:: digital_twinning.utils.reference_mapping

.. autofunction:: mixture_rosenblatt_map

.. autofunction:: sorted_samples_and_copula

.. autofunction:: empirical_score

.. autofunction:: empirical_quantile_from_score

.. autofunction:: reference_scores
