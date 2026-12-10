Predictive Models Utilities
==========================

Utility functions for predictive models, including data scaling, transformation,
and feature extraction from modal-analysis data.

Scaling and transformation
~~~~~~~~~~~~~~~~~~~~~~~~~~

* :func:`get_scaler` -- create a scaler object for data normalization
* :func:`identity_func` -- identity transformation (no scaling)
* :func:`identity_inverse_func` -- inverse identity transformation

Feature extraction
~~~~~~~~~~~~~~~~~~

* :func:`FREQ_RE` -- regex pattern for frequency features
* :func:`EIGVEC_RE` -- regex pattern for eigenvector (mode shape) features

.. currentmodule:: digital_twinning.predictive_models.utils

.. autofunction:: get_scaler

.. autofunction:: identity_func

.. autofunction:: identity_inverse_func
