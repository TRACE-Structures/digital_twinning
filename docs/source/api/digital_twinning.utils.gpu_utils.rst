GPU Utilities
=============

Device management and GPU memory configuration utilities for PyTorch models.

Device resolution
~~~~~~~~~~~~~~~~~

* :func:`resolve_device` -- check a device string and configure CUDA if needed

GPU memory management
~~~~~~~~~~~~~~~~~~~~~

* :func:`set_gpu_memory_fraction` -- limit GPU memory usage by this process
* Context managers for temporary device or memory configuration

.. currentmodule:: digital_twinning.utils.gpu_utils

.. autofunction:: resolve_device
