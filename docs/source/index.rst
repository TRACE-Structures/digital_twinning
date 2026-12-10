.. image:: https://raw.githubusercontent.com/TRACE-Structures/digital_twinning/main/docs/digital_twinning_logo.png
   :alt: Digital Twinning
   :align: center
   :width: 60%

Digital Twinning
================

.. |doi| image:: https://img.shields.io/badge/DOI-10.5281%2Fzenodo.17990407-blue
   :target: https://doi.org/10.5281/zenodo.17990407
   :alt: DOI

.. |readthedocs| image:: https://img.shields.io/readthedocs/digital-twinning?style=flat&logo=readthedocs
   :target: https://digital-twinning.readthedocs.io/en/latest/
   :alt: Read the Docs

.. |pypi| image:: https://img.shields.io/pypi/v/digital-twinning?style=flat
   :target: https://pypi.org/project/digital-twinning/
   :alt: PyPI version

|doi| |readthedocs| |pypi|

A Python package for surrogate modeling, probabilistic prediction, and Bayesian model updating in digital twins of civil structures. It is built for structural health monitoring (SHM).

- Websites: `BUILDCHAIN <https://buildchain.ilab.sztaki.hu/>`__, `PRODIGI <https://prodigi.ilab.sztaki.hu/>`__
- Source code: `TRACE-Structures/digital_twinning <https://github.com/TRACE-Structures/digital_twinning>`__
- Documentation: `Read the Docs <https://digital-twinning.readthedocs.io/en/latest/>`__
- Bug reports: `GitHub Issues <https://github.com/TRACE-Structures/digital_twinning/issues>`__

Overview
--------

``digital_twinning`` brings together the main steps of a digital-twin workflow:

1. **Surrogate modeling.** Train fast predictive models on finite-element simulations or measurements. The models map uncertain model parameters to quantities of interest (QoIs) such as natural frequencies and mode shapes.
2. **Probabilistic modeling.** Learn full conditional distributions instead of point predictions. For example, you can predict how modal properties vary with temperature and humidity, or solve one-to-many inverse problems.
3. **Bayesian model updating.** Calibrate the uncertain parameters of one or more models against measured data with MCMC sampling. The result is a set of posterior samples, summaries, and MAP estimates.
4. **Environmental effect removal.** Map monitored outputs to a reference environmental condition. Changes that remain after this mapping can then be flagged as possible damage.

The predictive-model workflows take inputs and outputs as ``pandas.DataFrame`` objects. Uncertain model parameters, and their prior distributions, are described with ``VariableSet`` objects from the `uncertain_variables <https://github.com/TRACE-Structures/uncertain_variables/>`__ package.

.. code-block:: python

   import digital_twinning as dt

All public classes and functions are available directly from the top-level ``dt`` namespace.

Features
--------

Predictive (surrogate) models — ``digital_twinning.predictive_models``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Model
     - Description
   * - ``DNN``
     - Feed-forward neural network regression (PyTorch). Hidden layers, activations and dropout are configurable. Supports optional k-fold cross-validation and CPU/GPU training.
   * - ``GBT``
     - Gradient-boosted tree regression with XGBoost.
   * - ``LinReg``
     - Linear regression baseline.
   * - ``gPCE``
     - Generalized Polynomial Chaos Expansion through `gPCE_model <https://github.com/TRACE-Structures/gPCE_model/>`__. Sobol sensitivity indices are computed analytically.
   * - ``MOSAIC``
     - Surrogate for modal properties (frequencies and mode shapes) through `mosaictools <https://github.com/blazkurent/mosaictools>`__. It uses mode-shape-adapted cutting of the input-parameter domain. Includes modal validation (frequency errors and MAC) and plots of how the variable space was explored.

All predictive models inherit from the common ``PredictiveModel`` base class, which provides:

- a shared ``train`` / ``train_and_validate`` / ``predict`` interface with train–test splitting and k-fold cross-validation,
- evaluation metrics and ``score``,
- global sensitivity analysis with Sobol indices (``get_sobol_sensitivity``, ``plot_sobol_sensitivity``),
- SHAP explanations (waterfall and beeswarm plots), implemented per model class,
- saving and loading models (``save_model``, ``load_model``),
- JSON-LD export of model metadata (``to_jsonld``) for the ``DNN``, ``LinReg``, and ``gPCE`` models.

Probabilistic models — ``digital_twinning.probabilistic_models``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Model
     - Description
   * - ``MDN``
     - Mixture density network. Predicts a Gaussian mixture with a Cholesky-parametrized covariance, so the conditional density is explicit.
   * - ``CRPS``
     - Implicit generative network. Noise is injected into the network, which is trained with the sample-based CRPS / energy score (via `torchnaut <https://github.com/proto-n/torch-naut>`__). It learns to sample from arbitrary (also skewed or multi-modal) distributions without assuming a parametric form.
   * - ``TabPFN``
     - Uses `TabPFN <https://github.com/PriorLabs/TabPFN>`__ (v2) regressors, one per output, for in-context prediction of each conditional marginal distribution. The outputs are coupled with a Gaussian copula (``MarginalCopulaModel``).

All probabilistic models inherit from ``ProbabilisticModel``. They can work in **forward mode** (parameters → QoIs) or **inverse mode** (QoIs → parameters, ``inverse=True``), and they offer:

- ``inference`` / ``sample`` to draw from the conditional distribution, and ``predict`` / ``predict_mean_and_var`` for point and moment estimates,
- MAP estimation and posterior plots,
- mapping of outputs to a reference condition (``map_to_reference``) for removing environmental effects,
- probabilistic evaluation with MAE, RMSE, CRPS, NLL, energy and variogram scores, PIT-based coverage, and interval width (MPIW). ``compare_models`` compares several models on several data splits in one table.
- CPU/GPU execution with optional GPU-memory limits, and saving and loading models.

Bayesian model updating — ``digital_twinning.model_updating``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- ``DigitalTwin`` updates a single predictive model against measured QoIs with affine-invariant ensemble MCMC (`emcee <https://emcee.readthedocs.io/>`__). It returns posterior samples, posterior mean and variance, and MAP estimates (with optional multi-start refinement). It also provides pair plots of the MCMC results (``plot_MCMC``) and animations of the walkers' random walk (``animate_MCMC``).
- ``JointManager`` updates several models jointly when they share one or more parameters (for example, the same material in two buildings). It gives posterior samples, MAP estimates, and means and variances per model, and plots the multi-model results.
- ``PODLowRank``, ``BlockPOD``, ``ReducedGaussianLikelihood`` provide a low-rank update with proper orthogonal decomposition (POD). High-dimensional outputs, such as mode shapes at many sensors, are projected onto a few POD modes, and the likelihood is evaluated in that reduced space. This follows Stanić et al., *Int. J. Numer. Methods Eng.* 127 (2026) e70282.

Data and visualization utilities — ``digital_twinning.utils``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Modal and weather data:** read UNV files (``df_from_unv``), preprocess weather data, merge monitoring and weather data, align (flip) mode-shape signs, and select and filter modes and columns. Mode shapes can be exported back to UNV (``json2unv``).
- **Simulation storage (HDF5):** store modal-analysis results one simulation at a time, together with the input ``VariableSet``. Simulations can be resumed after failures (``create_simulation_file``, ``write_simulation_result``, ``pending_simulations``, ``read_simulation_file``, ``dataframes_to_hdf5``).
- **Environmental effect removal:** reference mapping for mixture and sample-based models, outlier alerts, classification of monitoring states (``classify_states``), and time-series plots of the remaining effects.
- **Plotting:** correlation and scatter plots, mode-shape plots (in the complex plane and in 3D), sensitivity plots, and MCMC plots.
- **GPU helpers:** device selection and GPU-memory release.

Installation
------------

Install the published package from PyPI:

.. code-block:: bash

   pip install digital-twinning

The dependencies are installed automatically. They include PyTorch, ``torchnaut``, ``tabpfn``, scikit-learn, XGBoost, ``emcee``, ``SALib``, ``shap``, ``h5py``, ``pyuff``, ``gPCE-model``, ``mosaictools``, and ``uncertain-variables``.

To install the latest development version from source:

.. code-block:: bash

   git clone https://github.com/TRACE-Structures/digital_twinning.git
   cd digital_twinning
   pip install .

Source layout
-------------

.. code-block:: text

   src/                         # installed as the digital_twinning package
   ├── predictive_models/       # PredictiveModel, DNN, GBT, LinReg, gPCE, MOSAIC
   ├── probabilistic_models/    # ProbabilisticModel, MDN, CRPS, TabPFN, metrics, model comparison
   ├── model_updating/          # DigitalTwin, JointManager, POD low-rank update, MCMC plots and animation
   └── utils/                   # data preprocessing, HDF5 storage, effect removal, plotting, GPU helpers
   demo/
   ├── notebooks/               # example Jupyter notebooks
   └── data/                    # datasets and pre-trained models used by the notebooks
   docs/                        # Sphinx documentation (Read the Docs)

Examples
--------

The `demo/notebooks <https://github.com/TRACE-Structures/digital_twinning/tree/main/demo/notebooks>`__ folder contains example notebooks. Each one has an *Open in Colab* badge.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Notebook
     - Topic
   * - ``data_driven_toy_sine.ipynb``
     - Surrogate models (gPCE, DNN, GBT, LinReg) of a noisy sine function
   * - ``data_driven_granada_hospital.ipynb``
     - Data-driven SHM of the Hospital Real in Granada: modal properties as functions of temperature and humidity
   * - ``hybrid_toy_example.ipynb``
     - Bayesian updating of the mass and stiffness of a spring–mass system
   * - ``hybrid_pilot_Yoker_example.ipynb``
     - Bayesian updating of a seven-storey CLT building (Yoker, Glasgow)
   * - ``hybrid_pilot_Palisaden_example.ipynb``
     - Bayesian updating of an eight-storey CLT building (Palisaden)
   * - ``multimodel_toy_example.ipynb``
     - Joint update of two spring–mass systems with shared parameters
   * - ``multimodel_pilot_example.ipynb``
     - Joint update of the Yoker and Palisaden buildings
   * - ``MOSAIC_toy_model_2_variables.ipynb``, ``MOSAIC_toy_model_6_variables.ipynb``
     - MOSAIC surrogates of modal properties and model updating
   * - ``spring_inverse_models.ipynb``
     - Inverse inference with MDN, CRPS, and TabPFN on a one-to-many problem
   * - ``toy1_nonlinear_frequencies.ipynb``
     - Removing the effect of temperature from natural frequencies and detecting damage

Authors and acknowledgment
--------------------------

Developed by András Urbanics, Áron Friedman, Bence Popovics, Emese Vastag, and Noémi Friedman in the TRACE-Structures group at HUN-REN SZTAKI.

Some models in this package implement methods from the following publications. If you use them, please cite the original papers:

- **MOSAIC** — B. Kurent, B. Popovics, B. Brank, N. Friedman: *A novel approach to surrogate modelling of modal properties: Mode-shape-adapted input parameter domain cutting.* Mechanical Systems and Signal Processing 240 (2025) 113381. `doi:10.1016/j.ymssp.2025.113381 <https://doi.org/10.1016/j.ymssp.2025.113381>`__
- **CRPS** — D. M. Kelen, Á. Jung, P. Kersch, A. A. Benczúr: *Distribution-Free Data Uncertainty for Neural Network Regression.* International Conference on Learning Representations (ICLR), 2025. `OpenReview <https://openreview.net/forum?id=pDDODPtpx9>`__

Funding
~~~~~~~

Development up to and including v1.0.0 was funded by the European Commission through the Horizon Europe Innovation Action `BUILDCHAIN <https://buildchain-project.eu/>`__ (grant agreement No. 101092052).

Later versions were developed within the `PRODIGI <https://prodigi.ilab.sztaki.hu/>`__ project (*AI-assisted Probabilistic Digital Twins for Reliable and Transferable Infrastructure Monitoring*). PRODIGI is part of the dtec.bw project *Digitisation of infrastructure structures for structural monitoring: Structural Health Monitoring* (SHM). The SHM project is funded by the Centre for Digitalisation and Technology Research of the Bundeswehr Universities (dtec.bw), which is financed by the European Union – NextGenerationEU.

License
-------

This project is licensed under the GNU General Public License v3.0. See the `LICENSE <https://github.com/TRACE-Structures/digital_twinning/blob/main/LICENSE>`__ file for details.

Related projects
----------------

- `uncertain_variables <https://github.com/TRACE-Structures/uncertain_variables/>`__ — management of probabilistic variables.
- `gPCE_model <https://github.com/TRACE-Structures/gPCE_model/>`__ — generalized Polynomial Chaos Expansion.
- `mosaictools <https://github.com/blazkurent/mosaictools>`__ — a Python toolkit for surrogate modeling of modal properties with the MOSAIC method.
- `torch-naut <https://github.com/proto-n/torch-naut>`__ — PyTorch tools for distribution-free uncertainty with CRPS-based losses.

Support
-------

For bug reports and questions, use the `project issue tracker <https://github.com/TRACE-Structures/digital_twinning/issues>`__.


.. toctree::
   :caption: Digital Twinning
   :hidden:
   :maxdepth: 2

   api/digital_twinning.predictive_models
   api/digital_twinning.probabilistic_models
   api/digital_twinning.model_updating
   api/digital_twinning.utils
