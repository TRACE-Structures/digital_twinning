Simulation HDF5 Storage
======================

Storage and retrieval of modal-analysis simulation results in HDF5 format with
input variables described by ``uncertain_variables.VariableSet`` objects.

The HDF5 file format organizes simulation results hierarchically with:

* Node information (coordinates and IDs)
* Simulation metadata (input variables, status)
* Modal results (frequencies and mode shapes)

Workflow
~~~~~~~~

#. Create a simulation file with ``create_simulation_file()``
#. Query pending simulations with ``pending_simulations()``
#. Write results with ``write_simulation_result()``
#. Read results with ``read_simulation_file()``
#. Import existing data with ``dataframes_to_hdf5()``

.. currentmodule:: digital_twinning.utils.simulation_hdf5

.. autofunction:: create_simulation_file

.. autofunction:: pending_simulations

.. autofunction:: write_simulation_result

.. autofunction:: mark_failed

.. autofunction:: read_simulation_file

.. autofunction:: read_variable_set

.. autofunction:: dataframes_to_hdf5
