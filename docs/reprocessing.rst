Reprocessing an incident grid
=============================

Syncretize uses Cloudy to add gas reprocessing to an incident grid. The core
workflow has three stages:

1. Expand incident and photoionisation axes into Cloudy input files.
2. Run Cloudy for every point in that Cartesian product.
3. Collect outputs into a new Synthesizer grid.

Cloudy 23 is the recommended path. The regular collector is not currently
complete for Cloudy 17 or 25.

Prerequisites
-------------

The incident grid must contain:

* ``spectra/incident`` and ``spectra/wavelength``;
* ordered axes and axis metadata;
* ``log10_specific_ionising_luminosity/HI``.

Included incident-model conversions normally calculate the ionising
luminosity. For a custom grid, call ``grid.add_specific_ionising_lum()`` after
writing the incident spectrum.

You also need a compiled Cloudy installation. Commands below should run from
``src/syncretize/cloudy`` because the current scripts resolve parameter
files, line lists, and helper scripts relative to that directory.

``--cloudy-executable-path`` is the directory containing version directories,
not the executable itself. For ``cloudy_version: c23.01`` the runner expects:

.. code-block:: text

   <cloudy-executable-path>/c23.01/source/cloudy.exe

Check that exact path before generating jobs.

Parameter files and added axes
------------------------------

The base YAML file defines Cloudy version, abundances, geometry, density,
ionisation parameter treatment, stopping conditions, and outputs. A second
file can override or extend it through ``--cloudy-paramfile-extra``.

A numeric list in the YAML becomes a grid axis. Nested lists become dotted
axis names, such as ``abundance_scalings.nitrogen_to_oxygen``. Scalars remain
fixed metadata under ``CloudyParams``. Syncretize takes the Cartesian product
of every incident and photoionisation axis.

This means reprocessing remains N-dimensional. For an incident grid with
shape ``(n_age, n_metallicity, n_imf)`` and Cloudy axes containing density and
ionisation parameter, the output shape is:

.. code-block:: text

   (n_age, n_metallicity, n_imf, n_density, n_ionisation_parameter)

The file format supports arbitrary added axes. The current collector also
requires each new photoionisation axis to have a plural name and unit mapping
in ``create_synthesizer_grid.py``. Add those mappings when introducing a new
parameter name.

The standard ``c23.01-sps`` file uses reference-ionisation mode and assumes
incident ``ages`` and ``metallicities`` axes. Every additional incident axis
needs a fixed ``reference_<axis-name>`` parameter; ages and metallicities use
the existing ``reference_age`` and ``reference_metallicity`` names. The regular
input-building script also currently expects a metallicity axis. Non-SPS
incident grids need a compatible parameter file and may require adapting this
mapping.

Use extensionless parameter names on the command line, for example
``c23.01-sps`` rather than ``c23.01-sps.yaml``. This keeps generated and
collected grid names consistent.

1. Generate Cloudy inputs
-------------------------

From ``src/syncretize/cloudy`` run:

.. code-block:: console

   python create_cloudy_input_grid.py \
       --incident-grid my-incident-grid \
       --grid-dir /path/to/grids \
       --cloudy-output-dir /path/to/cloudy-output \
       --cloudy-paramfile c23.01-sps \
       --cloudy-executable-path /path/to/cloudy

The output grid name is based on the incident grid and parameter files. The
Cloudy work directory contains copied configuration, global grid parameters,
and one directory per incident-grid point. Each incident directory contains
the source spectrum and one Cloudy input per photoionisation-grid point.

Each source spectrum is first resampled with spectres onto Cloudy's own
wavelengths, at the run's ``resolution``, which are found by running Cloudy
once for a single zone (``lams.cont`` in the work directory).
Cloudy samples a tabulated spectrum only at its cell centres, so a spectrum
spikier than the mesh would otherwise lose up to a few per cent of its
ionising photons.

Cloudy's grain opacities are compiled for one continuum resolution, so a run
at a ``resolution`` other than 1 needs a Cloudy whose grains were compiled at
it (``set continuum resolution`` followed by ``compile grains`` in its data
directory). The inputs aren't written otherwise. Running Cloudy finer than
the default resolves narrow features in the source spectrum, such as the
stellar Lyman absorption lines that pump the hydrogen lines in older
populations. To keep the grid at the standard wavelengths, set
``output_resolution`` (e.g. 1): Cloudy's wavelengths at that resolution are
saved in ``output_lams`` in the work directory, and each model's spectra are
resampled onto them with spectres when the grid is assembled. The lines
aren't affected.

Pass ``--machine artemis`` to generate a Slurm array script. By default each
task handles one incident-grid point and all its photoionisation points. This
usually balances repeated spectrum setup against scheduler overhead. Create an
``output`` directory before submitting because generated Slurm logs use it.

2. Run Cloudy
-------------

Run one incident point and all associated photoionisation models:

.. code-block:: console

   python run_cloudy.py \
       --grid-name my-incident-grid_cloudy-c23.01-sps \
       --cloudy-output-dir /path/to/cloudy-output \
       --cloudy-executable-path /path/to/cloudy \
       --incident-index 0

Selection behavior is:

.. list-table::
   :header-rows: 1

   * - Arguments
     - Work performed
   * - Both indices
     - One incident/photoionisation pair.
   * - Incident index only
     - Every photoionisation point for one incident point; recommended.
   * - Photoionisation index only
     - Every incident point for one photoionisation point.
   * - No indices
     - Entire grid serially; suitable only for small tests.
   * - ``--list-file``
     - Explicit pairs, normally generated when retrying failures.

``run_cloudy.py`` does not stop on a non-zero Cloudy exit status. Inspect job
logs before collection. A model with no ``.out`` file (one that never ran) is
recorded as a failure.

3. Assemble the final grid
--------------------------

After all jobs finish:

.. code-block:: console

   python create_synthesizer_grid.py \
       --incident-grid my-incident-grid \
       --grid-dir /path/to/grids \
       --cloudy-output-dir /path/to/cloudy-output \
       --cloudy-paramfile c23.01-sps \
       --include-spectra

Use ``--include-spectra`` for a complete current-format grid. Without it, the
collector omits continuum datasets required by current Synthesizer line
loading.

The final HDF5 file contains:

* original incident axes followed by photoionisation axes;
* original ``Model`` metadata and fixed ``CloudyParams``;
* incident, transmitted, nebular, and line spectra;
* line IDs, wavelengths, luminosities, and continua;
* expanded ionising-luminosity arrays;
* an axis-shaped ``failures`` mask, with ``quality``, ``interpolated`` and
  ``below_threshold`` alongside it (see Failures).

Cloudy spectra and lines are normalised to the incident grid's HI ionising
photon luminosity.

Failures
--------

The collector treats a model as successful when Cloudy finished its
calculation (its ``.out`` file ends with ``Cloudy ends: ...``) and wrote its
line (and, for open geometries with spectra, ``.refl``) files, each at least
100 bytes. Failed models are marked ``1`` in the ``failures`` dataset and
their cells are NaN. Failed index pairs are also written to a ``.failures``
file for resubmission, including models missing ``.out``.

A failed model is filled rather than left NaN when the Cloudy output
directory holds a run standing in for it: the first run that didn't crash
in ``remedies.json`` (the model run again with a numerical remedy, such as
``grain_qheat: false``), or, from ``perturb.json``, runs perturbed either
side of it along a parameter, which it is interpolated between.

The ``quality`` dataset records how each point was made, as bits: 1 Cloudy
warned, 2 Cloudy stopped for an unintended reason (e.g. the zone limit), 4
made from a remedied run, 8 interpolated, 16 failed (NaN). 0 is a clean run.
``interpolated`` marks the interpolated points on their own.

Incident points whose log10 specific ionising luminosity of HI is below the
Cloudy config's ``ionising_luminosity_threshold`` aren't run through Cloudy.
Their incident light is transmitted as it is, with no nebular emission or
lines, and ``below_threshold`` marks them.

Do not publish a grid without checking this mask. A completed HDF5 write does
not mean every Cloudy model succeeded.

4. Validate the reprocessed grid
---------------------------------

Check the failure mask, load spectra and lines through Synthesizer, then run
the catalogue checker:

.. code-block:: python

   import h5py
   from synthesizer.grid import Grid

   path = "/path/to/grids/my-incident-grid_cloudy-c23.01-sps.hdf5"
   with h5py.File(path) as hdf:
       assert not hdf["failures"][...].any()

   grid = Grid(
       "my-incident-grid_cloudy-c23.01-sps",
       grid_dir="/path/to/grids",
   )
   print(grid.axes)
   print(grid.available_spectra)

.. code-block:: console

   syndex-check \
       /path/to/grids/my-incident-grid_cloudy-c23.01-sps.hdf5

Specialised paths
-----------------

``create_cloudy_input_sobol.py`` samples incident and photoionisation
parameters jointly for emulator or training-data generation. Its intermediate
and collected HDF5 files are not standard Synthesizer grids.
