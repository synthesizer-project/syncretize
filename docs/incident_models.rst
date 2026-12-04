Included model conversions
==========================

These scripts convert model-specific data into the common :doc:`grid_format`.
Each model has its own directory, with its generator and any model-specific
configuration files together. All write into ``--grid-dir``. File-backed
conversions also need ``--input-dir`` even though the shared command-line
parser marks it as optional.

Every script takes a YAML config file (``--config-file``) describing the one
grid it makes. ``parameter_files/`` at the repository root, laid out like
``src/syncretize``, holds a commented template for each script (named after
it, e.g. ``generate_incident_grid_template.yaml``) and example configs, and
:doc:`parameter_files` describes the format. The file is stored in the grid's
``ParameterFile`` group, so every grid records how it was made.

SPS models
----------

.. list-table::
   :header-rows: 1
   :widths: 16 18 21 18 27

   * - Model
     - Script
     - Axes
     - Source requirement
     - Status and special information
   * - FSPS
     - ``fsps/generate_incident_grid.py``
     - Ages, metallicities
     - Working python-FSPS/FSPS installation
     - Ready. Default BPL IMF; optional Chabrier and IMF variants.
   * - FSPS variable IMF
     - ``fsps/generate_incident_grid_variable_imf.py``
     - Ages, metallicities, optional IMF parameter
     - Working python-FSPS/FSPS installation
     - Ready. YAML defines one optional IMF axis.
   * - BPASS 2.2.1
     - ``bpass/generate_incident_grid_2_2_1.py``
     - Ages, metallicities
     - Manual BPASS download
     - Ready with data. Binary/single-star variants and multiple IMFs.
   * - BPASS 2.3
     - ``bpass/generate_incident_grid_2_3.py``
     - Ages, metallicities, alpha enhancement
     - Manual BPASS download
     - Ready with data. One alpha enhancement, or alpha enhancement as an axis.
   * - BC03
     - ``bc03/generate_incident_grid.py``
     - Ages, metallicities
     - Download supported
     - Ready. Padova 2000, Chabrier IMF.
   * - BC03 2016
     - ``bc03/generate_incident_grid_2016.py``
     - Ages, metallicities
     - Download plus Fortran compiler
     - Setup required. Nine atmosphere/IMF combinations.
   * - Maraston 2005
     - ``maraston/generate_incident_grid_2005.py``
     - Ages, metallicities
     - Manual source data
     - Manual setup. Original download URL is unavailable.
   * - Maraston 2011
     - ``maraston/generate_incident_grid_2011.py``
     - Ages, metallicities
     - Manual source data
     - Manual setup. Several libraries/IMFs; solar metallicity only.
   * - Maraston 2013
     - ``maraston/generate_incident_grid_2013.py``
     - Ages, metallicities
     - Manual source data
     - Manual setup.
   * - Maraston 2024
     - ``maraston/generate_incident_grid_2024.py``
     - Ages, metallicities
     - Data obtained from model authors
     - Manual setup. Rotation, temperature-correction, and IMF variants.
   * - Yggdrasil Pop III
     - ``yggdrasil/generate_incident_grid.py``
     - Ages, metallicities
     - Download supported
     - Caveats. Includes model-provided nebular products; incident products are best
       for consistent reprocessing.

FSPS
^^^^

Generate the default FSPS grid and optional variants:

.. code-block:: console

   python src/syncretize/incident/sps/fsps/generate_incident_grid.py \
       --grid-dir grids \
       --config-file parameter_files/incident/sps/fsps/generate_incident_grid_template.yaml

The result depends on the libraries compiled into the local FSPS installation.
The grid records them in its ``fsps_libraries`` model attribute. The
``Model`` section of the config must list them as ``libraries``, in
isochrone, spectra, dust order, and give the FSPS version as
``sps_version``; the script stops if FSPS was built differently. Trailing
libraries may be left out and are then not checked: ``[mist, c3k_lr]``
accepts any dust library, while ``[mist, c3k_lr, dl07]`` checks all three.
``src/syncretize/incident/sps/fsps/README.md`` describes how to build each
FSPS version with chosen libraries.

The variable-IMF conversion adds one slope or outer mass boundary as a genuine
grid axis:

.. code-block:: console

   python src/syncretize/incident/sps/fsps/generate_incident_grid_variable_imf.py \
       --grid-dir grids \
       --config-file \
       parameter_files/incident/sps/fsps/variable_high_mass_slope.yaml

The provided configurations demonstrate explicit axis values and generated
ranges. The current FSPS implementation supports one variable IMF parameter at
a time and keeps internal mass breaks fixed at 0.5 and 1.0 solar masses.

BPASS
^^^^^

Place downloaded BPASS data beneath ``<input-dir>/bpass/``. Generate a
supported BPASS 2.2.1 IMF variant with:

.. code-block:: console

   python src/syncretize/incident/sps/bpass/generate_incident_grid_2_2_1.py \
       --input-dir model-data \
       --grid-dir grids \
       --config-file parameter_files/incident/sps/bpass/generate_incident_grid_2_2_1_template.yaml

BPASS 2.3 adds alpha enhancement as a third axis in its combined grid. Give
``alpha_enhancement`` in the config file's ``Constants`` for a grid at one
value, or in its ``Axes`` for the combined grid.

Both BPASS scripts take ``--download`` to fetch the tables the config
needs from the BPASS release on SharePoint.

BC03 and Maraston
^^^^^^^^^^^^^^^^^

``bc03/generate_incident_grid.py --download`` retrieves the original BC03 data. The 2016
conversion also compiles a Fortran binary reader and therefore needs ``make``
and a Fortran compiler.

Maraston source URLs used by older scripts are no longer available. Supply
source files through ``--input-dir``.

Other file-backed SPS conversions follow this command shape:

.. code-block:: console

   python src/syncretize/incident/sps/<model>/generate_incident_grid*.py \
       --input-dir model-data \
       --grid-dir grids \
       --config-file parameter_files/incident/sps/<model>/generate_incident_grid*_template.yaml

Add ``--download`` only for BC03, BC03 2016, BPASS or Yggdrasil. Other scripts need
manually obtained files in the model-specific directory beneath
``--input-dir``.

Every SPS script computes its grid point by point, and ``--num-procs N``
computes the points in ``N`` processes (default 1).

Black-hole and AGN models
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 18 20 21 19 22

   * - Model
     - Script
     - Axes
     - Requirement
     - Status and special information
   * - Broken power law
     - ``broken_power_law/generate_incident_grid.py``
     - Three spectral slopes
     - Included YAML configuration
     - Limited. Supplied Feltre configuration works; multiple values on its
       second or third slope do not.
   * - RELAGN
     - ``relagn/generate_incident_grid.py``
     - Mass, accretion rate, spin/efficiency, optional inclination
     - RELAGN and XSPEC
     - External setup. Parallel generation through ``--num-procs``.
   * - RELQSO
     - ``relqso/generate_incident_grid.py``
     - Mass, accretion rate, spin, optional inclination
     - RELAGN and XSPEC
     - External setup. Simplified relativistic model.
   * - QSOSED
     - ``qsosed/generate_incident_grid.py``
     - Mass, accretion rate, optional inclination
     - RELAGN and XSPEC
     - External setup. Isotropic configs require NumPy 2.
   * - cloudy AGN
     - ``cloudy_agn/generate_incident_grid.py``
     - Blue bump temperature, optional ``alpha_ox``, ``alpha_uv``, ``alpha_x``
     - Included YAML configuration
     - Self-contained. Reproduces cloudy's ``agn`` command; uses the
       black holes' ``blue_bump_temperature``.
   * - cloudy blackbody
     - ``blackbody/generate_incident_grid.py``
     - Blackbody temperature
     - Included YAML configuration
     - Self-contained. Reproduces cloudy's ``blackbody`` command;
       ``blackbody_temperature`` must be set by the user.

Run the self-contained broken-power-law model with:

.. code-block:: console

   python src/syncretize/incident/blackholes/broken_power_law/generate_incident_grid.py \
       --grid-dir grids \
       --config-file \
       parameter_files/incident/blackholes/broken_power_law/bpl-feltre16.yaml

The supplied configuration varies only its first slope. The current
implementation does not correctly support multiple values on the second or
third slope axes.

RELAGN, RELQSO, and QSOSED require an external RELAGN checkout and a working
XSPEC Python environment. Their supplied YAML files are under
model directories. RELQSO and QSOSED currently resolve RELAGN from
a working-directory-relative path, so run those scripts from their own
directory or make RELAGN importable through ``PYTHONPATH``.

Reduced grids
-------------

``incident/create_reduced_grid.py`` samples an existing incident grid at a
smaller set of ages and metallicities. It is useful for tests and exploratory
Cloudy runs, not a separate physical model.

.. code-block:: console

   python src/syncretize/incident/create_reduced_grid.py \
       --grid-dir grids \
       --original-grid my-full-grid \
       --ages 1e6 1e7 1e8 \
       --metallicities 0.001 0.01 0.02
