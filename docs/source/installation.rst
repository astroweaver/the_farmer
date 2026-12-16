Installation
============

Requirements
------------

The Farmer requires **Python 3.9 or later**. It depends on several astronomical and scientific Python libraries, some of which must be installed from source.

**Core dependencies:**

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Package
     - Version
     - Purpose
   * - ``astropy``
     - ≥ 5.0
     - FITS I/O, WCS, sky coordinates, units
   * - ``sep``
     - ≥ 1.2.1
     - Source Extractor Python bindings (detection)
   * - ``h5py``
     - ≥ 3.9.0
     - HDF5 brick serialization
   * - ``pathos``
     - ≥ 0.3.0
     - Multiprocessing pool for parallel group processing
   * - ``reproject``
     - ≥ 0.11.0
     - Image reprojection between pixel grids
   * - ``regions``
     - ≥ 0.7
     - DS9 region file output
   * - ``tqdm``
     - ≥ 4.65.0
     - Progress bars
   * - ``matplotlib``
     - ≥ 3.7
     - Diagnostic plots
   * - ``tractor``
     - git HEAD
     - Profile fitting engine (install from source)
   * - ``astrometry.net``
     - git HEAD
     - WCS utilities required by Tractor (install from source)

Installing from Source
----------------------

1. **Clone the repository**

   .. code-block:: bash

      git clone https://github.com/astroweaver/the_farmer.git
      cd the_farmer

2. **Create and activate a virtual environment.** The astrometry.net build runs whichever ``python3`` is first on your path, so the environment must be active.

   .. code-block:: bash

      python -m venv .venv
      source .venv/bin/activate  # Linux/macOS
      # .venv\Scripts\activate   # Windows

3. **Build astrometry.net and The Tractor**

   Both are compiled from their GitHub sources, which needs a C compiler and
   `SWIG <https://www.swig.org>`_. On macOS, first run ``xcode-select --install`` and
   ``brew install swig``. On Linux, install ``gcc``, ``make``, ``python3-dev`` and ``swig``
   (or equivalent). Then:

   .. code-block:: bash

      pip install numpy cython "setuptools>=77"
      pip install --no-build-isolation --config-settings="--build-option=--bdist-dir=$(mktemp -d)" git+https://github.com/dstndstn/astrometry.net@baed34f655ec12265ba8ca4ac5ba6987f5fa5ac4
      pip install --no-build-isolation git+https://github.com/dstndstn/tractor.git@4d8b6e401810fa19798703b0aad353cd9a39fcde

   ``--no-build-isolation`` lets the builds see ``numpy``. ``--bdist-dir`` must be an absolute
   path: without it, astrometry.net's compiled files are left out of the package that pip installs.

   The hashes after ``@`` fix the versions to those the simulated field in :doc:`validation`
   was checked with. Do not drop the one for Tractor: with Tractor 11.1 (``11.1.dev12``), fits
   in that field can run for more than half an hour without finishing. If you do use another
   version, set ``GROUP_TIMEOUT`` (see :doc:`configuration`) and rerun the simulated field first.

4. **Check both packages**

   .. code-block:: bash

      python -c "from astrometry.util.util import Tan; import tractor"

   This must print nothing. Do not skip it: the astrometry.net build ignores its own errors,
   so pip reports success even when the result is unusable. If it fails, see
   :ref:`the FAQ entry on astrometry.util <faq-astrometry>`.

5. **Install The Farmer and its other dependencies**

   .. code-block:: bash

      pip install -e .

   Keep the ``-e`` (editable) flag. The detection kernels in ``config/conv_filters/`` are read
   from the source checkout, so with a regular ``pip install``, including
   ``pip install git+https://...``, the default ``FILTER_KERNEL`` is not found.

Verifying the Installation
---------------------------

Start a Python session and check that the import succeeds:

.. code-block:: python

   >>> import farmer

You should see the startup banner followed by the prompt::

   ====================================================================
   T H E
    ________    _       _______     ____    ____  ________  _______
   ...
   You should start by running farmer.validate()!

The import needs a ``config/config.py`` in the current directory; the one in the repository will do. If you see a ``RuntimeError`` mentioning ``config``, see :ref:`faq-config`.

To check that the results are right, and not only that the import works, run the simulated field described in :doc:`validation`.

Data Directory Setup
---------------------

Input and output locations are set in ``config/config.py``. Point ``PATH_DATA`` to your data directory (absolute path recommended), either by editing the file or by setting the ``FARMER_DATA`` environment variable. The default layout is:

.. code-block:: text

   data/
   ├── external/            ← your images
   ├── interim/
   │   ├── bricks/
   │   ├── psfmodels/       ← your PSF models
   │   └── logs/
   └── output/
       ├── figures/
       ├── catalogs/
       └── ancillary/

``farmer.validate()`` creates every directory in this layout except ``external/``.

Building Documentation
-----------------------

If you want to build these docs locally:

.. code-block:: bash

   pip install sphinx sphinx-rtd-theme sphinx-copybutton
   cd docs
   make html

The output will be in ``docs/build/html/``.
