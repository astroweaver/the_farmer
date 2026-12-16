Pipeline Architecture
======================

This page describes the internal logic of The Farmer: how the mosaic is subdivided, how sources are grouped, and how the morphological decision tree works.

Overview
--------

The pipeline has four major stages:

1. **Brick construction** — the survey mosaic is tiled into a regular grid of overlapping bricks.
2. **Source detection** — within each brick, SEP finds sources in the detection image and assigns them to groups.
3. **Model determination** — each group is modeled jointly using a staged decision tree.
4. **Forced photometry** — morphologies are frozen and fluxes are measured in every photometric band.

Brick Grid
-----------

The mosaic is divided into ``N_BRICKS[0] × N_BRICKS[1]`` rectangular bricks. Brick IDs run from 1 to ``N_BRICKS[0] × N_BRICKS[1]`` in row-major order. Each brick has a small overlap region (``BRICK_BUFFER``) on all four sides:

- **Interior region**: the true brick footprint used for catalog output.
- **Buffered region**: a padded cutout used for fitting (sources near the edges see full profiles from their neighbors rather than truncated ones).

Sources centred in the buffer are discarded, because the neighbouring brick catalogs them.

Brick 1 is at the origin of the detection image (lowest x and y). IDs increase along x first, then y. For ``N_BRICKS = (4, 2)``, with the image displayed in the usual way:

.. code-block:: text

   y
   ↑  ┌──────┬──────┬──────┬──────┐
   │  │ B5   │ B6   │ B7   │ B8   │
   │  ├──────┼──────┼──────┼──────┤
   │  │ B1   │ B2   │ B3   │ B4   │
   │  └──────┴──────┴──────┴──────┘
   └────────────────────────────────→ x

Source Detection
-----------------

Detection uses ``sep`` (the Python interface to Source Extractor) on the detection image. The steps are:

1. **Background estimation** — a 2-D background model is computed on a ``BACK_BW × BACK_BH`` mesh and smoothed with a ``BACK_FW × BACK_FH`` filter.
2. **Convolution** — the image is convolved with the kernel specified by ``FILTER_KERNEL``.
3. **Thresholding** — pixels exceeding ``THRESH`` (relative to RMS if ``USE_DETECTION_WEIGHT=True``, else absolute) in contiguous areas of at least ``MINAREA`` pixels are marked as detections.
4. **Deblending** — overlapping detections are split using ``DEBLEND_NTHRESH`` thresholds and minimum contrast ``DEBLEND_CONT``.
5. **Masking** — if ``USE_DETECTION_MASK`` was set the mask has already been applied above, at step 3; if ``APPLY_DETECTION_MASK`` is set, sources whose centroids land on masked pixels are flagged here. They stay in the catalog but are never grouped or fitted (see :ref:`masked-sources`). The two settings are independent.
6. **Buffer masking** — sources whose centroids fall in the brick buffer zone are removed. Pixels belonging to their segments are masked.
7. **World coordinates** — pixel centroids are projected to RA/Dec via the WCS.

The output is an ``astropy.Table`` (the detection catalog) and a segmentation image (the ``segmap``).

Source Grouping
----------------

After detection, nearby sources are grouped using morphological dilation:

1. A binary mask is created from the segmentation map (any pixel belonging to any source = 1).
2. The mask is dilated with a circular kernel of radius ``DILATION_RADIUS`` (converted to pixels using the detection WCS).
3. Optionally, holes in the dilated mask are filled.
4. Connected components of the dilated mask are labeled.
5. Each original source segment is assigned the group ID of its overlapping connected component. If a segment overlaps more than one component (can happen for sources near group boundaries), union-find merges those components.

The result is a ``group_id`` column in the catalog and a ``groupmap`` image.

Modeling Pipeline
------------------

For each group, The Farmer runs a complete optimization pipeline. The group contains all images (detection plus all model bands), and models are fitted simultaneously across all model bands.

Initial Model Setup
~~~~~~~~~~~~~~~~~~~~

Each source in the group is initialized as a :class:`~tractor.PointSource` at its detected position. The detection segmentation map defines which pixels "belong" to each source for chi-squared accounting.

The Tractor Engine
~~~~~~~~~~~~~~~~~~~

The Farmer uses `The Tractor <https://github.com/dstndstn/tractor>`_ as its optimization backend. The Tractor models the observed image as:

.. math::

   I_{\rm model}(x, y) = \sum_k \left[ f_k \cdot (P * S_k)(x, y) \right] + B(x, y)

where :math:`f_k` is the flux of source :math:`k`, :math:`S_k` is its surface brightness profile, :math:`P` is the PSF, and :math:`B` is the background. The likelihood is:

.. math::

   \mathcal{L} = -\frac{1}{2} \sum_{x,y} \frac{\left[ I_{\rm obs}(x,y) - I_{\rm model}(x,y) \right]^2}{\sigma^2(x,y)}

where :math:`\sigma^2` is the variance, the inverse of the weight image. The optimizer minimizes :math:`-\ln \mathcal{L}` using damped least-squares (Levenberg–Marquardt), or optionally the Ceres Solver.

.. _decision-tree:

Decision Tree
~~~~~~~~~~~~~~

The decision tree determines the best-fit profile type for each source. It runs in stages:

.. list-table::
   :header-rows: 1
   :widths: 10 25 65

   * - Stage
     - Model Type
     - Description
   * - 1
     - PointSource
     - Delta-function convolved with PSF. No free shape parameters.
   * - 2
     - SimpleGalaxy
     - Circular exponential profile with a fixed effective radius, ``SIMPLEGALAXY_REFF`` (0.45″ by default). Tests whether the source is at all resolved.
   * - 3
     - ExpGalaxy
     - Exponential disk with free effective radius, ellipticity, and position angle.
   * - 4
     - DevGalaxy
     - de Vaucouleurs (r^1/4) profile with free shape parameters.
   * - 5
     - FixedCompositeGalaxy
     - Bulge + disk composite with a free bulge fraction ``fracDev``.
   * - Final
     - Chosen models
     - Once every source in the group has a model, all of them are fitted together once more.
   * - 10
     - Photometry setup
     - Statistics of the chosen models in the photometric bands, before the forced fit.
   * - 11
     - Forced photometry
     - Morphology frozen via ``PHOT_PRIORS``; only fluxes (and optionally position within a tight prior) are free.

At each stage, the optimizer runs up to ``MAX_STEPS`` iterations. Convergence is declared when :math:`|\Delta \ln \mathcal{L}| < {\rm DLNP\_CRIT}`.

.. note::

   A fit that has run into a parameter bound also reports :math:`\Delta \ln \mathcal{L} = 0` and so satisfies that criterion without having converged. The two are told apart by the ``hit_limit`` and ``at_limit`` flags; see the note under Optimizer Settings in :doc:`configuration`.

The chi-squared statistic:

.. math::

   \chi^2 = \sum_{x,y} \frac{\left[ I_{\rm obs}(x,y) - I_{\rm model}(x,y) \right]^2}{\sigma^2(x,y)}

is computed for each source using its segmentation pixels.

The decisions compare the **reduced** chi-squared, :math:`\chi^2_\nu`, summed over the ``MODEL_BANDS``. A model is *sufficient* if :math:`\chi^2_\nu \le` ``SUFFICIENT_THRESH``. Each source is decided separately:

1. **PointSource or galaxy?** PointSource and SimpleGalaxy are both fitted. PointSource is chosen if it is sufficient and its :math:`\chi^2_\nu` is no larger than that of SimpleGalaxy plus ``SIMPLEGALAXY_PENALTY``. Otherwise ExpGalaxy and DevGalaxy are both fitted.
2. **Which galaxy?** Checked in this order:

   - Neither Exp nor deV is sufficient: try the composite.
   - SimpleGalaxy is sufficient and at least as good as both: choose SimpleGalaxy.
   - Exp and deV differ by less than ``EXP_DEV_SIMILAR_THRESH``: try the composite.
   - Otherwise choose the better of Exp and deV.

3. **Is the composite needed?** Exp is chosen if it is sufficient and at least as good as the composite; then deV, on the same terms; then the composite, if it is sufficient. If none is sufficient, the model with the lowest :math:`\chi^2_\nu` of all five is chosen.

Because the threshold is absolute, the weights must be on the right scale. If they are too small (noise overestimated), every :math:`\chi^2_\nu` is low and galaxies are accepted as point sources; if they are too large, nothing is sufficient and most sources go through all five models.

During modelling, positions are updated under a Gaussian prior (``MODEL_PRIORS['pos']``) to prevent large astrometric shifts. At the photometry stage they are frozen by the shipped ``PHOT_PRIORS`` (a tight Gaussian prior is the configurable alternative -- see :doc:`configuration`). Position derivatives are finite differences, and the step they use is set by ``POS_STEP`` (see :doc:`configuration`): the shipped ``'auto'`` resolves it to a tenth of the finest staged pixel, whereas The Tractor's own 0.36" step is wider than a space-based PSF core and leaves position fits nearly immobile.

Forced Photometry
~~~~~~~~~~~~~~~~~~

After model determination, morphological parameters (``reff``, ``ellip``, ``theta``, ``fracDev``) are frozen via the ``PHOT_PRIORS`` configuration. Only fluxes — and optionally positions with a tight Gaussian prior — are free. Each photometric band is then optimized in turn.

Parameter Uncertainty
~~~~~~~~~~~~~~~~~~~~~~

Uncertainties on all free parameters are extracted from the diagonal of the inverse Hessian (Fisher information matrix). This gives the formal 1-sigma error on each parameter assuming Gaussian noise, which is a lower bound on the true uncertainty.

Results Storage
~~~~~~~~~~~~~~~~

After processing, the group's results are "absorbed" back into the parent brick:

- ``brick.model_catalog`` — ``OrderedDict`` mapping source IDs to Tractor model objects.
- ``brick.model_tracker`` — convergence history (chi-squared per stage) for each source.
- ``brick.model_tracker_groups`` — group-level convergence history.

Multi-Resolution Support
--------------------------

The detection and photometric bands may have different pixel scales. When transferring segmentation maps from the detection grid to a photometric-band grid, The Farmer uses ``map_ids_to_coarse_pixels`` (in :mod:`farmer.utils`):

1. For each fine pixel (detection grid), the four corners are projected via WCS to coarse pixels (photometric-band grid).
2. The object ID of the fine pixel is assigned to all coarse pixels that overlap it.
3. The process is vectorized and runs in 10,000-pixel chunks to manage memory.

For very large resolution differences (e.g., detection at 0.15″/pix, IRAC at 0.6″/pix), the ``FORCE_SIMPLE_MAPPING`` option can accelerate this step at some precision cost.

HDF5 Persistence
-----------------

All brick state is serialized to HDF5 via ``h5py``. The hierarchy is:

.. code-block:: text

   B{brick_id}.h5
   ├── (attributes)             ← brick_id, position, filename, ...
   ├── config/                  ← the configuration the brick was made with
   ├── data/
   │   ├── detection/
   │   │   ├── science          ← Cutout2D (data array + WCS + position)
   │   │   ├── weight, mask, background, rms
   │   │   └── segmap, groupmap
   │   └── {band}/              ← the same, plus the PSF list (psfcoords, psflist)
   ├── catalogs/
   │   └── detection/science    ← astropy.Table
   ├── model_catalog/
   │   └── {source_id}/         ← attributes: name, pos.ra, pos.dec,
   │       │                      brightness.{band}, shape.logre, shape.ee1, shape.ee2
   │       └── variance/        ← the variance of each parameter
   ├── fit_status               ← fit_status of each source
   ├── model_priors, phot_priors
   └── headers/, properties/, wcs, ...

The serialization handles ``astropy.Table``, ``astropy.nddata.Cutout2D``, numpy arrays, Python scalars, and nested dicts. Custom types (``OrderedDict``, ``SkyCoord``, ``Quantity``) are reconstructed on load.

Memory Management
-----------------

For large surveys, memory is the primary constraint. The Farmer provides several mechanisms to limit footprint:

- **Lazy brick loading** — ``brick_has_band()`` reads only HDF5 metadata to check whether a band exists, without loading pixel arrays.
- **Generator-based group spawning** — groups are spawned one at a time and destroyed after absorption. The full list of groups is never held in memory simultaneously.
- **Cleanup methods** — ``cleanup_after_detection()`` and ``cleanup_after_modeling()`` delete data no longer needed between stages. The latter also prunes the per-stage decision-tree history in ``model_tracker`` to photometry-safe shells, and now runs by default before the post-modelling and post-photometry HDF5 writes (``keep_tracker=True`` on ``generate_models``/``photometer`` preserves the history). The tracker serializes as ~11 KB of pure HDF5 metadata per source-stage — at 30k sources over 6 stages, roughly 2 GB and minutes of write time for convergence history nothing downstream reads — while the final models, variances, and ``fit_status``, everything a later photometry run needs, are kept.
- **Chunk-based WCS mapping** — the multi-resolution ID mapping processes 10,000 pixels at a time.
