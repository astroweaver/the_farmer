import config as conf
from .utils import clean_catalog, map_discontinuous, SimpleGalaxy, read_wcs, cumulative, set_priors
from .utils import recursively_save_dict_contents_to_group, recursively_load_dict_contents_from_group, dcoord_to_offset, get_params
from .utils import get_detection_kernel, provenance_header, _soften_fracdev
from .utils import build_aperture_specs, get_model_reff, get_psf_fwhm, get_psf_curve_of_growth
from .utils import native_psf_stamp, group_centres
from .utils import APER_KIND_FIXED, APER_KIND_PSF, APER_KIND_REFF
from .utils import (position_step_settings, resolve_position_step, set_position_step,
                    describe_position_step, position_step_header)

import logging
import os
import sep
import numpy as np
import time
import h5py
import copy
import sys
import gc
import functools

from collections import OrderedDict
import matplotlib
import matplotlib.pyplot as plt
from  matplotlib.colors import LogNorm, SymLogNorm, Normalize, ListedColormap, BoundaryNorm
from astropy.stats import sigma_clipped_stats
from astropy.nddata import Cutout2D
from astropy.io import fits
from astropy.table import Table, Column
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
from matplotlib.patches import Rectangle, Circle, Ellipse
from tractor import RaDecPos
from tqdm import tqdm
from scipy import stats, ndimage
import matplotlib.backends.backend_pdf


from tractor import PixelizedPSF, PixelizedPsfEx, Image, Tractor, FluxesPhotoCal, ConstantSky, EllipseESoft, Fluxes, Catalog
from tractor.sersic import SersicIndex, SersicGalaxy
from tractor.sercore import SersicCoreGalaxy
from tractor.galaxy import ExpGalaxy, DevGalaxy, FixedCompositeGalaxy, SoftenedFracDev
from tractor.pointsource import PointSource
if conf.USE_CERES:
    try:
        from tractor.ceres_optimizer import CeresOptimizer as optimizer
    except ImportError:
        logging.warning('Ceres not found! Falling back to ConstrainedOptimizer. Install Ceres for faster optimization!')
        from tractor.constrained_optimizer import ConstrainedOptimizer as optimizer
else:
    from tractor.constrained_optimizer import ConstrainedOptimizer as optimizer


# Values of the catalog 'fit_status' column. A source that was never fitted must be
# distinguishable from one that was fitted and measured to be zero.
FIT_OK = 0                  # fitted successfully
FIT_GROUP_REJECTED = 1      # the source's group was rejected before fitting
FIT_FAILED = 2              # the group was fitted but this source produced no statistics
FIT_NEVER_ATTEMPTED = 3     # the source was never handed to the engine at all
FIT_MASKED = 4              # the source is inside the detection mask: kept, never fitted

# Detection-mask flag column. Always present, so the catalog schema does not depend
# on whether APPLY_DETECTION_MASK was set for a given run. One boolean from the
# combined mask is all Farmer needs -- its only job is deciding what to strip from
# groups, and _condition_band_data collapses the injected mask to `!= 0` anyway, so
# a star/edge distinction could not survive to here even if it were injected.
# Sampled at (round(x), round(y)), the same detection pixel that ra_det/dec_det are
# derived from, so a downstream tool re-sampling the separate star and edge masks at
# ra_det/dec_det must agree with this column exactly. Disagreement means a
# misregistered or stale mask, which is the point.
MASK_FLAG_COLUMN = 'masked'


@functools.lru_cache(maxsize=64)
def _load_psf_array(psf_path):
    """Read and clean a PSF stamp from a FITS file, memoised by path.

    ``get_psfmodel`` is called once per band inside every ``stage_images``, which
    itself runs once per decision-tree stage and again inside every
    ``measure_stats``: roughly 30 reads per group of the same handful of files.

    Args:
        psf_path: Path to the PSF FITS file.

    Returns:
        numpy.ndarray: float32 PSF stamp with non-positive and NaN pixels
            floored at 1e-31. THE RETURNED ARRAY IS SHARED -- copy it before
            handing it to anything that mutates in place (see conf.RENORM_PSF).
    """
    img = fits.getdata(psf_path)
    img = np.array(img, dtype='float32')
    img[(img < 1e-31) | np.isnan(img)] = 1e-31
    img.flags.writeable = False      # make accidental in-place mutation loud
    return img


@functools.lru_cache(maxsize=64)
def _load_psfex(psf_path):
    """Read a PsfEx model, memoised by path (see ``_load_psf_array`` for why).

    Returns:
        tractor.psfex.PixelizedPsfEx: SHARED -- only ever evaluate it
            (``constantPsfAt``); never hand it to a Tractor ``Image`` or mutate it.
    """
    return PixelizedPsfEx(fn=psf_path)


@functools.lru_cache(maxsize=64)
def _band_mosaic_wcs(band):
    """WCS of a band's full science mosaic, read from its header alone.

    Bricks and groups carry only cutout WCSs (groups are cut from brick
    cutouts, so no ``origin_original`` reaches the mosaic), but a PsfEx
    polynomial fitted on the mosaic is in the mosaic's own pixel frame.
    """
    props = conf.BANDS[band]
    return WCS(fits.getheader(props['science'], ext=props.get('extension', 0)))


# PsfEx frame warnings already issued, by band -- once per process, not per group.
_PSFEX_FRAME_WARNED = set()


def _psfex_mosaic_range(psfex, band, logger):
    """The mosaic-pixel range over which a whole-field PsfEx model varies, if any.

    A single whole-field ``.psf`` file is taken to have been fitted on the
    band's science mosaic, so its polynomial is in mosaic pixels. That is
    checked, not assumed: the range PsfEx actually fitted (POLZERO +/-
    POLSCAL/2) must lie inside the mosaic. If it does not, the file was fitted
    on some other image, its frame is unknown, and it is used at its own
    centre, with one warning per band.

    Args:
        psfex: ``tractor.psfex.PsfExModel``.
        band: Band the model belongs to.
        logger: Logger for the one-time frame warning.

    Returns:
        tuple or None: ``(lo, hi)`` -- 1-based ``[x, y]`` pixel bounds of the
            fitted range -- or None if the model is constant across the mosaic.
    """
    if psfex.degree == 0:
        return None
    ny, nx = _band_mosaic_wcs(band).array_shape
    lo = np.array([psfex.x0 - psfex.xscale / 2., psfex.y0 - psfex.yscale / 2.])     # pix
    hi = np.array([psfex.x0 + psfex.xscale / 2., psfex.y0 + psfex.yscale / 2.])     # pix
    size = np.array([nx, ny], dtype=float)                                            # pix
    slack = 0.05 * size
    # 1-based pixel edges of the mosaic are 0.5 .. n + 0.5
    if np.all(hi > lo) and np.all(lo >= 0.5 - slack) and np.all(hi <= size + 0.5 + slack):
        return lo, hi
    if band not in _PSFEX_FRAME_WARNED:
        _PSFEX_FRAME_WARNED.add(band)
        logger.warning(
            f'{band}: the PsfEx model was fitted over X_IMAGE {lo[0]:.0f}-{hi[0]:.0f}, '
            f'Y_IMAGE {lo[1]:.0f}-{hi[1]:.0f}, which is not inside the {nx} x {ny} '
            f'science mosaic, so it was not fitted on this mosaic. Its spatial '
            f'variation is ignored: it is evaluated at its own centre '
            f'({psfex.x0:.0f}, {psfex.y0:.0f}) everywhere.')
    return None


def _psfex_eval_position(psfex, band, coord, whole_field, logger):
    """Where to evaluate a PsfEx polynomial, in its own X_IMAGE/Y_IMAGE frame.

    A whole-field model that varies across the mosaic (``_psfex_mosaic_range``)
    is evaluated at ``coord``, mapped to mosaic pixels and clamped to the
    fitted range so the polynomial is never extrapolated. Anything else is
    evaluated at the model's own centre (POLZERO): a constant model, one fitted
    on another image, or a file from a PSF grid -- each grid file was fitted on
    its own image, and the grid supplies the spatial variation, as it does for
    ``.fits`` grids.

    Args:
        psfex: ``tractor.psfex.PsfExModel``.
        band: Band the model belongs to.
        coord: ``SkyCoord`` to evaluate at.
        whole_field: True for a single ``.psf`` file covering the whole band.
        logger: Logger for the one-time frame warning.

    Returns:
        tuple: ``(x, y)`` in the model's frame (1-based pix, as X_IMAGE).
    """
    centre = (psfex.x0, psfex.y0)
    fitted = _psfex_mosaic_range(psfex, band, logger) if whole_field else None
    if fitted is None or coord is None:
        return centre
    x, y = _band_mosaic_wcs(band).world_to_pixel(coord)                 # 0-based mosaic pix
    xy = np.array([float(np.ravel(x)[0]), float(np.ravel(y)[0])]) + 1.  # X_IMAGE is 1-based
    if not np.all(np.isfinite(xy)):
        return centre
    xy = np.clip(xy, *fitted)
    return float(xy[0]), float(xy[1])


# Decision-tree stages at which the single-component fits are recorded, so that
# the composite (stage 5) can be seeded from them instead of from raw moments.
COMPOSITE_EXP_STAGE = 3
COMPOSITE_DEV_STAGE = 4

# Every source passes through stage 1, a PointSource fit, so it is the reference the
# solved model can be compared against -- was the extra structure worth its parameters?
POINTSOURCE_STAGE = 1

# The photometry stage of forced photometry. Stage 10 is its PointSource reference fit.
PHOTOMETRY_STAGE = 11

# Catalog column families, keyed by the ``conf.MODEL_PRIORS``/``conf.PHOT_PRIORS`` entry
# that governs them. A photometry stage that refits one of these families writes its
# values under a band prefix, leaving the plain columns to the modelling solution.
PRIOR_COLUMNS = {
    'pos': ('ra', 'dec', 'ra_err', 'dec_err'),
    'reff': ('logre', 'logre_err', 'reff', 'reff_err',
             'logre_exp', 'logre_exp_err', 'reff_exp', 'reff_exp_err',
             'logre_dev', 'logre_dev_err', 'reff_dev', 'reff_dev_err'),
    'shape': ('ellip', 'ellip_err', 'ee1', 'ee1_err', 'ee2', 'ee2_err',
              'theta', 'theta_err', 'ba', 'ba_err', 'pa', 'pa_err',
              'ellip_exp', 'ellip_exp_err', 'ee1_exp', 'ee1_exp_err', 'ee2_exp', 'ee2_exp_err',
              'theta_exp', 'theta_exp_err', 'ba_exp', 'ba_exp_err', 'pa_exp', 'pa_exp_err',
              'ellip_dev', 'ellip_dev_err', 'ee1_dev', 'ee1_dev_err', 'ee2_dev', 'ee2_dev_err',
              'theta_dev', 'theta_dev_err', 'ba_dev', 'ba_dev_err', 'pa_dev', 'pa_dev_err'),
    'fracDev': ('fracdev', 'fracdev_err', 'softfracdev', 'softfracdev_err'),
}
MORPHOLOGY_COLUMNS = tuple(name for names in PRIOR_COLUMNS.values() for name in names)

# The primary catalog's plain 'theta' is SEP's detection angle, in radians from the
# image x axis; stage_models reads it back to start each shape. The fitted angle is in
# degrees East of North and is written as 'pa', so it must not overwrite this one.
DETECTION_ANGLE_COLUMNS = ('theta', 'theta_err')

# The modelling-stage summary the primary catalog carries, under a 'model_' prefix:
# the centroid the morphology was solved at, the fluxes it was solved with, and enough
# goodness-of-fit to weigh the chosen model against a point source. The full solution,
# including every statistic and the PointSource fit's own photometry, goes to
# write_model_catalog.
MODEL_SUMMARY_COLUMNS = ('ra', 'ra_err', 'dec', 'dec_err',
                         'total_chisq', 'total_rchisq', 'total_ndof')
MODEL_SUMMARY_BAND_COLUMNS = ('flux', 'flux_err')
MODEL_SUMMARY_PS_COLUMNS = ('total_chisq', 'total_rchisq', 'total_ndof')


def flatten_params(params, prefix=''):
    """Yield the ``(column name, value)`` pairs a ``get_params`` dict contributes.

    Everything in a params dict is a column except the private bookkeeping keys
    (``_bands``, ``_{band}_zpt``). One definition, so the primary catalog, the model
    catalog, and the summary block cannot drift apart.

    Args:
        params: The ``OrderedDict`` returned by :func:`~farmer.utils.get_params`.
        prefix: Prepended to every name, e.g. ``'model_'``.

    Yields:
        tuple: ``(name, value)``.
    """
    for name, value in params.items():
        if name.startswith('_'):
            continue
        yield f'{prefix}{name}', value



# A FITS binary table indexes its columns with three-digit keywords (TFORMnnn),
# so 999 is a hard ceiling, not a guideline.
FITS_MAX_COLUMNS = 999


def _needs_float_column(value):
    """True if storing ``value`` in an integer column would corrupt it or raise.

    Covers both failure modes: a non-finite value (NaN/inf), which numpy refuses
    outright, and a finite non-integral one, which numpy accepts and silently
    truncates.

    Args:
        value: The scalar about to be written.

    Returns:
        bool: ``True`` if the column must be widened to float first.
    """
    if isinstance(value, (str, bytes, bool, np.bool_)):
        return False
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return False
    return (not np.isfinite(fval)) or (fval != int(fval))


def _assign_catalog_value(catalog, name, value, irow):
    """Write one measurement into a catalog cell, creating the column if needed.

    New floating-point columns are filled with NaN rather than numpy's default
    zero, so that a row never written to reads as missing rather than as a
    measurement of exactly zero.

    Args:
        catalog: ``astropy.table.Table`` to write into.
        name: Column name.
        value: Scalar value, optionally an ``astropy.units.Quantity``.
        irow: Integer row index (see the ``row_of`` map in ``write_catalog``).

    A column's dtype is fixed by whichever source is written into it first, so a
    measurement that is not always the same type makes the dtype depend on row
    order -- a coin flip per column per brick, which is why a field could run
    clean once and fail on the next pass over the same data. An integer column
    then either raises "cannot convert float NaN to integer" or, worse, silently
    truncates a finite float. The statistic that did this (``nres``, an area
    ratio placeheld by an integer zero) has been removed; every remaining
    statistic is consistently typed. This promotes anyway, so that a future
    type-unstable statistic is a widened column rather than 6 percent of bricks
    lost at the final write, after the modelling has been paid for.

    Returns:
        The unit-stripped value that was written, for logging by the caller.
    """
    try:
        unit = value.unit
        value = value.value
    except AttributeError:
        unit = None
    dtype = type(value)
    if isinstance(value, str):
        dtype = 'S20'
    if name not in catalog.colnames:
        col = Column(length=len(catalog), name=name, dtype=dtype, unit=unit)
        if np.issubdtype(col.dtype, np.floating):
            col[:] = np.nan
        catalog.add_column(col)

    # Safety net for integer columns created elsewhere (fit_status and friends).
    col = catalog[name]
    if np.issubdtype(col.dtype, np.integer) and _needs_float_column(value):
        promoted = col.astype(np.float64)
        promoted.unit = col.unit
        promoted.description = col.description
        catalog.replace_column(name, promoted)

    catalog[name][irow] = value
    return value


def same_detections(catalog, other):
    """True if two catalogs list the same detected sources, in the same order.

    Compares the SEP centroids, which nothing after detection changes.

    Args:
        catalog: Detection or photometry catalog, or ``None``.
        other: The catalog to compare with, or ``None``.

    Returns:
        bool: ``False`` if either is ``None`` or they differ. ``True`` if there are
            no centroids to compare.
    """
    if catalog is None or other is None:
        return False
    if len(catalog) != len(other):
        return False
    return all(np.array_equal(np.asarray(catalog[name]), np.asarray(other[name]))
               for name in ('x', 'y')
               if name in catalog.colnames and name in other.colnames)


def _row_has_model(catalog, irow):
    """True if a catalog row already names a fitted model."""
    if 'name' not in catalog.colnames:
        return False
    name = catalog['name'][irow]
    if np.ma.is_masked(name):
        return False
    if isinstance(name, bytes):
        name = name.decode()
    return str(name).strip() != ''


def _is_unset(value):
    """True for the ``'none'``/``None`` sentinels the config uses to disable a cut."""
    return value is None or (isinstance(value, str) and value.lower() == 'none')


def _model_is_finite(model, band):
    """True if every parameter that shapes ``model``'s image in ``band`` is finite.

    One NaN parameter renders a NaN patch, and at mosaic scale that patch lands on
    top of every neighbour it overlaps. Frozen parameters are checked too
    (``getAllParams`` ignores the frozen state).
    """
    values = [model.getBrightness().getFlux(band)]
    values.extend(model.getPosition().getAllParams())
    for attr in ('shape', 'shapeExp', 'shapeDev', 'fracDev'):
        sub = getattr(model, attr, None)
        if sub is not None:
            values.extend(sub.getAllParams())
    return bool(np.all(np.isfinite(np.asarray(values, dtype=float))))


def select_reconstruction_models(model_catalog, band, reconstruct=True, require_finite=True):
    """Choose the fitted models to render into one band's model image.

    Applies the ``RESIDUAL_BA_MIN``, ``RESIDUAL_REFF_MAX`` and
    ``RESIDUAL_SHOW_NEGATIVE`` cuts from the models' own parameters. They used to
    be read through ``get_params``, which needs ``model.statistics``. Statistics
    do not survive the HDF5 or catalog round trip, so every reloaded brick
    rejected every source and wrote an all-zero model. As before, the axis-ratio
    and radius cuts apply to ExpGalaxy and DevGalaxy only (not SimpleGalaxy or
    composites).

    Args:
        model_catalog: Mapping of source id -> Tractor model.
        band: Band to render. A model is usable only if it carries a flux here;
            it no longer needs fluxes in every OTHER band being rendered.
        reconstruct: Apply the ``RESIDUAL_*`` cuts.
        require_finite: Drop models with any non-finite parameter.

    Returns:
        tuple: ``(selected, counts)``. ``selected`` is an ``OrderedDict`` of
            source id -> model. A model whose flux had to be zeroed is a COPY, so
            the caller's catalog is never mutated (the old in-place zeroing leaked
            into anything written afterwards). ``counts`` gives the number of
            models dropped (``no_flux``, ``nonfinite``, ``narrow``, ``large``) or
            zeroed (``negative``) per reason.
    """
    ba_min = getattr(conf, 'RESIDUAL_BA_MIN', 'none')
    reff_max = getattr(conf, 'RESIDUAL_REFF_MAX', 'none')
    cut_ba = reconstruct and not _is_unset(ba_min)
    cut_reff = reconstruct and not _is_unset(reff_max)
    if cut_reff:
        reff_max = u.Quantity(reff_max, u.arcsec).to_value(u.arcsec)
    zero_negative = reconstruct and (getattr(conf, 'RESIDUAL_SHOW_NEGATIVE', True) == False)

    counts = dict(no_flux=0, nonfinite=0, narrow=0, large=0, negative=0)
    selected = OrderedDict()
    for source_id, model in model_catalog.items():
        if band not in model.getBrightness().order:
            counts['no_flux'] += 1
            continue
        if require_finite and not _model_is_finite(model, band):
            counts['nonfinite'] += 1
            continue
        if (cut_ba or cut_reff) and isinstance(model, (ExpGalaxy, DevGalaxy)) \
                and not isinstance(model, SimpleGalaxy):
            shape = model.shape
            abs_e = abs(shape.e)
            if cut_ba and (1. - abs_e) / (1. + abs_e) < ba_min:
                counts['narrow'] += 1
                continue
            if cut_reff and shape.re > reff_max:     # re is in arcsec
                counts['large'] += 1
                continue
        if zero_negative and model.getBrightness().getFlux(band) < 0:
            model = copy.deepcopy(model)
            model.getBrightness().setFlux(band, 0.)
            counts['negative'] += 1
        selected[source_id] = model
    return selected, counts


def render_model_image(shape, wcs, band, buckets):
    """Render groups of models into one image, each group with its own PSF.

    This is ``Tractor.getModelImage`` split by PSF. It allocates one output array
    rather than one full-size image per PSF. The ``Image`` supplies only the
    shape, WCS, PSF, and calibration to the renderer, so its data and inverse
    error are a zero-memory read-only view.

    Args:
        shape: ``(ny, nx)`` of the output, in pixels.
        wcs: Tractor WCS for that array, e.g. from ``read_wcs``.
        band: Band whose fluxes are rendered.
        buckets: Iterable of ``(psfmodel, models)`` pairs.

    Returns:
        numpy.ndarray: float32 model image, in the catalog's flux units per pixel.
    """
    model = np.zeros(shape, dtype=np.float32)
    blank = np.broadcast_to(np.float32(0), shape)
    for psfmodel, models in buckets:
        if not len(models):
            continue
        tim = Image(data=blank, inverr=blank, psf=psfmodel, wcs=wcs,
                    photocal=FluxesPhotoCal(band), sky=ConstantSky(0))
        tractor = Tractor([tim], Catalog(*models))
        for src in models:
            patch = tractor.getModelPatch(tim, src)
            if patch is not None:
                patch.addTo(model)
    return model


def sep_background(image, band):
    """Run SEP's background estimator with the mesh configured for ``band``.

    The mesh is taken from ``BACK_BW``/``BACK_BH``/``BACK_FW``/``BACK_FH`` for the
    detection image, and from ``SUBTRACT_BW``/``SUBTRACT_BH``/``SUBTRACT_FW``/
    ``SUBTRACT_FH`` for photometric bands. Shared by ``estimate_background`` and
    the mosaic rebuild, which must reproduce the fit's background exactly.

    Args:
        image: 2-D pixel array. Non-native byte order is converted.
        band: Band identifier; selects the mesh.

    Returns:
        sep.Background: The background model.
    """
    if image.dtype.byteorder == '>':
        image = image.astype(image.dtype.newbyteorder())

    # Detection wants a mesh tuned for finding faint sources; photometry wants one
    # tuned for not eating them. The SUBTRACT_* block existed in config.py and in
    # docs/source/configuration.rst but was read nowhere until now.
    if band == 'detection':
        bw, bh = conf.BACK_BW, conf.BACK_BH
        fw, fh = conf.BACK_FW, conf.BACK_FH
    else:
        bw = getattr(conf, 'SUBTRACT_BW', conf.BACK_BW)
        bh = getattr(conf, 'SUBTRACT_BH', conf.BACK_BH)
        fw = getattr(conf, 'SUBTRACT_FW', conf.BACK_FW)
        fh = getattr(conf, 'SUBTRACT_FH', conf.BACK_FH)
    logging.getLogger('farmer.image').debug(
        f'Estimating background for {band} on a {bw}x{bh} mesh with a {fw}x{fh} filter...')
    return sep.Background(image, bw=bw, bh=bh, fw=fw, fh=fh)


class BaseImage():
    """
    Base class for images: mosaics, bricks, and groups
    Useful for estimating image properties + detecting sources
    """

    def __init__(self):
        """Initialize empty data containers and the module-level logger."""
        self.data = {}
        self.headers = {}
        self.segments = {}
        self.catalogs = {}
        self.bands = []
        self.model_catalog = OrderedDict()
        self.model_tracker = OrderedDict()
        self.model_priors = None
        self.phot_priors = None

        # Load the logger
        self.logger = logging.getLogger(f'farmer.image')


    def add_tracker(self, init_stage=0):
        """Initialize or advance the per-source model tracker.

        Creates ``self.stage``, ``self.solved``, and nested entries in
        ``self.model_tracker`` for each source in the current catalog.
        On the very first call (stage == ``init_stage``) it also seeds
        ``self.model_catalog`` with placeholder ``PointSource`` objects and
        caches the ordered array of source IDs in ``self.source_ids``.

        Args:
            init_stage: Stage number assigned on the first call. Subsequent
                calls increment ``self.stage`` before calling this method.
                Defaults to ``0``.
        """
        catalog = self.catalogs[self.catalog_band][self.catalog_imgtype]
        if not hasattr(self, 'stage'):
            self.stage = init_stage
            self.solved = np.zeros(len(catalog), dtype=bool)
        elif self.stage is None:
            self.stage = init_stage
            self.solved = np.zeros(len(catalog), dtype=bool)

        if self.stage == 0:
            self.logger.debug(f'Tracking for Stage {self.stage}, {np.sum(self.solved)}/{len(self.solved)} models solved.')

        if self.stage == init_stage:
            self.model_tracker[self.type] = {}
        self.model_tracker[self.type][self.stage] = {}

        for src in catalog:
            source_id = src['id']
            if source_id not in self.model_catalog:
                self.model_catalog[source_id] = PointSource(None, None)  # this is a bit of a DT-dependent move...
                self.model_tracker[source_id] = {}
                self.source_ids = np.array(catalog['id'])
            # setdefault: a pruned or partially-restored tracker may hold no key
            # for a source that IS in the model catalog
            self.model_tracker.setdefault(source_id, {})[self.stage] = {}

    def reset_models(self):
        """Clear all model state in preparation for a fresh optimization run.

        Sets ``self.engine`` and ``self.stage`` to ``None`` and empties
        ``self.model_tracker`` and ``self.model_catalog``.
        """
        self.engine = None
        self.stage = None
        self.model_tracker = OrderedDict()
        self.model_catalog = OrderedDict()

    def cleanup_after_detection(self, keep_segmap=True, keep_groupmap=False):
        """Remove non-essential data after source detection to save memory.
        
        Deletes temporary arrays like background estimates and RMS that are
        not needed after detection completes. Useful for low-memory workflows.
        
        Args:
            keep_segmap: If True, keep segmentation map (needed for groups)
            keep_groupmap: If True, keep group map (rarely needed)
        """
        if not hasattr(self, 'data'):
            return
        
        self.logger.debug('Cleaning up post-detection data...')
        
        # Remove temporary background/RMS data
        temp_keys = ['background', 'rms', 'back', 'rmsimg', 'backimg']
        for band in self.data:
            for key in temp_keys:
                if key in self.data[band]:
                    del self.data[band][key]
                    self.logger.debug(f'  Deleted {band}/{key}')
        
        # Optionally remove segmentation maps
        if not keep_segmap:
            for band in self.data:
                if 'segmap' in self.data[band]:
                    del self.data[band]['segmap']
                    self.logger.debug(f'  Deleted {band}/segmap')
        
        if not keep_groupmap:
            for band in self.data:
                if 'groupmap' in self.data[band]:
                    del self.data[band]['groupmap']
                    self.logger.debug(f'  Deleted {band}/groupmap')
        
        self.logger.debug('Cleanup complete.')

    def cleanup_after_modeling(self, keep_models=True, clear_tracker=True):
        """Remove non-essential data after modeling to save memory and disk.

        Prunes the per-stage decision-tree history in ``model_tracker`` and
        deletes computed residual/chi images. Keeps the final model catalog:
        the models and their variances, plus ``fit_status``, are all a later
        photometry run needs.

        The tracker, not the pixels, is what makes the post-modelling HDF5
        enormous: every source gets a tracker entry at every stage its group
        runs, and each entry serializes as a nest of HDF5 groups (a full model
        + variance, one statistics group per band, and a total group), costing
        ~11 KB of pure metadata per source-stage. Measured with the real
        serializer at 30k sources x 6 stages x 3 bands: ~2 GB and ~220 s to
        write (and ~175 s to read back) for the history, against ~24 MB / ~1 s
        pruned, with the final models a further ~96 MB either way.

        The prune keeps EMPTY per-source shells rather than wiping the dict:
        ``add_tracker`` and ``spawn_group`` both index
        ``model_tracker[source_id]`` directly, so a bare wipe (this method's
        old behaviour) left the brick unable to run photometry at all.

        Args:
            keep_models: If True, keep model_catalog (needed for writing and
                for any later photometry).
            clear_tracker: If True, prune the per-stage model_tracker history
                down to photometry-safe empty shells.
        """
        if not hasattr(self, 'model_tracker'):
            return
        
        self.logger.debug('Cleaning up post-modeling data...')
        
        # Prune the per-stage history, keep the structure photometry expects
        if clear_tracker:
            n_stages = sum(len(v) for v in self.model_tracker.values()
                           if isinstance(v, dict))
            self.model_tracker = OrderedDict((key, {}) for key in self.model_tracker)
            if hasattr(self, 'model_tracker_groups'):
                self.model_tracker_groups = OrderedDict(
                    (key, {}) for key in self.model_tracker_groups)
            self.logger.info(f'Pruned {n_stages} model-tracker stage entries '
                             f'(final models kept in model_catalog).')
        
        # Remove computed residuals/chi images (only needed if writing)
        for band in self.data:
            for key in ['residual', 'chi']:
                if key in self.data[band]:
                    del self.data[band][key]
                    self.logger.debug(f'  Deleted {band}/{key}')
        
        self.logger.debug('Cleanup complete.')

    def cleanup_headers(self, keep_wcs_only=True):
        """Remove FITS headers from memory to save space.
        
        Headers are only needed for WCS information during image operations.
        This method keeps WCS information while removing bulky header objects.
        
        Args:
            keep_wcs_only: If True, keep only WCS not full headers
        """
        if not hasattr(self, 'headers'):
            return
        
        self.logger.debug('Cleaning up FITS headers...')
        
        if keep_wcs_only:
            # Extract WCS if not already stored
            if not hasattr(self, 'wcs'):
                self.wcs = {}
                
            for band in self.headers:
                for imgtype in self.headers[band]:
                    if band not in self.wcs:
                        try:
                            self.wcs[band] = WCS(self.headers[band][imgtype])
                            self.logger.debug(f'  Extracted WCS from {band}/{imgtype}')
                        except (KeyError, ValueError, TypeError) as e:
                            self.logger.debug(f'  Failed to extract WCS from {band}/{imgtype}: {e}')
            
            # Clear headers
            self.headers = {}
            self.logger.debug('  Deleted all headers (WCS preserved)')
        else:
            self.headers = {}
    
   
    def get_image(self, imgtype=None, band=None):
        """Return the pixel array for the requested image type and band.

        For mosaics, looks up ``self.data[imgtype]`` directly. For
        segmentation/group maps in non-detection bands the dict-of-arrays
        representation is returned. For all other brick/group images the
        ``Cutout2D.data`` array is returned.

        Args:
            imgtype: Image type key, e.g. ``'science'``, ``'weight'``,
                ``'mask'``, ``'segmap'``, ``'groupmap'``, ``'model'``,
                ``'residual'``, ``'chi'``, ``'background'``, ``'rms'``.
            band: Band identifier, e.g. ``'detection'``, ``'hst_f814w'``.

        Returns:
            numpy.ndarray: Pixel data for the requested image.
        """
        if self.type == 'mosaic':
            image = self.data[imgtype]
        elif (imgtype in ('segmap', 'groupmap')) & (band != 'detection'):
            image = self.data[band][imgtype]
        else:
            image = self.data[band][imgtype].data

        # tsum, mean, med, std = np.nansum(image), np.nanmean(image), np.nanmedian(image), np.nanstd(image)
        self.logger.debug(f'Getting {imgtype} image for {band}')# ( {tsum:2.2f} / {mean:2.2f} / {med:2.2f} / {std:2.2f} )')
        return image

    def get_psfmodel(self, band, coord=None):
        """Load and return the Tractor PSF model for a given band.

        Selects the spatially nearest PSF from ``psfcoords`` / ``psflist``
        stored in ``self.data[band]``. Falls back to the single PSF when
        only one is available. Supports both ``.psf`` (PsfEx) and ``.fits``
        (PixelizedPSF) file formats. A PsfEx model is evaluated once, at
        ``coord`` (see ``_psfex_eval_position``), and returned as a constant
        ``PixelizedPSF``: on its own grid (keeping ``sampling``) if that is
        finer than the image, else resampled onto the image grid. If ``conf.RENORM_PSF`` is
        set the PSF image is renormalized before returning.

        Args:
            band: Band identifier. Must not be ``'detection'``.
            coord: ``astropy.coordinates.SkyCoord`` used to pick the nearest
                PSF when multiple positions are stored, and at which a
                whole-field PsfEx model is evaluated. If ``None``, falls back
                to ``self.position``.

        Returns:
            tractor.psf.PixelizedPSF: The PSF model ready to pass to a Tractor
                ``Image``.
        """
        # If you run models on a brick/mosaic **or reconstruct** one, I'll always grab the one nearest the center
        # If you run models on a group, I'll always grab the one nearest to the center of the group
        if band == 'detection':
            self.logger.warning('Detection bands do not have PSFs!')
            return
        if self.type == 'mosaic':
            psfcoords, psflist = self.data['psfcoords'], self.data['psflist']
        else:
            psfcoords, psflist = self.data[band]['psfcoords'], self.data[band]['psflist']

        if np.any(psfcoords == 'none'): # single psf!
            psf_path = psflist
            # Convert bytes to string if needed (HDF5 compatibility)
            try:
                psf_path = psf_path.decode('utf-8')
            except (AttributeError, UnicodeDecodeError):
                pass  # Already a string or not decodeable
            self.logger.debug(f'Found a constant PSF for {band}.')
        elif np.size(psfcoords) == 1:
            self.logger.debug(f'{band} has only a single PSF! Coordinates ignored.')
            psf_path = psflist[0]
            # Convert bytes to string if needed (HDF5 compatibility)
            try:
                psf_path = psf_path.decode('utf-8')
            except (AttributeError, UnicodeDecodeError):
                pass  # Already a string or not decodeable
        else:
            if coord is None:
                if self.type != 'group':
                    self.logger.debug(f'{band} has mutliple PSFs but no coordinates supplied. Picking the nearest.')
                coord = self.position
            
            # find nearest to coord
            psf_idx, d2d, __ = coord.match_to_catalog_sky(psfcoords, 1)
            d2d = d2d[0]
            self.logger.debug(f'Found the nearest PSF for {band} {d2d.to(u.arcmin)} away.')
            psf_path = psflist[psf_idx]
            # Convert bytes to string if needed (HDF5 compatibility)
            try:
                psf_path = psf_path.decode('utf-8')
            except (AttributeError, UnicodeDecodeError):
                pass  # Already a string or not decodeable
            # Reformat PSF filename to use zero-padded numbers (e.g., gp000123.fits)
            try:
                num = int(psf_path.split('gp')[-1].split('.fits')[0])
                psf_path = psf_path.replace(str(num), f'{num:06}')  
            except (ValueError, IndexError):
                pass  # Filename doesn't match expected pattern

        # Load PSF model from file
        if psf_path.endswith('.psf'):
            # Try loading as PsfEx format first
            try:
                psfex = _load_psfex(psf_path)
                # Hand Tractor the PSF evaluated HERE, as a constant: a
                # PixelizedPsfEx left to vary would be evaluated at cutout-local
                # pixels as if they were the frame PsfEx was fitted in, and for
                # PSF_SAMP != 1 Tractor convolves galaxies with the constant
                # basis image alone (psf.py _getOversampledFourierTransform
                # samples self.img), so they would miss the variation that
                # point sources get. Groups are far smaller than the scale the
                # polynomial varies on.
                xy = _psfex_eval_position(
                    psfex.psfex, band, self.position if coord is None else coord,
                    whole_field=np.any(psfcoords == 'none'), logger=self.logger)
                psfmodel = psfex.constantPsfAt(*xy)
                if psfmodel.sampling > 1.:
                    # A model grid COARSER than the image: Tractor's Lanczos
                    # resampling of it does not conserve flux, and the rendered
                    # total swings ~2% peak-to-peak with the source's sub-pixel
                    # phase (1.6-2.3% at PSF_SAMP = 1.09, FWHM 3-5 pix). Resample
                    # once onto the image grid and fit with that sampling-1 stamp,
                    # which is flux-stable, rescaled to the model's own total (the
                    # grid sum x PSF_SAMP^2 Riemann estimate) since the one-off
                    # resampling itself loses ~1%. A finer grid (PSF_SAMP < 1,
                    # undersampled data) stays with Tractor: flux-stable there, and
                    # it keeps the sub-pixel shape a native stamp would lose.
                    total = float(np.nansum(psfmodel.img)) * float(psfmodel.sampling) ** 2
                    stamp = native_psf_stamp(psfmodel)
                    psfmodel = PixelizedPSF(stamp * np.float32(total / float(np.nansum(stamp))))
                self.logger.debug(f'PSF model for {band} is PixelizedPsfEx (PSF_SAMP = '
                                  f'{psfex.sampling}), evaluated at X_IMAGE, Y_IMAGE = '
                                  f'({xy[0]:.1f}, {xy[1]:.1f}).')

            except (ValueError, RuntimeError) as e:
                # Fall back to generic pixelized PSF format
                self.logger.debug(f'PsfEx loading failed ({e}), trying PixelizedPSF...')
                psfmodel = PixelizedPSF(_load_psf_array(psf_path).copy())
                self.logger.debug(f'PSF model for {band} identified as PixelizedPSF.')

        elif psf_path.endswith('.fits'):
            # .copy() because the cached array is shared and RENORM_PSF mutates it
            psfmodel = PixelizedPSF(_load_psf_array(psf_path).copy())
            self.logger.debug(f'PSF model for {band} identified as PixelizedPSF.')

        else:
            # Falling through leaves psfmodel unbound: an UnboundLocalError below,
            # or a silently stale model. Fail loudly with the offending path.
            raise ValueError(f'Unrecognized PSF file format for {band}: {psf_path}')

        if conf.RENORM_PSF is not None:
            img = psfmodel.img
            # The sum Tractor renders on the image grid, which for a stamp on its
            # own grid (PsfEx PSF_SAMP != 1) is not the stamp's sum. For sampling 1
            # the patch at an integer position IS the stamp.
            stamp_sum = float(np.nansum(psfmodel.getPointSourcePatch(0, 0).patch))
            if not np.isfinite(stamp_sum) or stamp_sum <= 0:
                raise ValueError(f'{band} PSF stamp sums to {stamp_sum}; cannot renormalise.')
            aper_corr = conf.RENORM_PSF / stamp_sum
            psfmodel.img = img * aper_corr
            # Whatever flux fell outside the stamp is now folded into the fitted
            # fluxes as an implicit aperture correction. Record it so it is
            # recoverable, and say so once per band rather than ~30 times a group.
            self.psf_aperture_correction = getattr(self, 'psf_aperture_correction', {})
            if band not in self.psf_aperture_correction:
                self.psf_aperture_correction[band] = aper_corr
                self.logger.warning(
                    f'{band}: PSF stamp sums to {stamp_sum:.6f}; renormalising to '
                    f'{conf.RENORM_PSF}. Fluxes in this band carry an implicit '
                    f'aperture correction of {aper_corr:.6f}.')

        return psfmodel

    def psf_varies(self, band):
        """Whether a band's single whole-field PSF varies with position.

        True only for a single ``.psf`` file whose polynomial varies across
        this band's mosaic (``_psfex_mosaic_range``). Such a PSF differs from
        group to group although ``psfcoords`` is ``'none'``, so anything that
        renders or corrects many groups at once must look it up per group,
        exactly as for a PSF grid.

        Args:
            band: Band identifier.

        Returns:
            bool
        """
        if band == 'detection':
            return False
        if self.type == 'mosaic':
            psfcoords, psf_path = self.data['psfcoords'], self.data['psflist']
        else:
            psfcoords, psf_path = self.data[band]['psfcoords'], self.data[band]['psflist']
        if not np.any(psfcoords == 'none'):
            return False
        try:
            psf_path = psf_path.decode('utf-8')
        except (AttributeError, UnicodeDecodeError):
            pass
        if not str(psf_path).endswith('.psf'):
            return False
        try:
            psfex = _load_psfex(str(psf_path))
        except (ValueError, RuntimeError):
            return False
        return _psfex_mosaic_range(psfex.psfex, band, self.logger) is not None

    def _overlay_catalog(self, ax, band, catalog_band='detection',
                         catalog_imgtype='science', marker=True):
        """Overlay detection-catalog positions on a plot axis.

        Single implementation of a block that had been copy-pasted to five call
        sites in ``plot_image`` and had drifted between them.

        Args:
            ax: Matplotlib axis to draw on.
            band: Band whose WCS maps sky positions to pixels.
            catalog_band: Band of the catalog to overlay. Defaults to ``'detection'``.
            catalog_imgtype: Image type key of that catalog. Defaults to ``'science'``.
            marker: If True, draw a circle per source on non-group images. Groups
                always get an annotated crosshair instead.
        """
        if catalog_band not in self.catalogs:
            return
        if catalog_imgtype not in self.catalogs[catalog_band]:
            return
        catalog = self.catalogs[catalog_band][catalog_imgtype]
        if len(catalog) == 0:
            return
        coords = SkyCoord(catalog['ra'], catalog['dec'])
        xs, ys = self.wcs[band].world_to_pixel(coords)
        if self.type == 'group':
            for source_id, x, y in zip(catalog['id'], xs, ys):
                ax.annotate(source_id, (x, y), (x-2, y-4), color='r', alpha=0.8,
                            fontsize=10, horizontalalignment='right')
                ax.hlines(y, x-5, x-2, color='r', alpha=0.8, lw=1)
                ax.vlines(x, y-5, y-2, color='r', alpha=0.8, lw=1)
        elif marker:
            ax.scatter(xs, ys, fc='none', ec='r', linewidths=1, marker='o', s=15)

    def set_image(self, image, imgtype=None, band=None):
        """Store a pixel array under the given image type and band.

        For mosaics, assigns directly to ``self.data[imgtype]``. For
        brick/group images, sets the ``.data`` attribute on an existing
        ``Cutout2D``; if the key is absent a new ``Cutout2D`` is created
        with the same shape as the science image.

        Args:
            image: numpy.ndarray of pixel values to store.
            imgtype: Image type key, e.g. ``'background'``, ``'rms'``,
                ``'model'``, ``'residual'``, ``'chi'``.
            band: Band identifier. Ignored for mosaics.
        """
        if self.type == 'mosaic':
            self.data[imgtype] = image

        else:
            if imgtype in self.data[band]:
                self.data[band][imgtype].data = image
            else:
                self.data[band][imgtype] = Cutout2D(np.zeros_like(self.data[band]['science'].data), self.position, self.buffsize, wcs=self.wcs[band], mode='partial')
                self.data[band][imgtype].data = image

        self.logger.debug(f'Setting {imgtype} image for {band} (sum = {np.nansum(image):2.5f})')


    def set_property(self, value, property, band=None):
        """Store a scalar property for a band.

        For mosaics, stores in ``self.properties[property]``. For
        bricks/groups, stores in ``self.properties[band][property]``.

        Args:
            value: Scalar value to store.
            property: Property key string, e.g. ``'rms'``, ``'background'``,
                ``'mean'``, ``'median'``, ``'clipped_rms'``.
            band: Band identifier. Ignored for mosaics.
        """
        if self.type == 'mosaic':
            self.properties[property] = value

        else:
            self.properties[band][property] = value

    def get_property(self, property, band=None):
        """Retrieve a scalar property for a band.

        Args:
            property: Property key string, e.g. ``'rms'``, ``'background'``,
                ``'mean'``, ``'clipped_rms'``, ``'backtype'``.
            band: Band identifier. Ignored for mosaics.

        Returns:
            The stored property value.
        """
        if self.type == 'mosaic':
            return self.properties[property]
        else:
            return self.properties[band][property]

    def get_wcs(self, band=None, imgtype='science'):
        """Return the WCS object for a given band and image type.

        For mosaics, returns the single ``self.wcs``. For bricks/groups,
        returns the WCS embedded in the ``Cutout2D`` stored at
        ``self.data[band][imgtype]``.

        Args:
            band: Band identifier. Ignored for mosaics.
            imgtype: Image type whose ``Cutout2D`` carries the desired WCS.
                Defaults to ``'science'``.

        Returns:
            astropy.wcs.WCS: The WCS object for the requested image.
        """
        if self.type == 'mosaic':
            return self.wcs

        else:
            return self.data[band][imgtype].wcs


    def estimate_background(self, image=None, band=None, imgtype='science'):
        """Estimate a 2-D background model using SEP.

        The mesh is taken from ``BACK_BW``/``BACK_BH``/``BACK_FW``/``BACK_FH``
        for the detection image, and from ``SUBTRACT_BW``/``SUBTRACT_BH``/
        ``SUBTRACT_FW``/``SUBTRACT_FH`` for photometric bands -- the split the
        config file and the documentation have always described. Stores the 2-D
        background array as ``imgtype='background'``, the RMS map as
        ``imgtype='rms'``, and the global scalars via ``set_property``.

        Args:
            image: Pixel array to estimate background from. If ``None``,
                uses ``self.get_image(imgtype, band)``.
            band: Band identifier. If ``None``, behaviour depends on
                ``self.type``.
            imgtype: Image type key used to fetch the image when ``image``
                is ``None``. Defaults to ``'science'``.

        Returns:
            sep.Background: The SEP background object (background map and
                global statistics accessible via ``.back()`` and
                ``.globalrms``).
        """
        if image is None:
            image = self.get_image(imgtype, band)
        background = sep_background(image, band)

        self.set_image(background.back(), imgtype='background', band=band)
        self.set_image(background.rms(), imgtype='rms', band=band)
        self.set_property(background.globalrms, 'rms', band)
        self.set_property(background.globalback, 'background', band)

        return background


    def _extract(self, band='detection', imgtype='science', wgttype='weight', masktype='mask', background=None):
        """Run SEP source extraction on the specified image.

        Builds the noise array from ``wgttype`` when enabled via
        ``conf.USE_DETECTION_WEIGHT``. The ``masktype`` image is loaded when
        either ``conf.USE_DETECTION_MASK`` or ``conf.APPLY_DETECTION_MASK`` is
        set; the former hands it to SEP so masked pixels are ignored during
        detection and deblending, while the latter FLAGS sources whose centroid
        lands on a masked pixel, in ``MASK_FLAG_COLUMN``. Flagged sources are kept
        in the catalog with their full detection block and are dropped later, at
        grouping, so they are never modelled and carry NaN photometry. The two are
        independent, so post-detection-only masking leaves detection untouched.

        Args:
            band: Band identifier to extract from. Defaults to
                ``'detection'``.
            imgtype: Image type key for the science pixel array. Defaults
                to ``'science'``.
            wgttype: Image type key for the weight map used to derive
                per-pixel variance. Defaults to ``'weight'``.
            masktype: Image type key for the binary mask. Defaults to
                ``'mask'``.
            background: Scalar or 2-D array to subtract before extraction.
                If ``None``, no subtraction is applied.

        Returns:
            tuple[astropy.table.Table, numpy.ndarray]:
                ``(catalog, segmap)`` — the SEP source table and the
                integer segmentation map with one label per detected source.
                The catalog is empty only if nothing was detected; masked
                sources are flagged, not removed.

        Raises:
            RuntimeError: If a required weight or mask image is missing.
        """
        err = None
        mask = None
        image = self.get_image(imgtype, band) # these are cutouts, remember.

        if conf.USE_DETECTION_WEIGHT:
            try:
                wgt = self.data[band][wgttype].data
                # weight is inverse variance, so this is sigma -- it goes to
                # SEP's err=, not var= (SEP would take sqrt of a var= array).
                err = np.where(wgt>0, 1/np.sqrt(wgt), 0)
            except (KeyError, AttributeError):
                raise RuntimeError(f'Weight image "{wgttype}" not found for band {band}!')
        # Load the mask if either stage needs it. `mask` is what goes to SEP and
        # stays None unless masking *before* detection; `postmask` is used after.
        postmask = None
        if conf.USE_DETECTION_MASK or conf.APPLY_DETECTION_MASK:
            try:
                postmask = self.data[band][masktype].data
            except (KeyError, AttributeError):
                raise RuntimeError(f'Mask image "{masktype}" not found for band {band}!')
        if conf.USE_DETECTION_MASK:
            mask = postmask

        # Deal with background
        if background is None:
            background = 0
        elif not np.isscalar(background):
            assert np.shape(background)==np.shape(image), f'Background {np.shape(background)} does not have the same shape as image {np.shape(image)}!'

        # Grab the convolution filter
        convfilt = None
        if conf.FILTER_KERNEL is not None:
            convfilt = get_detection_kernel(conf.FILTER_KERNEL)

        # Do the detection
        self.logger.debug(f'Detection will be performed with thresh = {conf.THRESH}')
        kwargs = dict(err=err, mask=mask, minarea=conf.MINAREA, filter_kernel=convfilt, 
                filter_type=conf.FILTER_TYPE, segmentation_map=True, 
                clean = conf.CLEAN, clean_param = conf.CLEAN_PARAM,
                deblend_nthresh=conf.DEBLEND_NTHRESH, deblend_cont=conf.DEBLEND_CONT)
        sep.set_extract_pixstack(conf.PIXSTACK_SIZE)
        tstart = time.time()
        catalog, segmap = sep.extract(image-background, conf.THRESH, **kwargs)

        if len(catalog) == 0:
            # An empty brick is normal at a survey edge or in a masked region, and
            # build_bricks already keeps a skiplist for it. This used to call
            # sys.exit(), which raises SystemExit -- a BaseException that
            # IGNORE_FAILURES cannot catch, killing the whole multi-brick loop.
            self.logger.warning('No objects found -- returning an empty catalog. '
                                'Check the overlap of this mosaic with this brick.')
            return Table(catalog), segmap

        self.logger.info(f'Detection found {len(catalog)} sources. ({time.time()-tstart:2.2}s)')
        catalog = Table(catalog)
        catalog['theta'].unit = u.rad       # from the image x axis, counter-clockwise

        # Flag masked sources; do NOT delete them. They used to be culled here by
        # clean_catalog, which dropped the rows AND zeroed their segments before ids
        # were assigned -- so a masked source ended up with no id, no position and no
        # row at all, the survivors were renumbered to a dense 1..N, and a catalog
        # made under one mask could not be reconciled with one made under another.
        # Between 22 and 39 percent of rows were disappearing this way. They now keep
        # their full SEP detection block and are excluded later, at grouping, so they
        # are still never modelled and the groups that do run are unchanged.
        catalog[MASK_FLAG_COLUMN] = np.zeros(len(catalog), dtype=np.int8)
        if conf.APPLY_DETECTION_MASK & (postmask is not None):
            xpix = np.round(np.asarray(catalog['x'])).astype(int)
            ypix = np.round(np.asarray(catalog['y'])).astype(int)
            flagged = np.asarray(postmask)[ypix, xpix].astype(bool)
            catalog[MASK_FLAG_COLUMN] = flagged.astype(np.int8)
            self.logger.info(f'Detection mask flagged {int(flagged.sum())} of {len(catalog)} '
                             f'sources. They keep their detection rows and are not modelled.')
            if flagged.all():
                self.logger.warning('Every detection falls within the detection mask -- '
                                    'the catalog is kept but nothing will be modelled. May be OK.')
        elif conf.APPLY_DETECTION_MASK & (postmask is None):
            raise RuntimeError('Cannot apply detection mask when there is no mask supplied!')

        return catalog, segmap

    def estimate_properties(self, band=None, imgtype='science'):
        """Compute and cache basic image statistics for a band.

        Returns cached values when already computed. Otherwise performs
        sigma-clipped statistics on non-zero pixels (full ``nanmean`` /
        ``nanstd`` for mosaics) and stores results via ``set_property``.

        Args:
            band: Band identifier. If ``None``, behaviour depends on
                ``self.type``.
            imgtype: Image type key to compute statistics from. Defaults
                to ``'science'``.

        Returns:
            tuple[float, float, float]: ``(mean, median, rms)`` of the
                pixel distribution after sigma clipping.
        """
        self.logger.debug(f'Estimating properties for {band}...')
        # Try to retrieve cached statistics, compute if not available
        try:
            mean = self.get_property('mean', band)
            median = self.get_property('median', band)
            rms = self.get_property('clipped_rms', band)
            return mean, median, rms
        except (KeyError, AttributeError):
            # Properties not yet computed, calculate now
            image = self.get_image(imgtype, band)
            if self.type == 'mosaic':
                cleanimage = image[image!=0]
                mean = np.nanmean(cleanimage)
                median = np.nanmedian(cleanimage)
                rms = np.nanstd(cleanimage)
                del cleanimage
            else:
                mean, median, rms = sigma_clipped_stats(image[image!=0])
            self.logger.debug(f'Estimated stats of \"{imgtype}\" image (@3 sig)')
            self.logger.debug(f'    Mean:   {mean:2.3f}')
            self.logger.debug(f'    Median: {median:2.3f}')
            self.logger.debug(f'    RMS:    {rms:2.3f}')

            self.set_property(mean, 'mean', band)
            self.set_property(median, 'median', band)
            self.set_property(rms, 'clipped_rms', band)
            return mean, median, rms

    def generate_weight(self, band=None, imgtype='science', overwrite=False):
        """Generate an inverse-variance weight map from the image RMS.

        Uses the global clipped RMS (computed by ``estimate_properties`` if
        not already cached) to fill a uniform weight image
        ``1 / rms**2``. Stores the result via ``set_image(..., 'weight')``.

        Args:
            band: Band identifier.
            imgtype: Image type used to determine the array shape and to
                compute RMS when not cached. Defaults to ``'science'``.
            overwrite: If ``False``, raises ``RuntimeError`` when a weight
                image already exists. Defaults to ``False``.

        Returns:
            numpy.ndarray: The generated weight map.

        Raises:
            RuntimeError: If a weight image already exists and
                ``overwrite=False``.
        """
        # Try to use cached RMS, compute if not available
        try:
            rms = self.get_property('clipped_rms', band)
        except (KeyError, AttributeError):
            __, __, rms = self.estimate_properties(band, imgtype)
        image = self.get_image(imgtype, band)
        if ('weight' in self.data[band].keys()) and not overwrite:
            raise RuntimeError('Cannot overwrite existing weight (overwrite=False)')
        weight = np.ones_like(image) * np.where(rms>0, 1/rms**2, 0)
        self.set_image(weight, 'weight', band)

        return weight

    def generate_mask(self, band=None, imgtype='weight', overwrite=False):
        """Generate a binary mask from zero-weight pixels.

        Creates a boolean mask where pixels equal to zero in the
        ``imgtype`` image are flagged as masked. Stores the result via
        ``set_image(..., 'mask')``.

        Args:
            band: Band identifier.
            imgtype: Image type to derive the mask from. Defaults to
                ``'weight'``.
            overwrite: If ``False``, raises ``RuntimeError`` when a mask
                already exists. Defaults to ``False``.

        Returns:
            numpy.ndarray: Boolean mask array (``True`` = masked pixel).

        Raises:
            RuntimeError: If a weight image already exists and
                ``overwrite=False``.
        """

        image = self.get_image(imgtype, band)
        if ('mask' in self.data[band].keys()) and not overwrite:
            raise RuntimeError('Cannot overwrite existing mask (overwrite=False)')
        mask = image == 0
        self.set_image(mask, 'mask', band)

        return mask

    def get_background(self, band=None):
        """Return the background value or array for a band.

        Dispatches on the ``'backtype'`` property: returns the scalar global
        background for ``'flat'`` backgrounds, or the 2-D background image
        for ``'variable'`` backgrounds.

        Args:
            band: Band identifier.

        Returns:
            float or numpy.ndarray or None: Scalar global background level,
                or a 2-D array matching the image shape.
        """
        if self.get_property('backtype', band=band) == 'flat':
            return self.get_property('background', band=band)
        elif self.get_property('backtype', band=band) == 'variable':
            return self.get_image(band=band, imgtype='background')

    def _staged_data(self, band, data_imgtype='science'):
        """Return the pixel array as Tractor sees it: a copy, NaN-zeroed, sky removed.

        stage_images and build_residual_image MUST agree on this, or every residual
        and chi image is offset by the background and every chisq the decision tree
        reads is wrong. One implementation, two callers.

        Args:
            band: Band identifier.
            data_imgtype: Image type key for the science array.

        Returns:
            tuple: ``(data, nan_mask)`` -- the prepared array, and the NaN mask of the
                ORIGINAL array (needed to zero the corresponding weights, since the
                NaNs have been replaced by then).
        """
        data = self.get_image(band=band, imgtype=data_imgtype).copy()
        nan_data = np.isnan(data)
        data[nan_data] = 0

        # The sky is pinned at ConstantSky(0) and frozen, so any pedestal left in the
        # data has nowhere to go but into the source fluxes. This flag was previously
        # honoured only by detection and by the diagnostic plots, which is why the
        # plots looked right while the fit did not.
        try:
            if self.get_property('subtract_background', band=band):
                background = self.get_background(band)
                if background is not None:
                    data = data - background
        except KeyError:
            pass    # band has no background configured; nothing to subtract

        return data, nan_data

    def stage_images(self, bands=None, data_imgtype='science'):
        """Build Tractor ``Image`` objects for each requested band.

        Loads the science pixel array, inverse-variance weight map, and
        mask, then constructs a ``tractor.Image`` with the nearest PSF model
        and an astrometric WCS. For group types, pixels outside the group
        boundary are masked before constructing the image. Results are stored
        in ``self.images`` (an ``OrderedDict`` keyed by band). Bands where
        all weight pixels are zero are silently skipped.

        Args:
            bands: List of band identifiers to stage. If ``None``, uses all
                bands returned by ``self.get_bands()``. ``'detection'`` is
                always removed.
            data_imgtype: Image type key to use as the data pixel array.
                Defaults to ``'science'``.
        """
        if bands is None:
            bands = self.get_bands()
        elif np.isscalar(bands):
            bands = [bands,]
        if 'detection' in bands:
            bands.remove('detection')

        self.images = OrderedDict()

        self.logger.debug(f'Staging images for The Tractor... (image --> {data_imgtype})')
        for band in bands:
            psfmodel = self.get_psfmodel(band=band)

            # copy, don't alias: get_image hands back the live Cutout2D array, and
            # stage_images runs again on every decision-tree stage, so an in-place
            # edit here would accumulate across stages
            data, nan_data = self._staged_data(band, data_imgtype)

            weight = self.get_image(band=band, imgtype='weight').copy()
            masked = self.get_image(band=band, imgtype='mask').copy()
            if self.type == 'group':
                # Mask pixels outside this group to prevent contamination
                try:
                    # the map stores (y, x), i.e. (row, col) -- name them that way
                    gy, gx = self.get_image(band=band, imgtype='groupmap')[self.group_id]
                    filler = np.ones(masked.shape, dtype=bool)
                    filler[gy, gx] = False
                    masked[filler] = 1
                    del filler
                except (KeyError, IndexError) as e:
                    self.logger.debug(f'Failed to mask group {self.group_id} in band {band} ({e}). Continuing...')
            # `nan_data` is the NaN mask of the ORIGINAL science array. Testing
            # np.isnan(data) here was dead code -- the NaNs had already been zeroed
            # above -- so pixels with no data were being given their full weight and
            # fitted as genuine zero-flux measurements.
            weight[nan_data | (masked==1) | ~np.isfinite(masked)] = 0

            # ensure that there are no nans in data or weight
            data[~np.isfinite(data)] = 0
            weight[~np.isfinite(weight)] = 0
            
            # Sanity check: ensure weights are reasonable to prevent numerical issues
            max_weight = np.max(weight)
            if max_weight > 1e10:
                self.logger.warning(f'{band}: Extremely large weights detected (max={max_weight:.2e}), capping at 1e10')
                weight = np.clip(weight, 0, 1e10)

            if np.sum(weight) == 0:
                self.logger.debug(f'All weight pixels in {band} are zero! Skipping this band.')
                continue

            self.images[band] = Image(
                data=data,
                invvar=weight,
                psf=psfmodel,
                wcs=read_wcs(self.get_wcs(band=band, imgtype=data_imgtype)),
                photocal=FluxesPhotoCal(band),
                sky=ConstantSky(0)
            )
            self.logger.debug(f'  ✓ {band}')

    def _position_step(self, bands):
        """Resolve the position finite-difference step for a fit over ``bands``.

        Reads ``conf`` at call time rather than the brick's pinned config, so an
        existing brick picks up the current setting. ``'auto'`` resolves over the pixel
        scales of ``bands``, which the fitting hooks restrict to the bands actually
        staged in ``self.images``; ``'detection'`` is never counted, since it is not a
        fitted band. The position is one parameter shared across bands, so the finest
        band sets the step.

        Args:
            bands: Band identifiers to resolve over. Bands without a pixel scale on
                this object are ignored.

        Returns:
            tuple: ``(settings, resolved)`` from
            :func:`~farmer.utils.position_step_settings` and
            :func:`~farmer.utils.resolve_position_step`.

        Raises:
            ValueError: An invalid config value, or ``'auto'`` with no band to
                resolve against.
        """
        settings = position_step_settings(conf)
        scales = {band: self.pixel_scales[band] for band in bands
                  if band != 'detection' and band in self.pixel_scales}
        resolved = resolve_position_step(settings['pos_step'], settings['pixfrac'], scales)
        return settings, resolved

    def _position_step_cards(self, bands):
        """Catalogue header cards for the position step, resolved over ``bands``.

        With ``'auto'`` this is the brick-level minimum; a group that dropped a
        zero-weight band may have used a coarser step. Records the configuration in
        effect when the catalogue is written, as ``provenance_header`` does.
        """
        settings, resolved = self._position_step(bands)
        return position_step_header(settings, resolved)

    def update_models(self, bands=None, data_imgtype='science', existing_catalog=None):
        """Transfer morphology from an existing catalog and extend fluxes to new bands.

        For each source in the current detection catalog, copies the fitted
        model from ``existing_catalog`` and either carries forward the
        existing flux or computes a zero-point-corrected average flux for
        bands not previously measured. Applies photometric priors via
        ``set_priors``.

        Args:
            bands: List of band identifiers to include. If ``None``, uses
                all bands from ``self.get_bands()``. ``'detection'`` is
                always removed.
            data_imgtype: Unused; reserved for future use. Defaults to
                ``'science'``.
            existing_catalog: ``OrderedDict`` of source-id → Tractor model
                to copy morphology from. If ``None``, uses
                ``self.existing_model_catalog``.
        """
        if bands is None:
            bands = self.get_bands()
        elif np.isscalar(bands):
            bands = [bands,]

        if 'detection' in bands:
            bands.remove('detection')

        # Trackers
        self.logger.debug(f'Updating models for group #{self.group_id}')

        if existing_catalog is None:
            existing_catalog = self.existing_model_catalog

        # Position finite-difference step, resolved once over the bands this fit stages.
        # The deepcopy below carries whatever step the model had at the modelling stage,
        # and with 'auto' the staged bands may differ now, so it is set again explicitly.
        fitted_bands = [band for band in bands if band in self.images]
        pos_settings, pos_step = self._position_step(fitted_bands)
        self.logger.debug(describe_position_step(pos_settings, pos_step))

        for src in self.catalogs[self.catalog_band][self.catalog_imgtype]:

            source_id = src['id']
            model_type = existing_catalog[source_id].name
            self.logger.debug(f'Source #{source_id} ({model_type})')

            # add new bands using average (zpt-corr) fluxes as guesses
            existing_bands = np.array(existing_catalog[source_id].brightness.getParamNames())
            existing_fluxes = np.array(existing_catalog[source_id].brightness.getParams())
            existing_zpt = np.array([conf.BANDS[band]['zeropoint'] for band in existing_bands])

            fluxes = OrderedDict()
            filler = {}
            for band in bands:
                if band not in existing_bands:
                    zpt = conf.BANDS[band]['zeropoint']
                    conv_fluxes = existing_fluxes * 10**(-0.4 * (existing_zpt - zpt))
                    avg_flux = np.mean(conv_fluxes)
                    # Ensure positive flux for numerical stability
                    fluxes[band] = max(avg_flux, 1e-6) if np.isfinite(avg_flux) else 1e-6
                    filler[band] = 0
                else:
                    existing_flux = existing_fluxes[existing_bands==band][0]
                    # Ensure positive flux for numerical stability
                    fluxes[band] = max(existing_flux, 1e-6) if np.isfinite(existing_flux) else 1e-6
                    filler[band] = 0
            self.model_catalog[source_id] = copy.deepcopy(existing_catalog[source_id])
            self.model_catalog[source_id].brightness =  Fluxes(**fluxes, order=list(fluxes.keys()))
            self.model_catalog[source_id].variance.brightness =  Fluxes(**filler, order=list(filler.keys()))

            # update priors and the position step
            self.model_catalog[source_id] = set_priors(self.model_catalog[source_id], self.phot_priors,
                                                       prior_pos_on_sky=pos_settings['prior_pos_on_sky'])
            self.model_catalog[source_id] = set_position_step(self.model_catalog[source_id], pos_step.step)
    
    def _seed_composite(self, source_id, guess_radius, axis_ratio, pa, bounds_from):
        """Choose starting shapes and fracDev for a composite, breaking the symmetry.

        A composite used to start with both components at the SAME shape (the raw
        SExtractor moments) and fracDev = 0.5. That is an exactly symmetric point:
        two identical profiles weighted 50/50, so the likelihood is stationary under
        exchanging them and the gradient separating exp from dev is ~0 by
        construction. The optimiser has no preferred direction, declares convergence
        after a step or two, and the source is left sitting at fracDev = 0.500.

        Composites are only ever reached at stage 5, after ExpGalaxy (stage 3) and
        DevGalaxy (stage 4) have each been fully fit and stored, so the information
        needed to start asymmetrically already exists. Use it.

        Args:
            source_id: Source identifier, used to look up the earlier fits.
            guess_radius: Moment-based radius in arcsec, used only as a fallback.
            axis_ratio: Moment-based axis ratio, used only as a fallback.
            pa: Moment-based position angle in degrees, used only as a fallback.
            bounds_from: An ``EllipseESoft`` whose ``lowers``/``uppers`` to copy.

        Returns:
            tuple: ``(shape_exp, shape_dev, soft_fracdev)`` ready to hand to
                ``FixedCompositeGalaxy``.
        """
        tracker = self.model_tracker.get(source_id, {})

        def _apply_bounds(shape):
            shape.lowers = list(bounds_from.lowers)
            shape.uppers = list(bounds_from.uppers)
            return shape

        def _clone(shape):
            # rebuild from values rather than relying on tractor's copy semantics
            return _apply_bounds(EllipseESoft(shape.logre, shape.ee1, shape.ee2))

        # If this source has already been fit as a composite at an earlier stage
        # (the decision tree runs one final stage after everything is solved),
        # continue from there rather than restarting from the single-component fits.
        for stage in sorted((k for k in tracker if isinstance(k, (int, np.integer))),
                            reverse=True):
            prior = (tracker.get(stage) or {}).get('model')
            if isinstance(prior, FixedCompositeGalaxy):
                return (_clone(prior.shapeExp), _clone(prior.shapeDev),
                        prior.fracDev.getValue())

        exp_fit = (tracker.get(COMPOSITE_EXP_STAGE) or {}).get('model')
        dev_fit = (tracker.get(COMPOSITE_DEV_STAGE) or {}).get('model')

        if exp_fit is not None and hasattr(exp_fit, 'shape'):
            shape_exp = _clone(exp_fit.shape)
        else:
            shape_exp = _apply_bounds(
                EllipseESoft.fromRAbPhi(guess_radius, axis_ratio, pa))

        if dev_fit is not None and hasattr(dev_fit, 'shape'):
            shape_dev = _clone(dev_fit.shape)
        else:
            # No dev fit to lean on: break the tie by making the deV component more
            # concentrated, which is the physically expected direction. Arbitrary,
            # but anything is better than starting the two components identical.
            shape_dev = _apply_bounds(EllipseESoft.fromRAbPhi(
                max(guess_radius / 2., 0.1), axis_ratio, pa))

        # fracDev from the relative quality of the two fits. tractor weights the dev
        # component by f and exp by (1 - f), so the BETTER dev fit (lower chi2) must
        # give the HIGHER fracDev -- hence exp_chi2 in the numerator.
        fracdev = 0.5
        try:
            exp_chi2 = tracker[COMPOSITE_EXP_STAGE]['total']['rchisq']
            dev_chi2 = tracker[COMPOSITE_DEV_STAGE]['total']['rchisq']
            total = exp_chi2 + dev_chi2
            if np.isfinite(total) and total > 0:
                fracdev = float(exp_chi2 / total)
        except (KeyError, TypeError, ZeroDivisionError):
            pass

        self.logger.debug(
            f'Source #{source_id}: seeding composite from '
            f'exp(stage {COMPOSITE_EXP_STAGE})/dev(stage {COMPOSITE_DEV_STAGE}) fits, '
            f'reff_exp={np.exp(shape_exp.logre):.3f}" reff_dev={np.exp(shape_dev.logre):.3f}" '
            f'fracDev={fracdev:.3f}')
        return shape_exp, shape_dev, _soften_fracdev(fracdev)

    def stage_models(self, bands=conf.MODEL_BANDS, data_imgtype='science'):
        """Populate ``self.model_catalog`` with initialized Tractor source models.

        For each source in the detection catalog, reads the current model
        type from ``self.model_catalog``, initializes position from sky
        coordinates, estimates initial fluxes from segmap pixel sums,
        computes an elliptical shape from SEP moments, and constructs the
        appropriate Tractor model (``PointSource``, ``SimpleGalaxy``,
        ``ExpGalaxy``, ``DevGalaxy``, ``FixedCompositeGalaxy``,
        ``SersicGalaxy``, or ``SersicCoreGalaxy``). Shape bounds are clamped
        to prevent Ceres failures. Priors are applied via ``set_priors``.

        Args:
            bands: List of band identifiers whose staged images are used for
                flux initialization. Defaults to ``conf.MODEL_BANDS``.
            data_imgtype: Unused; reserved for API symmetry. Defaults to
                ``'science'``.
        """

        if bands is None:
            bands = self.get_bands()
        elif np.isscalar(bands):
            bands = [bands,]

        if 'detection' in bands:
            bands.remove('detection')

        # Trackers
        if hasattr(self, 'group_id'):
            self.logger.debug(f'Staging models for group #{self.group_id}')
        else:
            self.logger.debug(f'Staging models for brick #{self.brick_id}')

        # Position finite-difference step, resolved once over the bands this fit stages
        # (the same set for every source below). stage_images has already run here, so
        # self.images is the final staged set.
        fitted_bands = [band for band in bands if band in self.images]
        pos_settings, pos_step = self._position_step(fitted_bands)
        self.logger.debug(describe_position_step(pos_settings, pos_step))

        for src in self.catalogs[self.catalog_band][self.catalog_imgtype]:

            source_id = src['id']
            if source_id not in self.model_catalog:
                self.logger.debug(f'Source #{source_id} is not in the model catalog! Skipping...')
                continue

            # inital position
            position = RaDecPos(src['ra'], src['dec'])

            # initial fluxes
            # Only use bands that were actually staged (e.g., skip bands with all zero weight pixels)
            staged_bands = [band for band in bands if band in self.images]
            
            # If no bands were staged, skip this source
            if len(staged_bands) == 0:
                self.logger.debug(f'No bands staged for source #{source_id}. Skipping model creation.')
                continue
            qflux = np.zeros(len(staged_bands))
            for j, band in enumerate(staged_bands):
                src_seg = self.data[band]['segmap'][source_id]
                try:
                    flux_sum = np.nansum(self.images[band].data[src_seg[0], src_seg[1]])
                    # Ensure positive flux to prevent Ceres failures
                    # Use small positive value as minimum
                    qflux[j] = max(flux_sum, 1e-6)
                except Exception as e:
                    self.logger.debug(f'Failed to sum flux for source #{source_id} in band {band}: {e}')
                    qflux[j] = 1e-6
            flux = Fluxes(**dict(zip(staged_bands, qflux)), order=staged_bands)

            # initial shapes pa = 90. * u.deg + np.rad2deg(shape.theta) * u.deg
            pa = 90 - np.rad2deg(src['theta'])
            # Validate axis ratio to prevent degenerate shapes
            axis_ratio = src["b"] / src["a"]
            if axis_ratio <= 0 or axis_ratio > 1 or not np.isfinite(axis_ratio):
                self.logger.warning(f'Source #{source_id}: invalid axis_ratio={axis_ratio}, using 0.5')
                axis_ratio = 0.5
            self.logger.debug(f'Source #{source_id}: qflux[0]={qflux[0]}, axis_ratio={axis_ratio}, pa={pa}, theta={src["theta"]}')
            # Use the first available band for pixel scale (or detection if available)
            if 'detection' in self.pixel_scales:
                shape_band = 'detection'
            elif len(staged_bands) > 0:
                shape_band = staged_bands[0]
            else:
                self.logger.debug(f'No bands available for shape calculation for source #{source_id}.')
                continue
            pixscl = self.pixel_scales[shape_band][0].to(u.arcsec).value
            guess_radius = np.sqrt(src['a']*src['b']) * pixscl
            
            # Validate radius to prevent singular matrices
            if guess_radius <= 0 or not np.isfinite(guess_radius):
                self.logger.warning(f'Source #{source_id}: invalid guess_radius={guess_radius}, using 0.5 arcsec')
                guess_radius = 0.5
            # Clamp to reasonable range
            guess_radius = np.clip(guess_radius, 0.1, 10.0)  # 0.1-10 arcsec is reasonable
            
            shape = EllipseESoft.fromRAbPhi(guess_radius, axis_ratio, pa)
            nre = SersicIndex(1) # Just a guess for the seric index
            fluxcore = Fluxes(**dict(zip(staged_bands, np.zeros(len(staged_bands)))), order=staged_bands) # Just a simple init condition

            # Set stricter shape bounds to prevent Ceres failures
            # logre bounds: 0.1 arcsec to 30 arcsec in log space
            shape.lowers = [np.log(0.1), -0.99, -np.inf]  # Prevent axis_ratio < 0.01
            shape.uppers = [np.log(30.0), 0.99, np.inf]   # Prevent axis_ratio > 0.99

            # assign model
            if isinstance(self.model_catalog[source_id], PointSource):
                model = PointSource(position, flux)
                model.name = 'PointSource'
            elif isinstance(self.model_catalog[source_id], SimpleGalaxy):
                model = SimpleGalaxy(position, flux)
            elif isinstance(self.model_catalog[source_id], ExpGalaxy):
                model = ExpGalaxy(position, flux, shape)
            elif isinstance(self.model_catalog[source_id], DevGalaxy):
                model = DevGalaxy(position, flux, shape)
            elif isinstance(self.model_catalog[source_id], FixedCompositeGalaxy):
                # shapeExp and shapeDev are separate parameters, and setParams
                # writes both triplets in one call -- sharing a single object
                # means the dev write clobbers the exp write, silently discarding
                # every shapeExp update. Give each component its own instance.
                # _seed_composite also starts them ASYMMETRICALLY, from the exp and
                # dev fits this source already went through; starting both at the
                # same moment-based shape with fracDev = 0.5 is a stationary point
                # of the likelihood, and the optimiser cannot break the tie.
                shape_exp, shape_dev, soft_fracdev = self._seed_composite(
                    source_id, guess_radius, axis_ratio, pa, bounds_from=shape)
                model = FixedCompositeGalaxy(
                                                position, flux,
                                                SoftenedFracDev(soft_fracdev),
                                                shape_exp, shape_dev)
            elif isinstance(self.model_catalog[source_id], SersicGalaxy):
                model = SersicGalaxy(position, flux, shape, nre)
            elif isinstance(self.model_catalog[source_id], SersicCoreGalaxy):
                model = SersicCoreGalaxy(position, flux, shape, nre, fluxcore)

            self.logger.debug(f'Source #{source_id}: {model.name} model at {position}')
            self.logger.debug(f'               {flux}') 
            if hasattr(model, 'fluxCore'):
                self.logger.debug(f'               {fluxcore}')
            if hasattr(model, 'shape'):
                self.logger.debug(f'               {shape}')

            model = set_priors(model, self.model_priors, prior_pos_on_sky=pos_settings['prior_pos_on_sky'])
            model = set_position_step(model, pos_step.step)
            model.variance = model.copy()
            model.statistics = {}
            self.model_catalog[source_id] = model

    def optimize(self):
        """Run the Tractor optimizer until convergence or ``conf.MAX_STEPS``.

        Installs the configured optimizer (Ceres or Constrained), then
        iterates calling ``self.engine.optimize`` and checking the
        log-likelihood improvement ``dlnp`` against ``conf.DLNP_CRIT``.
        Detects Ceres silent failures (stuck ``dlnp``) and aborts early.
        Stores the final variance vector in ``self.variance`` and records
        the number of steps in ``self.model_tracker``.

        Returns:
            bool: ``True`` if the fit ran without fatal errors (including
                non-convergence); ``False`` if the optimizer raised an
                exception, found no active parameters, had no valid weighted
                pixels, or detected a Ceres silent failure.
        """
        self.engine.optimizer = optimizer()

        # cat = self.engine.getCatalog()
        self.logger.debug('Running engine...')
        tstart = time.time()

        try:
            n_params = len(self.engine.getParams())
        except Exception:
            n_params = None

        if n_params == 0:
            self.logger.error('Optimization skipped: engine has zero active parameters (empty solve state).')
            return False

        has_valid_pixels = False
        try:
            for tim in self.engine.images:
                invvar = getattr(tim, 'invvar', None)
                if invvar is None:
                    has_valid_pixels = True
                    break
                if np.size(invvar) > 0 and np.any(np.isfinite(invvar) & (invvar > 0)):
                    has_valid_pixels = True
                    break
        except Exception:
            has_valid_pixels = True

        if not has_valid_pixels:
            self.logger.error('Optimization skipped: no valid weighted pixels in staged images.')
            return False
        
        if conf.USE_CERES:
            prev_dlnp = None
            stuck_count = 0

        # There used to be a MIN_STEPS floor here, forcing a few optimiser steps
        # before DLNP_CRIT was allowed to end a fit. It existed because composites
        # started symmetrically -- both components on the same shape at fracDev 0.5,
        # an exactly stationary point -- and exited after a step or two with fracDev
        # pinned at 0.500. _seed_composite fixes that at the source by starting the
        # two components from this source's own exp and dev fits, so the floor was
        # guarding a hole that is no longer there while costing extra steps on every
        # stage of the decision tree and making `nstep` unable to report 1 or 2.
        # ConstrainedOptimizer only initialises these in optimize_loop(), which we
        # do not use, so seed them here before the loop below reads them back.
        self.engine.optimizer.hit_limit = False
        self.engine.optimizer.last_step_hit_limit = False

        for i in range(conf.MAX_STEPS):
            # Run one optimization step
            try:
                # shared_params=False: tractor's shared-parameter machinery merges
                # aliased parameter slots, then sizes the design matrix from the
                # columns that actually carry entries (lsqr_optimizer.py:513) while
                # still un-mapping the solution over every parameter (line 656). A
                # source whose derivatives go identically zero -- flux driven to 0,
                # or pushed off the cutout -- contributes no column, and if it is
                # the LAST source in the group the matrix comes back short and the
                # un-map runs off the end: "index N is out of bounds for axis 0
                # with size N". Farmer builds every position/flux/shape per source,
                # so the merge is the identity map and switching it off is inert:
                # the matrix handed to lsqr is byte-identical in every case that
                # did not already crash.
                # `damp`, not `damping`: LsqrOptimizer.optimize takes `damp` and
                # absorbs everything else into **nil, so conf.DAMPING was silently
                # discarded and every fit before this ran undamped. Fits from here
                # on are NOT comparable to runs made before this line was fixed.
                dlnp, X, alpha, var = self.engine.optimize(variance=True, damp=conf.DAMPING,
                                                           shared_params=False)
            except (RuntimeError, ValueError, np.linalg.LinAlgError, IndexError) as e:
                self.logger.exception(f'Optimization failed on step {i+1}: {e}')
                self.logger.error('Failing group due to optimizer exception.')
                return False
            
            # Detect Ceres silent failure: dlnp unchanged means optimization is stuck
            if conf.USE_CERES:
                # Only a fit that has NOT yet converged can be "stuck": an unchanging
                # dlnp that is already below DLNP_CRIT means there is nothing left to
                # improve, which is success, not a Ceres failure.
                converged = dlnp < conf.DLNP_CRIT
                if (not converged) and prev_dlnp is not None and np.abs(dlnp - prev_dlnp) < 1e-5:
                    stuck_count += 1
                    if stuck_count >= 1:  # Fail after first stuck step
                        self.logger.error(f'Optimization stuck on step {i+1}: dlnp={dlnp:2.5f} (unchanged from previous step)')
                        self.logger.error('This indicates Ceres "Residual and Jacobian evaluation failed". Failing group.')
                        return False
                else:
                    stuck_count = 0
                prev_dlnp = dlnp

            if conf.PLOT > 4:
                self.build_all_images(set_engine=False, reconstruct=False, bands=self.engine.bands)
                self.plot_image(tag=f's{self.stage}_n{i}', band=self.engine.bands,
                                    show_catalog=True, imgtype=('science', 'model', 'residual'))

            self.logger.debug(f'   step: {i+1} dlnp: {dlnp:2.5f}')
            if dlnp < conf.DLNP_CRIT:
                break

        self.variance = var

        # A fit can stop moving because it is done, or because the line search ran
        # into a parameter bound: ConstrainedOptimizer.tryUpdates bails with
        # `return 0, 0.` when it cannot take a step without crossing a limit, and
        # dlnp = 0 satisfies DLNP_CRIT just as convergence does. The two are not the
        # same result, and only the optimizer knows which one happened. Farmer sets
        # its own shape bounds (see stage_models), so a genuinely elongated source
        # parked at ee = 0.99 lands here looking perfectly converged.
        hit_limit = bool(getattr(self.engine.optimizer, 'hit_limit', False))
        at_limit = bool(getattr(self.engine.optimizer, 'last_step_hit_limit', False))

        if dlnp < conf.DLNP_CRIT:
            if at_limit:
                self.logger.warning(f'Fit stopped against a parameter limit after {i+1} steps '
                                    f'({time.time()-tstart:2.2f}s) -- dlnp met DLNP_CRIT, but the '
                                    f'final step was clipped to a bound, so this is not convergence.')
            else:
                self.logger.debug(f'Fit converged in {i+1} steps ({time.time()-tstart:2.2f}s)')
        else:
            self.logger.warning(f'Fit did not converge in {i+1} steps ({time.time()-tstart:2.2f}s)')

        # Group-wide, not per-source: the optimizer reports that SOME parameter in
        # the joint fit hit a bound, not which one.
        for source_id in self.model_tracker:
            self.model_tracker[source_id][self.stage]['nstep'] = i+1   # TODO should check this against MAX_STEP in a binary flag output...
            self.model_tracker[source_id][self.stage]['hit_limit'] = int(hit_limit)
            self.model_tracker[source_id][self.stage]['at_limit'] = int(at_limit)

        return True


    def store_models(self):
        """Copy the optimized Tractor catalog back into ``self.model_catalog``.

        Reads the current catalog and variance from ``self.engine``,
        attaches the variance object to each model, and writes the model
        plus its statistics into ``self.model_tracker``. When all sources
        are solved (or at stage 11), also stores the final model and
        cross-references chi-squared statistics from stage 0 into
        ``self.model_catalog[source_id].statistics``.
        """
        self.logger.debug(f'Storing models...')

        cat = self.engine.getCatalog()
        cat_variance = copy.deepcopy(cat)
        cat_variance.setParams(self.variance)

        for i, source_id in enumerate(self.source_ids):
            model, variance = cat[i], cat_variance[i]
            # To store stuff like chi2, bic, residual stats, group chi2
            model.variance = variance
            self.model_tracker[source_id][self.stage]['model'] = model

            self.logger.debug(f'Source #{source_id}: {model.name} model at {model.pos}')
            self.logger.debug(f'               {model.brightness}') 
            if hasattr(model, 'fluxCore'):
                self.logger.debug(f'               {model.fluxcore}')
            if hasattr(model, 'shape'):
                self.logger.debug(f'               {model.shape}')

            if self.solved.all() | (self.stage == PHOTOMETRY_STAGE):
                low_idx = 0
                if self.stage == PHOTOMETRY_STAGE:
                    low_idx = 10
                self.model_catalog[source_id] = model
                self.model_catalog[source_id].group_id = self.group_id
                self.model_catalog[source_id].statistics = self.model_tracker[source_id][self.stage]
                self.model_catalog[source_id].fit_stage = self.stage

                # Snapshot the modelling solution while it exists. Forced photometry
                # measures the same bands again and overwrites every flux and statistic
                # column with its own, and the tracker this lived in is pruned before any
                # catalog is written -- so without this the decision tree's own
                # photometry and chi-squared leave no trace in the delivered catalog.
                # The snapshot rides on the model object, which force_models deepcopies,
                # so it survives into the photometry-stage model.
                if self.stage != PHOTOMETRY_STAGE:
                    self.model_catalog[source_id].model_stage = get_params(model)
                    self.model_catalog[source_id].ps_stage = self._point_source_reference(source_id)
                # Cross-reference the reference-stage chi-squareds onto the final model.
                # NOTE `substat` used to be read in the elif below, outside the loop that
                # binds it: stale on most iterations and an UnboundLocalError whenever the
                # reference stage held no band entry at all.
                # The suffix is `_ref`, not `_nomodel`: for forced photometry the reference
                # stage (10) is a PointSource fit, not a model-free measurement.
                reference = self.model_tracker[source_id][low_idx]
                stats_out = self.model_catalog[source_id].statistics
                for stat, statval in reference.items():
                    if not isinstance(statval, dict):
                        continue
                    for substat, value in statval.items():
                        if not substat.endswith('chisq'):
                            continue
                        if stat in self.bands and stat in stats_out:
                            stats_out[stat][f'{substat}_ref'] = value
                        else:                       # 'total' and any non-band grouping
                            stats_out[f'{stat}_{substat}_ref'] = value

    def _point_source_reference(self, source_id):
        """Parameters of the source's stage-1 PointSource fit, or None if it has none.

        Every source passes through stage 1 of the decision tree, so this is a PSF
        measurement of it, fitted jointly in ``MODEL_BANDS`` alongside its neighbours.
        It is the reference for the solved model: the chi-squared pair says whether the
        extra structure earned its parameters, and the flux pair is a resolved-source
        diagnostic. Distinct from the ``_ref`` statistics, which come from stage 10, the
        PointSource fit that precedes FORCED photometry.

        Args:
            source_id: Source whose tracker entry to read.

        Returns:
            OrderedDict or None: ``get_params`` of the stage-1 model.
        """
        entry = self.model_tracker.get(source_id, {}).get(POINTSOURCE_STAGE)
        model = (entry or {}).get('model')
        if model is None:
            return None
        # get_params reads .statistics, and the tracker entry IS that stage's statistics.
        # Put back whatever was there: each stage tracks a model object of its own, but a
        # source solved at stage 1 leaves that one object in the model catalog too, and
        # its final statistics must survive this.
        saved = getattr(model, 'statistics', None)
        model.statistics = entry
        try:
            return get_params(model)
        finally:
            if saved is None:
                model.__dict__.pop('statistics', None)
            else:
                model.statistics = saved

    def stage_engine(self, bands=conf.MODEL_BANDS):
        """Initialize the Tractor engine with images and models for the given bands.

        Calls ``add_tracker``, ``stage_images``, and ``stage_models`` in
        sequence, then constructs a ``Tractor`` instance stored in
        ``self.engine`` with image parameters frozen. Returns ``False`` if
        no images were successfully staged.

        Args:
            bands: List of band identifiers to include. Defaults to
                ``conf.MODEL_BANDS``.

        Returns:
            bool or None: ``False`` if all bands had zero valid weight
                pixels; ``None`` on success.
        """
        self.add_tracker()
        self.stage_images(bands=bands)
        
        # Check if any images were successfully staged
        if len(self.images) == 0:
            self.logger.error('No images were successfully staged. All bands may have zero weight pixels.')
            return False
            
        self.stage_models(bands=bands)
        self.engine = Tractor(list(self.images.values()), list(self.model_catalog.values()))
        self.engine.bands = list(self.images.keys())
        self.engine.freezeParam('images')

    def force_models(self, bands=None):
        """Measure forced photometry with morphology frozen to detection-band values.

        Copies the existing ``model_catalog`` (with morphology solved in the
        detection band), initializes stage 10 for pre-forced statistics, then
        runs stage 11 which optimizes only the per-band fluxes (and any
        unfrozen parameters from ``conf.PHOT_PRIORS``). Bands with zero valid
        weight pixels are excluded from optimization and receive zero-valued
        placeholder entries. Results are stored via ``store_models`` and the
        catalog is updated by writing plots when ``conf.PLOT > 2``.

        Args:
            bands: List of band identifiers to measure photometry in. If
                ``None``, uses ``self.bands``.

        Returns:
            bool: ``False`` if there are no existing models, all images failed
                to stage, or ``optimize`` fails; ``True`` on success.
        """
        if bands is None: bands = self.bands
        tstart = time.time()
        self.logger.debug('Measuring photometry...')

        self.existing_model_catalog = copy.deepcopy(self.model_catalog)
        if len(self.existing_model_catalog) == 0:
            self.logger.warning('No existing models to force!')
            return False
        self.engine = None
        self.stage = None

        self.model_priors = conf.PHOT_PRIORS
        self.reset_models()

        self.add_tracker(init_stage=10)
        self.stage_images(bands=bands)
        
        # Check if any images were successfully staged
        if len(self.images) == 0:
            self.logger.error('No images were successfully staged. All bands may have zero weight pixels.')
            return False
            
        self.stage_models(bands=bands)
        self.measure_stats(bands=bands, stage=self.stage)
        if conf.PLOT > 2:
            self.plot_image(tag=f's{self.stage}', band=bands, show_catalog=True, imgtype=('science', 'model', 'residual', 'chi'))

        self.stage = 11
        self.add_tracker()
        # Only update models with bands that have actual image data
        optimized_bands = list(self.images.keys())
        self.update_models(bands=optimized_bands)
        self.engine = Tractor(list(self.images.values()), list(self.model_catalog.values()))
        self.engine.bands = optimized_bands
        self.engine.freezeParam('images')

        status = self.optimize()
        if not status:
            return False
        
        # Add back any missing bands that were requested but had zero weight
        missing_bands = [b for b in bands if b not in optimized_bands and b != 'detection']
        if missing_bands:
            self.logger.debug(f'Adding back {len(missing_bands)} zero-weight bands to models: {missing_bands}')
            
            # First, expand self.variance to include zero variance for missing bands
            # Get the current catalog to determine parameter structure
            cat = self.engine.getCatalog()
            n_models = len(cat)
            
            # Count parameters per model for optimized bands
            n_params_per_model_optimized = len(cat[0].getParams()) if n_models > 0 else 0
            
            # Each missing band adds one parameter per model (flux)
            n_params_per_model_missing = len(missing_bands)
            
            # Expand variance array with zeros for missing band parameters
            variance_expanded = []
            for i in range(n_models):
                # Get variance for this model's optimized parameters
                start_idx = i * n_params_per_model_optimized
                end_idx = start_idx + n_params_per_model_optimized
                model_var = self.variance[start_idx:end_idx]
                
                # Add zero variance for missing band fluxes
                missing_var = [0.0] * n_params_per_model_missing
                
                # Combine: optimized params variance + missing params variance
                variance_expanded.extend(list(model_var) + missing_var)
            
            self.variance = np.array(variance_expanded)
            
            # Now add missing bands to the models
            for source_id in self.model_catalog:
                model = self.model_catalog[source_id]
                # Get existing bands and fluxes
                existing_bands = list(model.getBrightness().getParamNames())
                existing_fluxes = dict(zip(existing_bands, model.getBrightness().getParams()))
                existing_var_fluxes = dict(zip(existing_bands, model.variance.getBrightness().getParams()))
                
                # Add missing bands with zero flux and variance
                for band in missing_bands:
                    existing_fluxes[band] = 0.0
                    existing_var_fluxes[band] = 0.0
                
                # Rebuild brightness in the order: optimized bands first, then missing bands
                all_bands = optimized_bands + missing_bands
                model.brightness = Fluxes(**{b: existing_fluxes[b] for b in all_bands}, order=all_bands)
                model.variance.brightness = Fluxes(**{b: existing_var_fluxes[b] for b in all_bands}, order=all_bands)
            
            # Add placeholder statistics for missing bands so model_tracker doesn't break
            for band in missing_bands:
                if self.type == 'group':
                    self.model_tracker[self.type][self.stage][band] = {
                        'chisq': 0.0, 'rchisq': 0.0, 'rchisqmodel': np.nan,
                        'ndata': 0, 'nparam': 0, 'ndof': 0,
                        'chi_k2': np.nan
                    }
                    for pc in (5, 16, 50, 84, 95):
                        self.model_tracker[self.type][self.stage][band][f'chi_pc{pc:02d}'] = np.nan
                
                for source_id in self.source_ids:
                    self.model_tracker[source_id][self.stage][band] = {
                        'chisq': 0.0, 'rchisq': 0.0, 'rchisqmodel': np.nan,
                        'ndata': 0, 'nparam': 0, 'ndof': 0,
                        'chi_k2': np.nan, 'flag': True
                    }
                    for pc in (5, 16, 50, 84, 95):
                        self.model_tracker[source_id][self.stage][band][f'chi_pc{pc:02d}'] = np.nan
        
        self.measure_stats(bands=optimized_bands, stage=self.stage) 
        self.store_models()
        if conf.PLOT > 2:
                self.plot_image(band=bands, imgtype=('science', 'model', 'residual'))     
        if conf.PLOT > 0:
                self.plot_summary(bands=bands, source_id='group', tag='PHOT')

        self.logger.info(f'Photometry completed ({time.time()-tstart:2.2f}s)')
        return True


    def determine_models(self, bands=conf.MODEL_BANDS):
        """Run the full model-selection loop to determine the best morphological model.

        Iterates the decision tree until all sources are solved. At each
        stage, calls ``stage_models``, runs the Tractor optimizer via
        ``optimize``, measures chi-squared statistics, stores results, and
        advances the decision tree. After all sources are solved, runs one
        final optimization stage and records results. Generates diagnostic
        plots when ``conf.PLOT > 1``.

        Args:
            bands: List of band identifiers to model. Defaults to
                ``conf.MODEL_BANDS``.

        Returns:
            bool or None: ``False`` if image staging fails or any ``optimize``
                call fails; ``True`` on successful completion.
        """
        self.logger.debug('Determining best-choice models...')

        # clean up
        self.model_priors = conf.MODEL_PRIORS
        self.reset_models()

        # stage 0
        self.add_tracker()
        self.stage_images(bands=bands)
        
        # Check if any images were successfully staged
        if len(self.images) == 0:
            self.logger.error('No images were successfully staged. All bands may have zero weight pixels.')
            return False
            
        # self.stage_models(bands=bands)
        # self.measure_stats(bands=bands, stage=self.stage)
        if conf.PLOT > 2:
            self.plot_image(tag=f's{self.stage}', band=bands, show_catalog=True, imgtype=('science', 'model', 'residual', 'chi'))

        tstart = time.time()
        while not self.solved.all():
            self.stage += 1
            self.add_tracker()
            self.stage_models(bands=bands)
        
            self.engine = Tractor(list(self.images.values()), list(self.model_catalog.values()))
            self.engine.bands = list(self.images.keys())
            self.engine.freezeParam('images')

            if conf.PLOT > 3:
                self.build_all_images(reconstruct=False, set_engine=False)
                self.plot_image(tag=f's{self.stage}_init', band=bands, show_catalog=True, imgtype=('science', 'model', 'residual', 'chi'))

            status = self.optimize()
            if not status:
                return False
            self.measure_stats(bands=bands, stage=self.stage)
            self.store_models()
            if conf.PLOT > 2:
                self.plot_image(tag=f's{self.stage}', band=bands, show_catalog=True, imgtype=('science', 'model', 'residual', 'chi'))
            self.decision_tree()

        # run final time
        self.stage += 1
        self.add_tracker()
        self.stage_models(bands=bands)
    
        self.engine = Tractor(list(self.images.values()), list(self.model_catalog.values()))
        self.engine.bands = list(self.images.keys())
        self.engine.freezeParam('images')

        status = self.optimize()
        if not status:
            return False

        self.measure_stats(bands=bands, stage=self.stage) 
        self.store_models()
        if conf.PLOT > 2:
                self.plot_image(band=bands, imgtype=('science', 'model', 'residual'))     
        if conf.PLOT > 1:
                self.plot_summary(bands=bands, source_id='group', tag='MODEL')

        self.logger.info(f'Modelling completed ({time.time()-tstart:2.2f}s)')
        return True

    def decision_tree(self):
        """Advance each unsolved source to the next candidate model type.

        Compares reduced chi-squared values accumulated in
        ``self.model_tracker`` after each optimization stage and updates
        ``self.model_catalog[source_id]`` with the next model to try.
        Sets ``self.solved[i] = True`` when a source satisfies the
        sufficient-fit threshold ``conf.SUFFICIENT_THRESH``. The stage
        sequence is:

        * Stage 1: PointSource → SimpleGalaxy
        * Stage 2: compare PS vs SG. A PointSource that already fits well enough
          is solved here; everything else escalates to ExpGalaxy. NOTE that
          SimpleGalaxy cannot be *selected* at this stage -- the branch that would
          do so is commented out below -- so a marginally-resolved source is
          carried through the Exp and deV fits and can only come back to
          SimpleGalaxy at stage 4 or 5.
        * Stage 3: try DevGalaxy
        * Stage 4: compare Exp vs Dev; escalate to CompositeGalaxy or solve
          (SimpleGalaxy can win here)
        * Stage 5: compare Exp / Dev / Composite; solve by lowest chi-squared

        Modifies ``self.model_catalog`` and ``self.solved`` in place.
        """
        self.logger.debug('Running Decision Tree...')
        for i, source_id in enumerate(self.source_ids):

            if not self.solved[self.source_ids == source_id]:       
                # After stage 1, reset to SimpleGalaxies
                if self.stage == 1:
                    self.model_catalog[source_id] = SimpleGalaxy(None, None)
                    self.logger.debug(f' Source #{source_id} ... trying SimpleGalaxy')

                # After stage 2, compare PS(1) to SG(2)
                if self.stage == 2:
                    ps_chi2 = self.model_tracker[source_id][1]['total']['rchisq']
                    sg_chi2 = self.model_tracker[source_id][2]['total']['rchisq']

                    if (ps_chi2 > conf.SUFFICIENT_THRESH) & (sg_chi2 > conf.SUFFICIENT_THRESH): # neither win
                        self.model_catalog[source_id] = ExpGalaxy(None, None, None)
                        self.logger.debug(f' Source #{source_id} ... trying ExpGalaxy')
                        continue

                    delta_chi2 = ps_chi2 - (sg_chi2 + conf.SIMPLEGALAXY_PENALTY)
                    if (delta_chi2 <= 0) & (ps_chi2 <= conf.SUFFICIENT_THRESH): # pointsource wins
                        self.model_catalog[source_id] = PointSource(None, None)
                        self.solved[i] = True
                        self.logger.debug(f' Source #{source_id} ... solved as PointSource')
                        continue

                    # elif (sg_chi2 <= conf.SUFFICIENT_THRESH): # simplegalaxy wins outright
                    #     self.model_catalog[source_id] = SimpleGalaxy(None, None, None)
                    #     self.solved[i] = True
                    #     self.logger.debug(f' Source #{source_id} ... solved as SimpleGalaxy')
                    #     continue

                    else: # Just continue
                        self.model_catalog[source_id] = ExpGalaxy(None, None, None)
                        self.logger.debug(f' Source #{source_id} ... trying ExpGalaxy')
                        continue

                # After stage 3, try DevGalaxy
                if self.stage == 3:
                    self.model_catalog[source_id] = DevGalaxy(None, None, None)
                    self.logger.debug(f' Source #{source_id} ... trying DevGalaxy')
                    continue

                # After stage 4, compare EXP(3) to DEV(4)
                if self.stage == 4:
                    ps_chi2 = self.model_tracker[source_id][1]['total']['rchisq']
                    sg_chi2 = self.model_tracker[source_id][2]['total']['rchisq']
                    exp_chi2 = self.model_tracker[source_id][3]['total']['rchisq']
                    dev_chi2 = self.model_tracker[source_id][4]['total']['rchisq']

                    if (exp_chi2 > conf.SUFFICIENT_THRESH) & (dev_chi2 > conf.SUFFICIENT_THRESH): # neither win
                        self.model_catalog[source_id] = FixedCompositeGalaxy(None, None, None, None, None)
                        self.logger.debug(f' Source #{source_id} ... trying CompostieGalaxy')
                        continue

                    elif (sg_chi2 <= exp_chi2) & (sg_chi2 <= dev_chi2) & (sg_chi2 <= conf.SUFFICIENT_THRESH): # sg is better, go back
                        self.model_catalog[source_id] = SimpleGalaxy(None, None)
                        self.solved[i] = True
                        self.logger.debug(f' Source #{source_id} ... solved as SimpleGalaxy')
                        continue

                    elif abs(exp_chi2 - dev_chi2) < conf.EXP_DEV_SIMILAR_THRESH: # if exp and dev are similar
                        self.model_catalog[source_id] = FixedCompositeGalaxy(None, None, None, None, None)
                        self.logger.debug(f' Source #{source_id} ... trying CompostieGalaxy')
                        continue

                    elif (exp_chi2 < dev_chi2) & (exp_chi2 <= conf.SUFFICIENT_THRESH): # exp is just bettter and wins
                        self.model_catalog[source_id] = ExpGalaxy(None, None, None)
                        self.solved[i] = True
                        self.logger.debug(f' Source #{source_id} ... solved as ExpGalaxy')
                        continue

                    elif (dev_chi2 < exp_chi2) & (dev_chi2 <= conf.SUFFICIENT_THRESH): # dev is just better and wins
                        self.model_catalog[source_id] = DevGalaxy(None, None, None)
                        self.solved[i] = True
                        self.logger.debug(f' Source #{source_id} ... solved as DevGalaxy')
                        continue

                # After stage 5, check exp and dev
                if self.stage == 5:
                    exp_chi2 = self.model_tracker[source_id][3]['total']['rchisq']
                    dev_chi2 = self.model_tracker[source_id][4]['total']['rchisq']
                    comp_chi2 = self.model_tracker[source_id][5]['total']['rchisq']

                    if (exp_chi2 <= comp_chi2) & (exp_chi2 <= conf.SUFFICIENT_THRESH): # exp wins
                        self.model_catalog[source_id] = ExpGalaxy(None, None, None)
                        self.solved[i] = True
                        self.logger.debug(f' Source #{source_id} ... solved as ExpGalaxy')
                        continue

                    elif (dev_chi2 <= comp_chi2) & (dev_chi2 <= conf.SUFFICIENT_THRESH): # dev wins
                        self.model_catalog[source_id] = DevGalaxy(None, None, None)
                        self.solved[i] = True
                        self.logger.debug(f' Source #{source_id} ... solved as DevGalaxy')
                        continue

                    elif (comp_chi2 <= conf.SUFFICIENT_THRESH): # comp wins
                        self.model_catalog[source_id] = FixedCompositeGalaxy(None, None, None, None, None)
                        self.solved[i] = True
                        self.logger.debug(f' Source #{source_id} ... solved as CompositeGalaxy')
                        continue

                    else: # wow that thing is crap. Pick the lowest chi2
                        ps_chi2 = self.model_tracker[source_id][1]['total']['rchisq']
                        sg_chi2 = self.model_tracker[source_id][2]['total']['rchisq']
                        chi2 = np.array([ps_chi2, sg_chi2, exp_chi2, dev_chi2, comp_chi2])

                        if np.argmin(chi2) == 0:
                            self.model_catalog[source_id] = PointSource(None, None)
                            self.solved[i] = True
                            self.logger.debug(f' Source #{source_id} ... solved as PointSource')
                            continue

                        if np.argmin(chi2) == 1:
                            self.model_catalog[source_id] = SimpleGalaxy(None, None)
                            self.solved[i] = True
                            self.logger.debug(f' Source #{source_id} ... solved as SimpleGalaxy')
                            continue

                        if np.argmin(chi2) == 2:
                            self.model_catalog[source_id] = ExpGalaxy(None, None, None)
                            self.solved[i] = True
                            self.logger.debug(f' Source #{source_id} ... solved as ExpGalaxy')
                            continue

                        if np.argmin(chi2) == 3:
                            self.model_catalog[source_id] = DevGalaxy(None, None, None)
                            self.solved[i] = True
                            self.logger.debug(f' Source #{source_id} ... solved as DevGalaxy')
                            continue

                        if np.argmin(chi2) == 4:
                            self.model_catalog[source_id] = FixedCompositeGalaxy(None, None, None, None, None)
                            self.solved[i] = True
                            self.logger.debug(f' Source #{source_id} ... solved as CompositeGalaxy')
                            continue

                        self.logger.warning(f' Source #{source_id} did not meet Chi2 requirements! ({np.argmin(chi2):2.2f} > {conf.SUFFICIENT_THRESH}:2.2f)')

    def measure_stats(self, bands=None, stage=None):
        """Compute chi-squared and goodness-of-fit statistics for all sources.

        Calls ``build_all_images`` to produce model, residual, and chi
        images, then computes per-band and total chi-squared, reduced
        chi-squared, chi percentiles, and the D'Agostino K² normality
        statistic for each source and (when ``self.type == 'group'``) for
        the group as a whole. Results are written into
        ``self.model_tracker[source_id][stage]`` and
        ``self.model_tracker[self.type][stage]``.

        Args:
            bands: List of band identifiers to measure. If ``None``, uses
                ``self.engine.bands``.
            stage: Tracker stage key under which to write statistics. If
                ``None``, uses ``self.stage``.
        """
        if bands is None:
            bands = self.engine.bands
        elif np.isscalar(bands):
            bands = [bands,]

        # Use current stage if not explicitly provided
        if stage is None:
            try:
                stage = self.stage
            except AttributeError:
                pass  # No stage set yet

        self.build_all_images(bands=bands, reconstruct=False)

        q_pc = (5, 16, 50, 84, 95)

        self.logger.debug('Measuing statistics...')
        # group Chi2, <Chi>, sig(Chi)
        if self.type == 'group':
            self.logger.debug(f'{self.type} #{self.group_id}')
            ntotal_pix = 0
            totchi = []
            rchi2_model_top = []
            rchi2_model_bot = []
            for band in bands:
                # Skip bands that were not staged (e.g., all weight pixels are zero)
                if band not in self.images:
                    self.logger.debug(f'Band {band} not in staged images. Skipping.')
                    continue
                    
                groupmap = self.get_image('groupmap', band)[self.group_id]
                segmap = self.get_image('segmap', band)
                chi = self.get_image('chi', band=band)[groupmap[0], groupmap[1]].flatten()
                totchi += list(chi)
                chi2, chi_pc = np.sum(chi**2), np.nanpercentile(chi, q=q_pc)
                if np.isscalar(chi_pc):
                    chi_pc = np.nan * np.ones(5)
                ndata = np.sum(self.images[band].invvar[groupmap[0], groupmap[1]] > 0) # number of pixels
                try:
                    model_bands = self.engine.bands
                    # engine.bands is a list, so `model_bands == band` is always False and
                    # every band used to be handed index 0. Look the index up properly.
                    iband = list(model_bands).index(band)
                    # Each source carries one flux parameter per band; only this band's
                    # share belongs in this band's degrees of freedom.
                    n_src = max(1, len(self.source_ids))
                    nparam = max(0, self.engine.getCatalog().numberOfParams()
                                    - n_src * (len(model_bands) - 1))
                    src_model = self.engine.getModelImage(iband)
                    chi_model = self.engine.getChiImage(iband)
                    rchi2_model = np.sum(chi_model**2 * src_model) / np.sum(src_model)
                    rchi2_model_top.append(np.sum(chi_model**2 * src_model))
                    rchi2_model_bot.append(np.sum(src_model))
                except (AttributeError, ValueError, ZeroDivisionError) as e:
                    self.logger.debug(f'Chi image calculation failed for {band}: {e}')
                    nparam = 0
                    rchi2_model = np.nan
                    rchi2_model_top.append(np.nan)
                    rchi2_model_bot.append(np.nan)
                ndof = np.max([1, ndata - nparam])
                rchi2 = chi2 / ndof
                
                self.logger.debug(f'   {band}: chi2/N = {rchi2:2.2f} ({rchi2_model:2.2f})')
                self.logger.debug(f'   {band}: N(data) = {ndata}')
                self.logger.debug(f'   {band}: N(param) = {nparam}')
                self.logger.debug(f'   {band}: N(DOF) = {ndof}')
                self.logger.debug(f'   {band}: Med(chi) = {chi_pc[2]:2.2f}')
                self.logger.debug(f'   {band}: Width(chi) = {chi_pc[3]-chi_pc[1]:2.2f}')
                
                ntotal_pix += ndata 
                if stage is not None:
                    self.model_tracker[self.type][stage][band] = {}
                    self.model_tracker[self.type][stage][band]['chisq'] = chi2
                    self.model_tracker[self.type][stage][band]['rchisq'] = chi2 /ndof
                    self.model_tracker[self.type][stage][band]['rchisqmodel'] = rchi2_model
                    for pc, chi_npc in zip(q_pc, chi_pc):
                        self.model_tracker[self.type][stage][band][f'chi_pc{pc:02d}'] = chi_npc
                    if len(chi) >= 8:
                        self.model_tracker[self.type][stage][band]['chi_k2'] = stats.normaltest(chi)[0]
                    else:
                        self.model_tracker[self.type][stage][band]['chi_k2'] = np.nan
                    self.model_tracker[self.type][stage][band]['ndata'] = ndata
                    self.model_tracker[self.type][stage][band]['nparam'] = nparam
                    self.model_tracker[self.type][stage][band]['ndof'] = ndof
            try:
                nparam = self.engine.getCatalog().numberOfParams()
            except (AttributeError, TypeError) as e:
                self.logger.debug(f'Failed to get number of parameters: {e}')
                nparam = 0
            ndof = np.max([len(bands), ntotal_pix - nparam])
            # Only include bands that were staged and have model_tracker entries
            tracked_bands = [band for band in bands if band in self.model_tracker[self.type][stage]]
            chi2 = np.sum(np.array([self.model_tracker[self.type][stage][band]['chisq'] for band in tracked_bands]))
            self.model_tracker[self.type][stage]['total'] = {}
            self.model_tracker[self.type][stage]['total']['chisq'] = chi2
            tot_rchi2_model = np.sum(rchi2_model_top) / np.sum(rchi2_model_bot)
            self.model_tracker[self.type][stage]['total']['rchisqmodel'] = tot_rchi2_model
            self.model_tracker[self.type][stage]['total']['rchisq'] = chi2 / ndof
            chi_pc = np.nanpercentile(totchi, q=q_pc)
            for pc, chi_npc in zip(q_pc, chi_pc):
                self.model_tracker[self.type][stage]['total'][f'chi_pc{pc:02d}'] = chi_npc
            if len(totchi) >= 8:
                self.model_tracker[self.type][stage]['total']['chi_k2'] = stats.normaltest(totchi)[0]
            else:
                self.model_tracker[self.type][stage]['total']['chi_k2'] = np.nan
            self.model_tracker[self.type][stage]['total']['ndata'] = ntotal_pix
            self.model_tracker[self.type][stage]['total']['nparam'] = nparam
            self.model_tracker[self.type][stage]['total']['ndof'] = ndof

            self.logger.debug(f'   Total: chi2/N = {chi2/ndof:2.2f} ({tot_rchi2_model:2.2f})')
            self.logger.debug(f'   Total: N(data) = {ntotal_pix}')
            self.logger.debug(f'   Total: N(param) = {nparam}')
            self.logger.debug(f'   Total: N(DOF) = {ndof}')
            self.logger.debug(f'   Total: Med(chi) = {chi_pc[2]:2.2f}')
            self.logger.debug(f'   Total: Width(chi) = {chi_pc[3]-chi_pc[1]:2.2f}')

        for i, src in enumerate(self.catalogs[self.catalog_band][self.catalog_imgtype]):
            source_id = src['id']
            model = self.model_catalog[source_id]
            try:
                modelname = model.name
            except AttributeError:
                modelname = 'PointSource'
            if self.stage == 0:
                modelname = 'None'
            issolved = ''
            if self.solved[i]:
                issolved = ' - SOLVED'
            self.logger.debug(f'Source #{source_id} ({modelname}{issolved})')
            ntotal_pix = 0
            totchi = []
            rchi2_model_top = []
            rchi2_model_bot = []
            for band in bands:
                # Skip bands that were not staged (e.g., all weight pixels are zero)
                if band not in self.images:
                    self.logger.debug(f'Band {band} not in staged images. Skipping.')
                    continue
                    
                segmap = self.get_image('segmap', band)
                if source_id not in segmap:
                    self.logger.debug(f'Source {source_id} missing segmap for band {band}. Skipping.')
                    continue
                chi = self.get_image('chi', band=band)[segmap[source_id][0], segmap[source_id][1]].flatten()
                totchi += list(chi)
                chi2, chi_pc = np.nansum(chi**2), np.nanpercentile(chi, q=q_pc)
                if np.isscalar(chi_pc):
                    chi_pc = np.nan * np.ones(len(q_pc))
                
                data = self.images[band].data.copy()
                segmask = np.zeros(shape=data.shape, dtype=bool)
                segmask[segmap[source_id][0], segmap[source_id][1]] = True
                data[(self.images[band].invvar <= 0) | ~segmask] = 0
                # Count only pixels that actually carry information, matching the
                # group-level count above. Using the raw segment size counted masked
                # and zero-weight pixels, where chi is identically zero, which
                # inflated ndof and so deflated the reduced chi-squared that the
                # decision tree compares against SUFFICIENT_THRESH -- biasing sources
                # near chip gaps and masked regions toward simpler models.
                ndata = int(np.sum(self.images[band].invvar[segmap[source_id][0],
                                                            segmap[source_id][1]] > 0))
                sci = self.get_image('science', band)
                wht = self.get_image('weight', band)
                mask = self.get_image('mask', band)
                flag = np.sum((sci[segmask] == 0) | (np.isnan(sci[segmask])) | (wht[segmask] <= 0) | (mask[segmask] == 1)  ) > 0
                try:
                    # One source, so drop exactly this source's flux parameters for the
                    # other STAGED bands (not every requested band -- some may have been
                    # skipped, and subtracting those would over-count).
                    n_other_bands = max(0, len(self.images) - 1)
                    nparam = max(0, self.model_catalog[source_id].numberOfParams() - n_other_bands)
                    tr = Tractor([self.images[band],], Catalog(*[model,]))
                    src_model = tr.getModelImage(0)
                    chi_model = tr.getChiImage(0)
                    rchi2_model = np.nansum(chi_model**2 * src_model) / np.nansum(src_model)
                    rchi2_model_top.append(np.nansum(chi_model**2 * src_model))
                    rchi2_model_bot.append(np.nansum(src_model))
                except (AttributeError, ValueError, ZeroDivisionError) as e:
                    self.logger.debug(f'Chi image calculation failed for source {source_id} in {band}: {e}')
                    nparam = 0
                    rchi2_model = np.nan
                    rchi2_model_top.append(np.nan)
                    rchi2_model_bot.append(np.nan)
                ndof = np.max([1, ndata - nparam]).astype(np.int32)
                rchi2 = chi2 / ndof
                
                self.logger.debug(f'   {band}: chi2/N = {rchi2:2.2f} ({rchi2_model:2.2f})')
                self.logger.debug(f'   {band}: N(data) = {ndata}')
                self.logger.debug(f'   {band}: N(param) = {nparam}')
                self.logger.debug(f'   {band}: N(DOF) = {ndof}')
                self.logger.debug(f'   {band}: Med(chi) = {chi_pc[2]:2.2f}')
                self.logger.debug(f'   {band}: Width(chi) = {chi_pc[3]-chi_pc[1]:2.2f}')
                self.logger.debug(f'   {band}: Flagged? {flag}')

                ntotal_pix += ndata
                if stage is not None:
                    self.model_tracker[source_id][stage][band] = {}
                    self.model_tracker[source_id][stage][band]['rchisq'] = chi2 / ndof
                    self.model_tracker[source_id][stage][band]['rchisqmodel'] = rchi2_model
                    self.model_tracker[source_id][stage][band]['chisq'] = chi2
                    for pc, chi_npc in zip(q_pc, chi_pc):
                        self.model_tracker[source_id][stage][band][f'chi_pc{pc:02d}'] = chi_npc
                    if len(chi) >= 8:
                        self.model_tracker[source_id][stage][band]['chi_k2'] = stats.normaltest(chi)[0]
                    else:
                        self.model_tracker[source_id][stage][band]['chi_k2'] = np.nan
                    self.model_tracker[source_id][stage][band]['ndata'] = ndata
                    self.model_tracker[source_id][stage][band]['nparam'] = nparam
                    self.model_tracker[source_id][stage][band]['ndof'] = ndof
                    self.model_tracker[source_id][stage][band]['flag'] = flag
            try:
                nparam = self.model_catalog[source_id].numberOfParams()
            except (AttributeError, TypeError, KeyError) as e:
                self.logger.debug(f'Failed to get parameters for source {source_id}: {e}')
                nparam = 0
            ndof = np.max([len(bands), ntotal_pix - nparam]).astype(np.int32)
            # Only include bands that were staged and have model_tracker entries
            tracked_bands = [band for band in bands if band in self.model_tracker[source_id][stage]]
            chi2 = np.sum(np.array([self.model_tracker[source_id][stage][band]['chisq'] for band in tracked_bands]))
            self.model_tracker[source_id][stage]['total'] = {}
            self.model_tracker[source_id][stage]['total']['rchisq'] = chi2 / ndof
            tot_rchi2_model = np.sum(rchi2_model_top) / np.sum(rchi2_model_bot)
            self.model_tracker[source_id][stage]['total']['rchisqmodel'] = tot_rchi2_model
            self.model_tracker[source_id][stage]['total']['chisq'] = chi2
            if not np.isnan(totchi).all():
                for pc, chi_npc in zip(q_pc, np.nanpercentile(totchi, q=q_pc)):
                    self.model_tracker[source_id][stage]['total'][f'chi_pc{pc:02d}'] = chi_npc
            else:
                for pc in q_pc:
                    self.model_tracker[source_id][stage]['total'][f'chi_pc{pc:02d}'] = np.nan
            if len(totchi) >= 8:
                self.model_tracker[source_id][stage]['total']['chi_k2'] = stats.normaltest(totchi)[0]
            else:
                self.model_tracker[source_id][stage]['total']['chi_k2'] = np.nan
            self.model_tracker[source_id][stage]['total']['ndata'] = ntotal_pix
            self.model_tracker[source_id][stage]['total']['nparam'] = nparam
            self.model_tracker[source_id][stage]['total']['ndof'] = ndof

            self.logger.debug(f'   Total: chi2/N = {chi2/ndof:2.2f} ({tot_rchi2_model:2.2f})')
            self.logger.debug(f'   Total: N(data) = {ntotal_pix}')
            self.logger.debug(f'   Total: N(param) = {nparam}')
            self.logger.debug(f'   Total: N(DOF) = {ndof}')
            self.logger.debug(f'   Total: Med(chi) = {chi_pc[2]:2.2f}')
            self.logger.debug(f'   Total: Width(chi) = {chi_pc[3]-chi_pc[1]:2.2f}')

    def measure_apertures(self, bands=None, imgtypes=None,
                          catalog_band=None, catalog_imgtype=None):
        """Measure circular aperture photometry for every detected source.

        Runs only when ``conf.DO_APERTURE_PHOT`` is set; otherwise this is a
        no-op and no aperture columns are written. Apertures come from
        ``build_aperture_specs`` and are of three kinds: fixed on-sky diameters,
        diameters scaled to the band PSF FWHM, and diameters scaled to each
        source's fitted effective radius.

        Photometry is done on ``_staged_data`` -- the same pixels Tractor fits,
        NaN-zeroed and background-removed per the band's ``subtract_background``
        property -- so an aperture flux and a model flux for the same source are
        directly comparable and share a zeropoint. Positions are the fitted model
        centroids where a model exists and the detection centroids otherwise, so
        a source whose fit failed still gets aperture measurements.

        Results go to ``self.aperture_catalogs[catalog_band][catalog_imgtype]``
        as a table keyed by source ``id``, which ``write_aperture_catalog`` writes
        to its own FITS file -- not as extra columns on the main catalog, which a
        wide run would push past the 999-column FITS ceiling.

        Args:
            bands: Bands to measure. Defaults to every band except ``'detection'``.
            imgtypes: Image types to measure. Defaults to ``conf.APER_IMGTYPES``,
                which is science-only -- models and residuals work but cost a
                full extra pass per band.
            catalog_band: Band of the catalog supplying source positions. If
                ``None``, uses ``self.catalog_band``.
            catalog_imgtype: Image type of that catalog. If ``None``, uses
                ``self.catalog_imgtype``.

        Returns:
            astropy.table.Table or None: The aperture table, or ``None`` when
                aperture photometry is off or there is nothing to measure.

        Note:
            Uncertainties are the quadrature sum of the per-pixel variances
            inside the aperture, read from the band's inverse-variance weight
            map. On drizzled or otherwise resampled data the pixel-to-pixel
            noise is correlated, so these are UNDERESTIMATES -- treat an
            aperture signal-to-noise on such products as an upper bound.
            Aperture fluxes are raw; the ``{band}_{tag}_apcorr`` column carries
            the multiplicative point-source aperture correction (total = flux x
            apcorr for an unresolved source), measured from the curve of growth
            of the same nearest-PSF stamps the model fits use, as Tractor
            renders them on the image grid (not the PSF model's own grid, which
            differs for PsfEx PSF_SAMP != 1), on that rendered stamp's OWN
            normalisation -- the one that defines the fitted fluxes -- so
            flux x apcorr lands on the model-flux scale under any stamp
            convention. For stamps normalised to unit total with the wings
            extrapolated (stamp sum < 1), the correction includes the
            out-of-stamp wing fraction, approaching 1/(stamp sum) at the stamp
            edge. It is exact for point sources, a lower bound on
            aperture-to-total for extended ones, and it is NOT applied to the
            flux columns.
        """
        if not getattr(conf, 'DO_APERTURE_PHOT', False):
            self.logger.debug('Aperture photometry is off (conf.DO_APERTURE_PHOT = False).')
            return None
        if getattr(self, 'is_empty', False):
            return None

        specs = build_aperture_specs()
        if len(specs) == 0:
            self.logger.warning('conf.DO_APERTURE_PHOT is on, but no apertures are configured.')
            return None

        if catalog_band is None:
            catalog_band = self.catalog_band
        if catalog_imgtype is None:
            catalog_imgtype = self.catalog_imgtype
        catalog = self.get_catalog(catalog_band, catalog_imgtype)
        if catalog is None or len(catalog) == 0:
            return None

        if bands is None:
            bands = [band for band in self.get_bands() if band != 'detection']
        if imgtypes is None:
            imgtypes = list(getattr(conf, 'APER_IMGTYPES', ['science']))

        nsrc = len(catalog)
        ids = np.asarray(catalog['id']).astype(int)
        # write_catalog overwrites ra/dec with the fitted positions, so prefer the
        # untouched detection columns as the fallback -- otherwise re-running this
        # after a catalog write would quietly change which position is the default.
        ra_col = 'ra_det' if 'ra_det' in catalog.colnames else 'ra'
        dec_col = 'dec_det' if 'dec_det' in catalog.colnames else 'dec'
        # COPIES, not np.asarray: for a float64 column asarray returns a view, and the
        # loop below writes fitted positions into ra/dec -- which silently overwrote
        # the catalog's ra_det/dec_det with the fitted ra/dec in every catalogue written
        # after this call (EDF-N v1.10, COSMOS v1.11). Recover those with bin/detpos.py.
        ra = np.array(catalog[ra_col], dtype=float, copy=True)       # deg
        dec = np.array(catalog[dec_col], dtype=float, copy=True)     # deg
        reff = np.full(nsrc, np.nan)                        # arcsec

        # Detection-masked sources carry NaN photometry throughout, apertures
        # included, so that "masked" means the same thing in every flux column.
        skip = np.zeros(nsrc, dtype=bool)
        if MASK_FLAG_COLUMN in catalog.colnames:
            # Excluded via the per-aperture `good` mask rather than by NaN-ing their
            # coordinates: all_world2pix is iterative and can raise NoConvergence on
            # a NaN input rather than quietly returning one.
            skip = np.asarray(catalog[MASK_FLAG_COLUMN]).astype(bool)

        row_of = {int(v): i for i, v in enumerate(ids)}
        for source_id, model in self.model_catalog.items():
            irow = row_of.get(int(source_id))
            if irow is None:
                continue
            pos = getattr(model, 'pos', None)
            if pos is not None and np.isfinite(getattr(pos, 'ra', np.nan)):
                ra[irow], dec[irow] = float(pos.ra), float(pos.dec)
            reff[irow] = get_model_reff(model)

        need_psf = any(kind == APER_KIND_PSF for __, kind, __ in specs)
        subpix = int(getattr(conf, 'APER_SUBPIX', 5))
        # Carry the centroid the apertures were actually placed on, so the file
        # stands on its own and it is recoverable whether a source was measured at
        # its fitted position or fell back to the detection one.
        aper = Table({'id': ids, 'aper_ra': ra * u.deg, 'aper_dec': dec * u.deg})
        src_coords = None   # built lazily; only needed for multi-stamp PSF grids

        for imgtype in imgtypes:
            for band in bands:
                try:
                    data, nan_mask = self._staged_data(band, data_imgtype=imgtype)
                except (KeyError, AttributeError) as e:
                    self.logger.warning(f'No {imgtype} image for {band}; skipping its apertures ({e}).')
                    continue
                # sep needs a contiguous, native-byte-order array
                data = np.ascontiguousarray(data, dtype=np.float32)

                wcs = self.get_wcs(band=band, imgtype=imgtype)
                x, y = wcs.all_world2pix(ra, dec, 0)
                pixscl = self.pixel_scales[band][0].to(u.arcsec).value   # arcsec / pix

                # Per-pixel variance from the inverse-variance weight map. Pixels with
                # no weight are masked rather than given an enormous variance, so they
                # raise sep's masked-pixel flag instead of swamping the uncertainty.
                var = None
                mask = np.asarray(nan_mask, dtype=bool).copy()
                try:
                    invvar = np.asarray(self.data[band]['weight'].data, dtype=np.float32)
                    unweighted = ~(np.isfinite(invvar) & (invvar > 0))
                    var = np.zeros_like(invvar)
                    np.divide(1., invvar, out=var, where=~unweighted)
                    mask |= unweighted
                except (KeyError, AttributeError):
                    self.logger.debug(f'No weight map for {band}; its aperture uncertainties will be NaN.')
                mask = np.ascontiguousarray(mask, dtype=bool)
                if var is not None:
                    var = np.ascontiguousarray(var, dtype=np.float32)

                fwhm_arcsec = np.nan
                if need_psf:
                    try:
                        fwhm_arcsec = get_psf_fwhm(
                            self.get_psfmodel(band), self.pixel_scales[band][0],
                            x=data.shape[1] / 2., y=data.shape[0] / 2.).to(u.arcsec).value
                    except (KeyError, AttributeError, ValueError, TypeError, OSError) as e:
                        self.logger.warning(f'Could not measure the {band} PSF FWHM: {e}')
                    if np.isfinite(fwhm_arcsec):
                        self.logger.debug(f'{band}: PSF FWHM = {fwhm_arcsec:2.3f} arcsec')

                # Point-source aperture corrections from the SAME stamps the model
                # fits use: each source is matched to its nearest PSF (the
                # get_psfmodel lookup groups do), one curve of growth per stamp. A
                # varying whole-field PsfEx model is evaluated per group instead.
                cog = {}                                  # stamp index -> (radii_pix, ee)
                src_stamp = np.zeros(nsrc, dtype=int)     # per-source stamp index
                try:
                    psfcoords = (self.data['psfcoords'] if self.type == 'mosaic'
                                 else self.data[band]['psfcoords'])
                    varies = self.psf_varies(band)
                    single = (np.any(psfcoords == 'none') | (np.size(psfcoords) == 1)) and not varies
                    stamp_coords = None                   # stamp index -> SkyCoord
                    if varies:
                        gids = (np.asarray(catalog['group_id']).astype(int)
                                if 'group_id' in catalog.colnames else np.zeros(nsrc, dtype=int))
                        src_stamp, stamp_coords = group_centres(gids, ra, dec)
                    elif not single:
                        if src_coords is None:
                            src_coords = SkyCoord(ra * u.deg, dec * u.deg)
                        src_stamp, __, __ = src_coords.match_to_catalog_sky(psfcoords)
                        src_stamp = np.asarray(src_stamp, dtype=int)
                        stamp_coords = psfcoords
                    for stamp_idx in np.unique(src_stamp):
                        psfmodel = (self.get_psfmodel(band) if single else
                                    self.get_psfmodel(band, coord=stamp_coords[stamp_idx]))
                        cog[stamp_idx] = get_psf_curve_of_growth(
                            psfmodel, x=data.shape[1] / 2., y=data.shape[0] / 2.,
                            subpix=subpix)
                except (KeyError, AttributeError, ValueError, TypeError, OSError) as e:
                    self.logger.warning(f'No PSF curve of growth for {band}; '
                                        f'its aperture corrections will be NaN ({e}).')
                    cog = {}

                zpt = conf.BANDS[band]['zeropoint']
                flux_to_ujy = 10 ** (-0.4 * (zpt - 23.9))

                for tag, kind, value in specs:
                    if kind == APER_KIND_FIXED:
                        diam = np.full(nsrc, value)                  # arcsec
                    elif kind == APER_KIND_PSF:
                        diam = np.full(nsrc, value * fwhm_arcsec)    # arcsec
                    else:
                        diam = value * reff                          # arcsec, NaN where unfitted
                    radius_pix = 0.5 * diam / pixscl

                    flux = np.full(nsrc, np.nan)
                    flux_err = np.full(nsrc, np.nan)
                    flag = np.zeros(nsrc, dtype=np.int16)

                    good = (np.isfinite(radius_pix) & (radius_pix > 0)
                            & np.isfinite(x) & np.isfinite(y) & ~skip)
                    if good.any():
                        f, fe, fl = sep.sum_circle(data, x[good], y[good], radius_pix[good],
                                                   var=var, mask=mask, subpix=subpix)
                        flux[good] = f
                        flag[good] = fl
                        # sep returns zeros, not NaN, when it was given no variance
                        flux_err[good] = fe if var is not None else np.nan
                    elif np.isfinite(diam).any():
                        self.logger.debug(f'{band} {tag}: no source had a usable aperture radius.')

                    # Point-source aperture correction: divide out the enclosed PSF
                    # fraction at each aperture radius. Exact for unresolved sources;
                    # a LOWER BOUND on aperture-to-total for extended ones. Radii
                    # beyond the stamp saturate at the curve's last point.
                    apcorr = np.full(nsrc, np.nan)
                    for stamp_idx, (cog_r, cog_ee) in cog.items():
                        if cog_r is None:
                            continue
                        sel = good & (src_stamp == stamp_idx)
                        if not sel.any():
                            continue
                        ee = np.interp(radius_pix[sel], cog_r, cog_ee)
                        with np.errstate(divide='ignore'):
                            apcorr[sel] = np.where(ee > 0, 1.0 / ee, np.nan)

                    with np.errstate(invalid='ignore', divide='ignore'):
                        detected = np.isfinite(flux) & (flux > 0)
                        mag = np.where(detected, -2.5 * np.log10(np.where(detected, flux, 1.)) + zpt,
                                       np.nan)
                        snr = np.where(flux_err > 0, flux / flux_err, np.nan)
                        mag_err = np.where(detected & np.isfinite(snr),
                                           2.5 * np.log10(np.e) / snr, np.nan)

                    # imgtype only qualifies the name when it is not the science frame,
                    # so the common case stays '{band}_aper1p0as_flux'
                    prefix = f'{band}_{tag}' if imgtype == 'science' else f'{band}_{imgtype}_{tag}'
                    aper[f'{prefix}_flux'] = flux
                    aper[f'{prefix}_flux_err'] = flux_err
                    aper[f'{prefix}_flux_ujy'] = (flux * flux_to_ujy) * u.microjansky
                    aper[f'{prefix}_flux_ujy_err'] = (flux_err * flux_to_ujy) * u.microjansky
                    aper[f'{prefix}_mag'] = mag * u.mag
                    aper[f'{prefix}_mag_err'] = mag_err
                    aper[f'{prefix}_diam'] = diam * u.arcsec
                    aper[f'{prefix}_apcorr'] = apcorr
                    aper[f'{prefix}_flag'] = flag

                self.logger.info(f'Measured {len(specs)} apertures for {nsrc} sources '
                                 f'in {band} ({imgtype}).')

        self.aperture_catalogs = getattr(self, 'aperture_catalogs', {})
        self.aperture_catalogs.setdefault(catalog_band, {})[catalog_imgtype] = aper
        return aper


    def build_all_images(self, bands=None, source_id=None, overwrite=True, reconstruct=True, set_engine=True):
        """Build model, residual, and chi images for the given bands.

        Transfers segmentation and group maps to each band if not already
        present, re-stages the Tractor images, and sequentially calls
        ``build_model_image``, ``build_residual_image``, and
        ``build_chi_image``.

        Args:
            bands: List of band identifiers. If ``None``, uses all bands
                except ``'detection'``.
            source_id: Restrict the model image to a single source or list
                of source IDs. ``None`` includes all sources.
            overwrite: Whether to overwrite existing model/residual/chi
                images. Defaults to ``True``.
            reconstruct: If ``True``, applies quality cuts from
                ``conf.RESIDUAL_BA_MIN``, ``conf.RESIDUAL_REFF_MAX``, and
                ``conf.RESIDUAL_SHOW_NEGATIVE`` before rendering the model.
                Defaults to ``True``.
            set_engine: If ``True``, filters the model catalog to only
                include sources with photometry in all requested bands.
                Defaults to ``True``.
        """
        if bands is None:
            bands = [band for band in self.bands if band != 'detection']
        elif np.isscalar(bands):
            bands = [bands,]

        # check all bands have group and segmaps
        for band in bands:
            # Skip bands that weren't loaded (e.g., all weight pixels are zero)
            if band not in self.data:
                self.logger.debug(f'Band {band} not in data. Skipping transfer_maps.')
                continue
            if 'segmap' not in self.data[band]:
                self.transfer_maps(band)

        self.stage_images(bands=bands) # assumes a single PSF!

        self.build_model_image(bands, source_id, overwrite=overwrite, reconstruct=reconstruct, set_engine=set_engine)
        self.build_residual_image(bands, overwrite=overwrite)
        self.build_chi_image(bands, overwrite=overwrite)

    def build_model_image(self, bands=None, source_id=None, overwrite=True, reconstruct=True, set_engine=True):
        """Render the Tractor model image for each requested band.

        With a single PSF, or on a group (which was fit with the one PSF
        ``stage_images`` gave it), renders all sources in one
        ``Tractor.getModelImage`` call. On a brick with position-dependent PSFs,
        each source is drawn with the PSF its group was fit with: the one nearest
        the group's bounding-box centre, as ``Group.__init__`` places it.
        Stores results via ``set_image(..., 'model', band)`` and updates
        ``self.headers[band]['model']``.

        Args:
            bands: List of band identifiers. If ``None``, uses
                ``self.bands``.
            source_id: Scalar or list of source IDs to include. ``None``
                includes all.
            overwrite: Reserved for future use. Defaults to ``True``.
            reconstruct: If ``True``, applies the ``RESIDUAL_*`` rejection cuts
                (negative flux, axis ratio, size) and drops models with
                non-finite parameters. See ``select_reconstruction_models``.
                Defaults to ``True``.
            set_engine: If ``True``, renders the catalog sources that have a flux
                in the band being rendered. If ``False``, renders the whole
                model catalog as-is. Defaults to ``True``.

        Returns:
            dict[str, numpy.ndarray] or numpy.ndarray: A dict mapping band
                to model array when multiple bands are processed; a single
                array when only one band is processed.
        """
        if bands is None:
            bands = self.bands
        elif np.isscalar(bands):
            bands = [bands,]

        if np.isscalar(source_id):
            source_id = [source_id,]

        models = {}

        if set_engine:
            catalog = self.get_catalog(self.catalog_band, self.catalog_imgtype)
            wanted = None if source_id is None else set(int(sid) for sid in source_id)
            candidates = OrderedDict()
            n_unmodelled = 0
            for sid in np.asarray(catalog['id']).astype(int).tolist():
                if (wanted is not None) and (sid not in wanted):
                    continue
                if sid not in self.model_catalog:
                    n_unmodelled += 1       # masked and ungrouped sources have no model
                    continue
                candidates[sid] = self.model_catalog[sid]
            if n_unmodelled:
                self.logger.debug(f'{n_unmodelled} catalog sources have no model to render')

        for band in bands:
            # Skip bands that were not staged (e.g., all weight pixels are zero)
            if band not in self.images:
                self.logger.debug(f'Band {band} not in staged images. Skipping.')
                continue

            if set_engine:
                # Selected per band. Requiring a flux in EVERY requested band left
                # all bands empty after generate_models, when a brick holding
                # non-model bands was rendered.
                use, counts = select_reconstruction_models(candidates, band, reconstruct=reconstruct,
                                                           require_finite=reconstruct)
                dropped = {reason: n for reason, n in counts.items() if n}
                if dropped:
                    self.logger.info(f'{band}: rendering {len(use)} of {len(candidates)} models '
                                     f'(dropped or zeroed: {dropped})')
            else:
                use = self.model_catalog

            psfcoords = self.data[band]['psfcoords']
            psf_varies = (self.type != 'group') and self.psf_varies(band)
            if (self.type == 'group') or (np.any(psfcoords == 'none') and not psf_varies):
                model = Tractor([self.images[band],], Catalog(*use.values())).getModelImage(0)
            else:
                # Position-dependent PSF: bucket sources by the PSF their group was fit
                # with and draw each bucket once. The old loop copied the whole staged
                # image and rendered a full brick-sized model for every group, and it
                # looked the PSF up at the transposed position pixel_to_world(y, x).
                # A grid buckets by nearest grid point; a varying whole-field PsfEx
                # model is evaluated at each group's own centre, as it was fit.
                catalog = self.get_catalog(self.catalog_band, self.catalog_imgtype)
                group_of = dict(zip(np.asarray(catalog['id']).astype(int).tolist(),
                                    np.asarray(catalog['group_id']).astype(int).tolist()))
                gids = sorted({group_of.get(int(sid), 0) for sid in use})
                centres = OrderedDict()
                for gid in gids:
                    bbox = self.get_group_bbox(gid) if (gid > 0 and hasattr(self, 'get_group_bbox')) else None
                    if bbox is not None:
                        ylo, yhi, xlo, xhi, __ = bbox       # yhi/xhi exclusive, as in Group.__init__
                        centres[gid] = (xlo + (xhi - xlo) / 2., ylo + (yhi - ylo) / 2.)
                psf_key = dict.fromkeys(gids)               # None -> the brick-centre PSF
                key_coord = {}                              # bucket key -> SkyCoord to evaluate at
                if centres and (psf_varies or np.size(psfcoords) > 1):
                    xc, yc = np.array(list(centres.values())).T
                    coords = self.get_wcs(band='detection').pixel_to_world(xc, yc)
                    if psf_varies:
                        keys = list(centres.keys())
                        key_coord.update(zip(keys, coords))
                    else:
                        keys = np.atleast_1d(coords.match_to_catalog_sky(psfcoords)[0]).tolist()
                        key_coord.update((k, psfcoords[k]) for k in keys)
                    psf_key.update(zip(centres.keys(), keys))
                buckets = OrderedDict()
                for sid, src in use.items():
                    buckets.setdefault(psf_key[group_of.get(int(sid), 0)], []).append(src)
                pairs = []
                for key, srcs in buckets.items():
                    try:
                        psfmodel = self.get_psfmodel(band, key_coord.get(key))
                    except (KeyError, ValueError, IndexError) as e:
                        self.logger.debug(f'Failed to get PSF at coord for {band}, using global PSF: {e}')
                        psfmodel = self.get_psfmodel(band) # default to the global PSF for brick
                    pairs.append((psfmodel, srcs))
                model = render_model_image(self.images[band].shape, self.images[band].wcs, band, pairs)

            self.set_image(model, 'model', band)
            self.headers[band]['model'] = self.headers[band]['science']

            self.logger.debug(f'Built model image for {band}')
            if len(bands) == 1:
                return model
            else:
                models[band] = model

        return models
        
    def build_residual_image(self, bands=None, source_id=None, imgtype='science', overwrite=True):
        """Compute the science minus model residual image for each band.

        Subtracts the stored model image (or a freshly built single-source
        model when ``source_id`` is given) from the science pixel array.
        Stores results via ``set_image(..., 'residual', band)`` and updates
        ``self.headers[band]['residual']``.

        Args:
            bands: List of band identifiers. If ``None``, uses
                ``self.bands``.
            source_id: If provided, rebuilds the model for that source only
                before subtracting.
            imgtype: Image type to subtract from. Defaults to ``'science'``.
            overwrite: Reserved for future use. Defaults to ``True``.

        Returns:
            dict[str, numpy.ndarray] or numpy.ndarray: Residual array(s).
        """
        if bands is None:
            bands = self.bands
        elif np.isscalar(bands):
            bands = [bands,]
        residuals = {}

        for band in bands:
            # Skip bands that were not staged (e.g., all weight pixels are zero)
            if band not in self.images:
                self.logger.debug(f'Band {band} not in staged images. Skipping.')
                continue
                
            # Subtract the model from the SAME pixels Tractor was given. stage_images
            # hands the engine a background-subtracted copy, so differencing the raw
            # stored science array here would leave the sky pedestal in every residual
            # and chi image -- and therefore in every chisq the decision tree reads.
            if band in getattr(self, 'images', {}):
                data = self.images[band].data
            else:
                data, __ = self._staged_data(band, imgtype)

            if source_id is not None:
                model = self.build_model_image(band, source_id, overwrite, reconstruct=False)
                residual = data - model
            else:
                model = self.get_image('model', band)
                residual = data - model
                self.set_image(residual, 'residual', band)

            self.headers[band]['residual'] = self.headers[band][imgtype]
            self.logger.debug(f'Built residual image for {band}')
            if len(bands) == 1:
                return residual
            else:
                residuals[band] = residual
                    
        return residuals            

    def build_chi_image(self, bands=None, source_id=None, imgtype='science', overwrite=True):
        """Compute the normalized chi image (residual / noise) for each band.

        Multiplies the residual image by the square root of the weight map.
        Stores results via ``set_image(..., 'chi', band)`` and updates
        ``self.headers[band]['chi']``.

        Args:
            bands: List of band identifiers. If ``None``, uses
                ``self.bands``.
            source_id: If provided, recomputes the residual for that source
                before computing chi.
            imgtype: Image type used for the residual calculation. Defaults
                to ``'science'``.
            overwrite: Reserved for future use. Defaults to ``True``.

        Returns:
            dict[str, numpy.ndarray] or numpy.ndarray: Chi image array(s).
        """
        if bands is None:
            bands = self.bands
        elif np.isscalar(bands):
            bands = [bands,]
        chis = {}

        for band in bands:
            # Skip bands that were not staged (e.g., all weight pixels are zero)
            if band not in self.images:
                self.logger.debug(f'Band {band} not in staged images. Skipping.')
                continue
                
            if source_id is not None:
                residual = self.build_residual_image(band, source_id, imgtype, overwrite)
                chi = residual * np.sqrt(self.get_image('weight', band))
            else:
                chi = self.get_image('residual', band) * np.sqrt(self.get_image('weight', band))
                self.set_image(chi, 'chi', band)
            
            self.headers[band]['chi'] = self.headers[band][imgtype]
            self.logger.debug(f'Built chi image for {band}')
            if len(bands) == 1:
                return chi
            else:
                chis[band] = chi
                    
        return chis

    def get_catalog(self, catalog_band='detection', catalog_imgtype='science'):
        """Return the source catalog for a given band and image type.

        Args:
            catalog_band: Band identifier for the detection catalog.
                Defaults to ``'detection'``.
            catalog_imgtype: Image type used during detection. Defaults to
                ``'science'``.

        Returns:
            astropy.table.Table: The source catalog.
        """
        return self.catalogs[catalog_band][catalog_imgtype]

    def set_catalog(self, catalog, catalog_band='detection', catalog_imgtype='science'):
        """Store a catalog in ``self.catalogs`` under the given band and image type.

        Args:
            catalog: ``astropy.table.Table`` to store.
            catalog_band: Band identifier. Defaults to ``'detection'``.
            catalog_imgtype: Image type key. Defaults to ``'science'``.
        """
        self.catalogs[catalog_band][catalog_imgtype] = catalog

    def plot_image(self, band=None, imgtype=None, tag='', show_catalog=True, catalog_band='detection', catalog_imgtype='science', show_groups=True):
        """Save a multi-page PDF of image diagnostic panels.

        For each band and image type, renders a full-field panel with an
        appropriate colour scale (log for science/model/residual, linear for
        chi, greyscale for weight/mask, colour-coded for segmap/groupmap).
        Science and model panels include a second linear-scale panel.
        Catalog positions and group boundary rectangles are overlaid when
        the corresponding flags are set.

        Args:
            band: Band identifier or list of band identifiers to plot. If
                ``None``, all available bands are plotted.
            imgtype: Image type key or tuple of keys to plot. If ``None``,
                plots every available image type for each band.
            tag: String appended to the output filename. Defaults to ``''``.
            show_catalog: If ``True``, overlay source positions from the
                detection catalog. Defaults to ``True``.
            catalog_band: Band of the detection catalog used for positions.
                Defaults to ``'detection'``.
            catalog_imgtype: Image type of the detection catalog. Defaults
                to ``'science'``.
            show_groups: If ``True``, draw group bounding boxes on science
                and model panels. Automatically disabled for group-type
                images. Defaults to ``True``.
        """
        # for each band, plot all available images: science, weight, mask, segmap, groupmap, background, rms
        if band is None:
            bands = self.get_bands()
        elif np.isscalar(band):
            bands = [band,]
        else:
            bands = band

        if self.type == 'group':
            show_groups = False

        if (tag != '') & (not tag.startswith('_')):
            tag = '_' + tag

        in_imgtype = imgtype

        outname = os.path.join(conf.PATH_FIGURES, self.filename.replace('.h5', f'_images{tag}.pdf'))
        pdf = matplotlib.backends.backend_pdf.PdfPages(outname)

        for band in bands:
            # Skip bands that weren't loaded (e.g., all weight pixels are zero)
            if (self.type != 'mosaic') and (band not in self.data):
                self.logger.debug(f'Band {band} not in data. Skipping plot_image.')
                continue
                
            if in_imgtype is None:
                if self.type == 'mosaic':
                    imgtypes = self.data.keys()
                else:
                    imgtypes = self.data[band].keys()
            elif np.isscalar(in_imgtype):
                imgtypes = [in_imgtype,]
            else:
                imgtypes = in_imgtype

            
            for imgtype in imgtypes:
                if imgtype.startswith('psf'):
                    continue

                if self.type == 'mosaic':
                    if imgtype not in self.data.keys():
                        continue
                else:
                    if imgtype not in self.data[band].keys():
                        continue

                fig = plt.figure(figsize=(20,20))
                ax = fig.add_subplot(projection=self.get_wcs(band))
                ax.set_title(f'{band} {imgtype} {tag}')


                self.logger.debug(f'Gathering image: {band} {imgtype}')
                image = self.get_image(band=band, imgtype=imgtype)

                background = 0
                if (imgtype in ('science',)) & self.get_property('subtract_background', band=band):
                    background = self.get_background(band)

                if imgtype in ('science', 'model', 'residual'):
                    # log-scaled
                    vmax, rms = np.nanpercentile(image, q=99), self.get_property('rms', band=band)
                    if vmax < rms:
                        vmax = 3*rms
                    norm = LogNorm(rms, vmax)
                    options = dict(cmap='Greys', norm=norm, origin='lower')
                    im = ax.imshow(image - background, **options)
                    # fig.colorbar(im, orientation="horizontal", pad=0.2)
                    pixscl = self.pixel_scales[band][0].to(u.deg).value, self.pixel_scales[band][1].to(u.deg).value
                    if self.type == 'brick':
                        brick_buffer_pix = conf.BRICK_BUFFER.to(u.deg).value / pixscl[0], conf.BRICK_BUFFER.to(u.deg).value / pixscl[1]
                        # Rectangle takes (xy, width, height). self.size is
                        # (dec_height, ra_width), so width comes from size[1] and the
                        # x pixel scale, height from size[0] and the y pixel scale.
                        ax.add_patch(Rectangle(brick_buffer_pix,
                                        self.size[1].to(u.deg).value / pixscl[0],
                                        self.size[0].to(u.deg).value / pixscl[1],
                                        fill=False, alpha=0.3, edgecolor='purple', linewidth=1))
                    # show centroids
                    if show_catalog:
                        self._overlay_catalog(ax, band, catalog_band, catalog_imgtype,
                                              marker=imgtype not in ('residual',))

                    # show group extents
                    if show_groups:
                        try:
                            groupmap = self.get_image(band=band, imgtype='groupmap')
                        except (KeyError, AttributeError) as e:
                            self.logger.debug(f'Groupmap not found for {band}, transferring maps: {e}')
                            self.transfer_maps(bands=band)
                            groupmap = self.get_image(band=band, imgtype='groupmap')

                        for group_id in tqdm(self.group_ids[catalog_band][catalog_imgtype]):

                            # use groupmap from brick to get position and buffsize
                            if group_id not in groupmap:
                                self.logger.debug(f'Group #{group_id} not found in groupmap! Skipping.')
                                continue
                            if band == 'detection':
                                idy, idx = (groupmap==group_id).nonzero()
                            else:
                                idy, idx = groupmap[group_id]
                            group_npix = len(idx)
                            if group_npix == 0:
                                self.logger.debug(f'No pixels belong to group #{group_id}! Skipping.')
                                continue
                            xlo, xhi = np.min(idx), np.max(idx) + 1
                            ylo, yhi = np.min(idy), np.max(idy) + 1
                            group_width = xhi - xlo
                            group_height = yhi - ylo

                            buffsize = (conf.GROUP_BUFFER.to(u.deg) / self.pixel_scales[band][0].to(u.deg)).value,\
                                         (conf.GROUP_BUFFER.to(u.deg) / self.pixel_scales[band][1].to(u.deg)).value

                            xlo -= buffsize[0]
                            ylo -= buffsize[1]
                            bdx, bdy = group_width + 2 * buffsize[0], group_height + 2 * buffsize[1]

                            rect = Rectangle((xlo, ylo), bdx, bdy, fill=False, alpha=0.3,
                                                    edgecolor='red', zorder=3, linewidth=1)
                            ax.add_patch(rect)
                            ax.annotate(str(group_id), (xlo, ylo), color='r', fontsize=2)

                    fig.tight_layout()
                    pdf.savefig(fig)
                    plt.close()

                    # lin-scaled
                    fig = plt.figure(figsize=(20,20))
                    ax = fig.add_subplot(projection=self.get_wcs(band))
                    ax.set_title(f'{band} {imgtype} {tag}')
                    options = dict(cmap='RdGy', vmin=-5*self.get_property('rms', band=band), vmax=5*self.get_property('rms', band=band), origin='lower')
                    im = ax.imshow(image - background, **options)
                    # fig.colorbar(im, orientation="horizontal", pad=0.2)
                    if self.type == 'brick':
                        # width/height must be in PIXELS. self.size is an angle, so
                        # passing .value drew a rectangle a tenth of a pixel across.
                        ax.add_patch(Rectangle(brick_buffer_pix,
                                     self.size[1].to(u.deg).value / pixscl[0],
                                     self.size[0].to(u.deg).value / pixscl[1],
                                     fill=False, alpha=0.3, edgecolor='purple', linewidth=1))
                    if show_catalog:
                        self._overlay_catalog(ax, band, catalog_band, catalog_imgtype,
                                              marker=False)
                    fig.tight_layout()

                if imgtype in ('chi'):
                    options = dict(cmap='RdGy', vmin=-3, vmax=3)
                    im = ax.imshow(image, **options)
                    # fig.colorbar(im, orientation="horizontal", pad=0.2)
                    if show_catalog:
                        self._overlay_catalog(ax, band, catalog_band, catalog_imgtype,
                                              marker=False)
                    fig.tight_layout()
                
                if imgtype in ('weight', 'mask'):
                    options = dict(cmap='Greys', vmin=np.nanmin(image), vmax=np.nanmax(image))
                    im = ax.imshow(image, **options)
                    # fig.colorbar(im, orientation="horizontal", pad=0.2)
                    if show_catalog:
                        self._overlay_catalog(ax, band, catalog_band, catalog_imgtype,
                                              marker=True)
                    fig.tight_layout()
            
                if imgtype in ('segmap', 'groupmap'):
                    if band != 'detection':
                    #    self.logger.warning(f'plot_image for {band} {imgtype} is NOT IMPLEMENTED YET.')
                        # get the map + identify pixels in fake image
                        groupmap = self.get_image('groupmap', band=band)
                        segmap = self.get_image('segmap', band=band)
                        source_ids = [sid for sid in segmap.keys()]
                        cmap = plt.get_cmap('rainbow', len(source_ids))
                        img = self.get_image('mask', band=band).copy().astype(np.int16)  #[src]
                        # Bricks and mosaics have no self.group_id, and they reach this
                        # branch too (build_bricks/update_bricks call plot_image with
                        # imgtype=None once maps have been transferred). Shade every
                        # group for them instead of the one group a Group knows about.
                        if self.type == 'group':
                            y, x = groupmap[self.group_id]
                            img[y, x] = 1
                        else:
                            for gy, gx in groupmap.values():
                                img[gy, gx] = 1
                        colors = ['white','grey']
                        bounds = [0, 1, 2]
                        for i, sid in enumerate(source_ids):
                            img[segmap[sid][0], segmap[sid][1]] = i + 2
                            colors.append(cmap(i))
                            bounds.append(i + 3)
                        # make a color map of fixed colors
                        cust_cmap = ListedColormap(colors)
                        norm = BoundaryNorm(bounds, cust_cmap.N)
                        ax.imshow(img, cmap=cust_cmap, norm=norm, origin='lower')
                        continue
                    if np.sum(image!=0) == 0:
                        continue
                    options = dict(cmap='prism', vmin=np.min(image[image!=0]), vmax=np.max(image))
                    image = image.copy().astype('float')
                    image[image==0] = np.nan
                    im = ax.imshow(image, **options)
                    # fig.colorbar(im, orientation="horizontal", pad=0.2)
                    if show_catalog:
                        self._overlay_catalog(ax, band, catalog_band, catalog_imgtype,
                                              marker=False)
                    fig.tight_layout()

                pdf.savefig(fig)
                plt.close()

        self.logger.info(f'Saving figure: {outname}') 
        pdf.close()

    def plot_summary(self, source_id=None, group_id=None, bands=None, stage=None, tag=None, catalog_band='detection', catalog_imgtype='science', overwrite=True):
        """Save a 4x4 per-source (or per-group) summary PDF.

        For each source / group and band, produces a 4×4 grid of panels
        showing the science image, model, residual, chi map, weight, 2-D
        background, pixel-assignment map, PSF profile, X/Y slice profiles
        with model overplots, and a cumulative chi CDF. Statistical
        annotations (chi-squared, position, shape, flux) are printed on the
        figure.

        Args:
            source_id: Scalar or list of source IDs to summarize. If
                ``None`` and ``group_id`` is also ``None``, all tracked
                sources are plotted. The special string ``'group'`` plots
                group-level statistics.
            group_id: If provided, restricts the plot to sources belonging
                to this group. Superseded by ``source_id``.
            bands: List of band identifiers. If ``None``, uses all non-
                detection bands.
            stage: Model-tracker stage to read statistics from. If
                ``None``, uses the maximum available stage in
                ``self.model_tracker['group']``.
            tag: String prepended to the output filename. Defaults to
                ``None``.
            catalog_band: Detection catalog band. Defaults to
                ``'detection'``.
            catalog_imgtype: Detection catalog image type. Defaults to
                ``'science'``.
            overwrite: Unused; reserved for future use. Defaults to
                ``True``.
        """
        # show the group or source image, model, residuals, background, psf, distributions + statistics

        # This routine reads self.group_id and self.model_tracker['group'] throughout,
        # so it only makes sense for a Group. Say so plainly rather than failing later
        # with an AttributeError from deep inside the plotting code.
        if self.type != 'group':
            self.logger.warning(f'plot_summary is only implemented for groups, not for a '
                                f'{self.type}. Skipping.')
            return

        if bands is None:
            bands = self.get_bands()
            if 'detection' in bands:
                bands = bands[bands!='detection']
        elif np.isscalar(bands):
            bands = [bands,]

        if stage is None:
            stage = np.max(list(self.model_tracker['group'].keys()))

        catalog = self.get_catalog(catalog_band, catalog_imgtype)

        if source_id is None:
            if group_id is None:
                sources = list(self.model_tracker.keys())
            else:
                # the detection catalog column is 'id' (added in Brick.extract);
                # there has never been a 'source_id' column
                sources = [x for x in self.model_tracker.keys() if x in catalog['id'][catalog['group_id']==group_id]]
        else:
            if np.isscalar(source_id):
                sources = [source_id,]
            else:
                sources = source_id

        self.build_all_images(bands=bands, reconstruct=False)

        for source_id in sources:
            fnsrc = ''
            if source_id != 'group':
                fnsrc  = f'S{source_id}_'
            if tag is not None:
                fnsrc += f'{tag}_'
            outname = os.path.join(conf.PATH_FIGURES, fnsrc + self.filename.replace('.h5', '_summary.pdf'))
            pdf = matplotlib.backends.backend_pdf.PdfPages(outname)

            for band in self.model_tracker[source_id][stage]:
                if band not in conf.BANDS: continue # something else

                bandname = 'detection'
                if band != 'detection':
                    bandname = conf.BANDS[band]['name']

                # set up
                fig, axes = plt.subplots(ncols=4, nrows=4, figsize=(15, 15))

                [ax.tick_params(labelbottom=False, labelleft=False) for ax in axes[0:3,:].flatten()]

                # information
                [ax.axis('off') for ax in axes[0, 1:-1]]
                if source_id == 'group':
                    axes[0,1].text(0, 1, f'Group #{self.group_id} (Brick #{self.brick_id})', transform=axes[0,1].transAxes) 
                    axes[0,1].text(0, 0.8, f'N = {len(self.source_ids)} sources {self.source_ids}', transform=axes[0,1].transAxes) 
                    stats = self.model_tracker['group'][stage]['total']
                    axes[0,1].text(0, 0.7, f'Total  $\chi^2_N$ = {stats["rchisq"]:2.2f} ({stats["rchisqmodel"]:2.2f}) N(DOF) = {stats["ndof"]}', transform=axes[0,1].transAxes)
                    axes[0,1].text(0, 0.6, f'        <$\chi$> = {stats["chi_pc50"]:2.2f} | $\sigma$($\chi$) = {stats["chi_pc84"] - stats["chi_pc16"]:2.2f} | $K^2$ = {stats["chi_k2"]:2.2f}', transform=axes[0,1].transAxes)
                    stats = self.model_tracker['group'][stage][band]
                    axes[0,1].text(0, 0.5, f'{conf.BANDS[band]["name"]}  $\chi^2_N$ = {stats["rchisq"]:2.2f} ({stats["rchisqmodel"]:2.2f}) N(DOF) = {stats["ndof"]}', transform=axes[0,1].transAxes)
                    axes[0,1].text(0, 0.4, f'        <$\chi$> = {stats["chi_pc50"]:2.2f} | $\sigma$($\chi$) = {stats["chi_pc84"] - stats["chi_pc16"]:2.2f} | $K^2$ = {stats["chi_k2"]:2.2f}', transform=axes[0,1].transAxes)

                else:
                    model = self.model_tracker[source_id][stage]['model']
                    axes[0,1].text(0, 1, f'Source #{source_id} (Group #{self.group_id}, Brick #{self.brick_id})', transform=axes[0,1].transAxes)
                    axes[0,1].text(0, 0.8, f'Model type: {model.name}', transform=axes[0,1].transAxes)
                    stats = self.model_tracker[source_id][stage]['total']
                    axes[0,1].text(0, 0.7, f'Total  $\chi^2_N$ = {stats["rchisq"]:2.2f} ({stats["rchisqmodel"]:2.2f}) N(DOF) = {stats["ndof"]}', transform=axes[0,1].transAxes)
                    axes[0,1].text(0, 0.6, f'        <$\chi$> = {stats["chi_pc50"]:2.2f} | $\sigma$($\chi$) = {stats["chi_pc84"] - stats["chi_pc16"]:2.2f} | $K^2$ = {stats["chi_k2"]:2.2f}', transform=axes[0,1].transAxes)
                    stats = self.model_tracker[source_id][stage][band]
                    axes[0,1].text(0, 0.5, f'{conf.BANDS[band]["name"]}  $\chi^2_N$ = {stats["rchisq"]:2.2f} ({stats["rchisqmodel"]:2.2f}) N(DOF) = {stats["ndof"]}', transform=axes[0,1].transAxes)
                    axes[0,1].text(0, 0.4, f'        <$\chi$> = {stats["chi_pc50"]:2.2f} | $\sigma$($\chi$) = {stats["chi_pc84"] - stats["chi_pc16"]:2.2f} | $K^2$ = {stats["chi_k2"]:2.2f}', transform=axes[0,1].transAxes)

                    source = get_params(model)
                    mag, mag_err = source[f'{band}_mag'].value, source[f'{band}_mag_err']
                    flux, flux_err = source[f'{band}_flux_ujy'].value, source[f'{band}_flux_ujy_err'].value
                    zpt = source[f'_{band}_zpt']
                    str_fracdev = ''
                    if isinstance(model, FixedCompositeGalaxy):
                        fracdev, fracdev_err = source['fracdev'], source['fracdev_err']
                        str_fracdev = r'$\mathcal{F}$(Dev)' + f'{fracdev:2.2f}+/-{fracdev_err:2.2f}'
                    axes[0,1].text(0, 0.3, f'{bandname}: {mag:2.2f}+/-{mag_err:2.2f} AB {flux:2.2f}+/-{flux_err:2.2f} uJy (zpt = {zpt}) {str_fracdev}', transform=axes[0,1].transAxes)
                    pos = source['ra'], source['dec']
                    axes[0,1].text(0, 0.2, f'Position:   ({pos[0]:2.2f}, {pos[1]:2.2f})', transform=axes[0,1].transAxes)
                    if isinstance(model, (ExpGalaxy, DevGalaxy)) and not isinstance(model, SimpleGalaxy):
                        reff, reff_err = source['reff'].value, source['reff_err'].value
                        ba, ba_err = source['ba'], source['ba_err']
                        pa, pa_err = source['pa'].value, source['pa_err'].value
                        axes[0,1].text(0, 0.1, r'Shape:   $R_{\rm eff} = $' + f'{reff:2.2f}+/-{reff_err:2.2f}\" $b/a$ = {ba:2.2f}+/{ba_err:2.2f}  $\\theta$ = {pa:2.1f}+/-{pa_err:2.1f}'+r'$\degree$', transform=axes[0,1].transAxes)
                    elif isinstance(model, FixedCompositeGalaxy):
                        for skind, yloc in zip(('_exp', '_dev'), (0.1, 0.0)):
                            reff, reff_err = source[f'reff{skind}'].value, source[f'reff{skind}_err'].value
                            ba, ba_err = source[f'ba{skind}'], source[f'ba{skind}_err']
                            pa, pa_err = source[f'pa{skind}'].value, source[f'pa{skind}_err'].value
                            axes[0,1].text(0, yloc, f'Shape {skind[1:]}:   '+r'$R_{\rm eff} = $' + f'{reff:2.2f}+/-{reff_err}\" $b/a$ = {ba:2.2f}+/{ba_err:2.2f}  $\\theta$ = {pa:2.2f}+/-{pa_err:2.2f}', transform=axes[0,1].transAxes)

                

                groupmap = self.get_image('groupmap', band=band)
                segmap = self.get_image('segmap', band=band)
                source_ids = [sid for sid in segmap.keys()]
                cmap = plt.get_cmap('rainbow', len(source_ids))
                pixscl = self.pixel_scales[band]
                histbins = np.linspace(-3, 3, 20)
                # Measured through get_psf_fwhm rather than off psfmodel.img
                # directly: that attribute is the first PsfEx basis, not the PSF
                # evaluated anywhere, and it is in stamp pixels, which are not
                # image pixels unless the stamp sampling is 1.
                hwhm = get_psf_fwhm(self.get_psfmodel(band=band),
                                    pixscl[0]).to(u.arcsec).value / 2.
                
                cutout = self.data[band]['science']
                upper = self.wcs[band].pixel_to_world(cutout.shape[1], cutout.shape[0])
                lower = self.wcs[band].pixel_to_world(-1, -1)

                if source_id == 'group':
                    position = self.position
                    target_size = self.buffsize
                else:
                    ira, idec = catalog['ra'][catalog['id'] == source_id], catalog['dec'][catalog['id'] == source_id]
                    position = SkyCoord(ira, idec)
                    if source_id not in segmap:
                        self.logger.warning(f'Source {source_id} missing segmap for band {band}. Skipping plot segment.')
                        continue
                    idy, idx = segmap[source_id]
                    xlo, xhi = np.min(idx), np.max(idx)
                    ylo, yhi = np.min(idy), np.max(idy)
                    group_width = xhi - xlo
                    group_height = yhi - ylo
                    target_upper = self.wcs[band].pixel_to_world(group_height, group_width)
                    target_lower = self.wcs[band].pixel_to_world(0, 0)
                    target_size = ((target_lower.ra - target_upper.ra) * np.cos(np.deg2rad(self.position.dec.to(u.degree).value)) + 2 * conf.GROUP_BUFFER), \
                                    (target_upper.dec - target_lower.dec + 2 * conf.GROUP_BUFFER)

                extent = np.array([0.,0.,0.,0.])
                extent[0], extent[2] = dcoord_to_offset(lower, position)
                extent[1], extent[3] = dcoord_to_offset(upper, position)

                peakx = np.argmin(np.abs(np.linspace(extent[0], extent[1], cutout.shape[1])))
                peaky = np.argmin(np.abs(np.linspace(extent[2], extent[3], cutout.shape[0])))

                dx = target_size[0].to(u.arcsec).value / 2. # RA
                dy = target_size[1].to(u.arcsec).value / 2. # DEC
                ds = np.max([dx, dy])
                xlim, ylim = [-ds, ds],[-ds, ds]
                [ax.set(xlim=xlim, ylim=ylim) for ax in axes[:3].flatten()]

                dims = (xlim[1]-xlim[0], ylim[1]-ylim[0])

                pos = dims[0] * (-4/10.), dims[1] * (-4/10.)
                for ax in axes[0:3,:].flatten():
                    if ax in axes[0, 1:3].flatten():
                        continue
                    beam = Circle(pos, hwhm, color='grey')
                    ax.add_patch(beam)
                

                # science image
                img = self.get_image('science', band=band).copy()   #[src]
                background = 0
                if self.get_property('subtract_background', band=band):
                    background = self.get_background(band)
                if not np.isscalar(background):
                    background = background   #[src]
                img -= background
                rms = self.get_property('rms', band=band)
                vmax = np.nanpercentile(img, 99)
                vmin = np.nanpercentile(img, 50)
                axes[0,0].imshow(img, cmap='RdGy', norm=SymLogNorm(rms, 0.5, -vmax, vmax), extent=extent, origin='lower')
                axes[0,0].text(0.05, 0.90, bandname, transform=axes[0,0].transAxes, fontweight='bold')
                target_scale = np.round(self.pixel_scales[band][0].to(u.arcsec).value * dims[0] / 3.).astype(int) # arcsec
                target_scale = np.max([1, target_scale])
                target_center = 0.75
                xmin, xmax = target_center - target_scale/dims[0]/2., target_center + target_scale/dims[0]/2.
                axes[0,0].axhline(dims[1] * (-4/10.), xmin, xmax, c='k')
                axes[0,0].text(target_center, 0.12, f'{target_scale}\"', transform=axes[0,0].transAxes, fontweight='bold', horizontalalignment='center')
                
                axes[3,3].axvline(0, ls='dashed', c='grey')
                axes[3,3].axvline(-1, ls='dotted', c='grey')
                axes[3,3].axvline(1, ls='dotted', c='grey')
                axes[3,3].axhline(0.5, ls='dashed', c='grey')
                axes[3,3].axhline(0.16, ls='dotted', c='grey')
                axes[3,3].axhline(0.84, ls='dotted', c='grey')
                img = self.get_image('science', band=band).copy() * np.sqrt(self.get_image('weight', band=band).copy())
                # axes[3,3].hist(img[groupmap>0].flatten(), color='grey', histtype='step', bins=histbins)
                xcum, ycum = cumulative(img[groupmap[self.group_id][0], groupmap[self.group_id][1]])
                axes[3,3].plot(xcum, ycum, color='grey', alpha=0.3)
                model_patch = []
                for i, sid in enumerate(source_ids):
                    # axes[3,3].hist(img[segmap==sid].flatten(), color=cmap(i), histtype='step', bins=histbins)
                    if (source_id == 'group') or (sid == source_id):
                        xcum, ycum = cumulative(img[segmap[sid][0], segmap[sid][1]])
                        axes[3,3].plot(xcum, ycum, color=cmap(i), alpha=0.3)
                    if source_id == 'group':
                        center_position = self.position
                    else:
                        ira, idec = catalog['ra'][catalog['id'] == source_id], catalog['dec'][catalog['id'] == source_id]
                        center_position = SkyCoord(ira, idec)
                    ira, idec = catalog['ra'][catalog['id'] == sid], catalog['dec'][catalog['id'] == sid]
                    ixc, iyc = dcoord_to_offset(SkyCoord(ira, idec), center_position)
                    axes[0,0].scatter(ixc, iyc, facecolors='none', edgecolors=cmap(i))
                    model = self.model_catalog[sid] 
                    ra, dec = model.pos.ra, model.pos.dec
                    xc, yc = dcoord_to_offset(SkyCoord(ra*u.deg, dec*u.deg), center_position)

                    if isinstance(model, (PointSource, SimpleGalaxy)):
                        model_patch += [Circle((xc, yc), hwhm, fc="none", ec=cmap(i)),]
                    elif isinstance(model, (ExpGalaxy, DevGalaxy)) and not isinstance(model, SimpleGalaxy):
                        shape = model.getShape()
                        width, height = shape.re * shape.ab, shape.re
                        angle = np.rad2deg(shape.theta)
                        model_patch += [Ellipse((xc, yc), width, height, angle=angle, fc="none", ec=cmap(i)),]
                    elif isinstance(model, (FixedCompositeGalaxy)):
                        shape = model.shapeExp
                        width, height = shape.re * shape.ab, shape.re
                        angle = np.rad2deg(shape.theta)
                        model_patch += [Ellipse((xc, yc), width, height, angle=angle, fc="none", ec=cmap(i)),]
                        shape = model.shapeDev
                        width, height = shape.re * shape.ab, shape.re
                        angle = np.rad2deg(shape.theta)
                        model_patch += [Ellipse((xc, yc), width, height, angle=angle, fc="none", ec=cmap(i)),]

                    
                    for ax in (axes[0,0], axes[0,3]):
                        ax.scatter(xc, yc, color=cmap(i), marker='+')
                        ax.annotate(int(sid), (xc, yc), (xc-0.1, yc-0.1), color=cmap(i), horizontalalignment='right', verticalalignment='top')
                    for ax in axes[1:3,:].flatten():
                        ax.scatter(xc, yc, color=cmap(i), marker='+')

                for ax in (axes[0,0], axes[0,3]):
                    [ax.add_patch(copy.copy(mp)) for mp in model_patch]
                for ax in axes[1:3,:].flatten():
                    [ax.add_patch(copy.copy(mp)) for mp in model_patch]



                # detection image
                if 'detection' in self.bands:
                    img = self.get_image('science', band='detection').copy()   #[src]
                    background = 0
                    if self.get_property('subtract_background', band='detection'):
                        background = self.get_background(band)
                    img -= background
                    srms = self.get_property('clipped_rms', band='detection')
                    svmax = np.nanmax(img)
                    axes[0,3].imshow(img, cmap='RdGy', norm=SymLogNorm(srms, 0.5, -svmax, svmax), extent=extent, origin='lower')
                    axes[0,3].text(0.05, 0.90, 'detection', transform=axes[0,3].transAxes, fontweight='bold')
                    axes[0,3].axhline(dims[1] * (-4/10.), xmin, xmax, c='k')
                    axes[0,3].text(target_center, 0.12, f'{target_scale}\"', transform=axes[0,3].transAxes, fontweight='bold', horizontalalignment='center')

                # science image
                img = self.get_image('science', band=band).copy()   #[src]
                axes[1,0].imshow(img, cmap='Greys', norm=LogNorm(vmin, vmax), extent=extent, origin='lower')
                axes[1,0].text(0.05, 0.90, 'Science', transform=axes[1,0].transAxes, fontweight='bold')
                axes[1,0].axhline(dims[1] * (-4/10.), xmin, xmax, c='k')
                axes[1,0].text(target_center, 0.12, f'{target_scale}\"', transform=axes[1,0].transAxes, fontweight='bold', horizontalalignment='center')

                px = np.linspace(extent[2], extent[3], np.shape(img)[0])
                py = img[:,peakx]
                wgt = self.get_image('weight', band=band).copy()   #[src]
                epy = np.where(wgt<=0, 0, 1/np.sqrt(wgt))[:,peakx]
                max1 = np.nanmax(py + 3*epy)

                axes[3,1].errorbar(px[epy>0], py[epy>0], yerr=epy[epy>0], c='k', capsize=0, marker='.', ls='')
                axes[3,1].errorbar(px[epy==0], py[epy==0], yerr=epy[epy==0], mfc='none', mec='k', capsize=0, marker='.', ls='')
                axes[3,1].axvline(0, ls='dashed', c='grey')
                axes[3,1].axhline(0, ls='solid', c='grey')
                axes[3,1].axhline(-rms, ls='dotted', c='grey')
                axes[3,1].axhline(rms, ls='dotted', c='grey')
                axes[3,1].text(0.05, 0.90, f'$X=0$ Slice', transform=axes[3,1].transAxes, fontweight='bold')
                
                px = np.linspace(extent[0], extent[1], np.shape(img)[1])
                py = img[peaky]
                wgt = self.get_image('weight', band=band).copy()   #[src]
                epy = np.where(wgt<=0, 0, 1/np.sqrt(wgt))[peaky]
                max2 = np.nanmax(py + 3*epy)
                axes[3,2].errorbar(px[epy>0], py[epy>0], yerr=epy[epy>0], c='k', capsize=0, marker='.', ls='')
                axes[3,2].errorbar(px[epy==0], py[epy==0], yerr=epy[epy==0], mfc='none', mec='k', capsize=0, marker='.', ls='')
                axes[3,2].axvline(0, ls='dashed', c='grey')
                axes[3,2].axhline(0, ls='solid', c='grey')
                axes[3,2].axhline(-rms, ls='dotted', c='grey')
                axes[3,2].axhline(rms, ls='dotted', c='grey')
                axes[3,2].text(0.05, 0.90, f'$Y=0$ Slice', transform=axes[3,2].transAxes, fontweight='bold')

                if np.isnan(max1): max1 = 0
                if np.isnan(max2): max2 = 0
                axes[3,1].set(xlim=xlim, xlabel='arcsec', ylim=(-3*rms, np.max([max1, max2])))
                axes[3,2].set(xlim=ylim, xlabel='arcsec', ylim=(-3*rms, np.max([max1, max2])))

                # model image
                img = self.get_image('model', band=band).copy()   #[src]
                axes[1,1].imshow(img, cmap='Greys', norm=LogNorm(vmin, vmax), extent=extent, origin='lower')
                axes[1,1].text(0.05, 0.90, 'Model', transform=axes[1,1].transAxes, fontweight='bold')
                axes[1,1].axhline(dims[1] * (-4/10.), xmin, xmax, c='k')
                axes[1,1].text(target_center, 0.12, f'{target_scale}\"', transform=axes[1,1].transAxes, fontweight='bold', horizontalalignment='center')

                # px = np.linspace(extent[2], extent[3], np.shape(img)[0])
                # py = img[:,peakx]
                # axes[3,1].plot(px, py, color='g')

                # px = np.linspace(extent[0], extent[1], np.shape(img)[1])
                # py = img[peaky]
                # axes[3,2].plot(px, py, color='g')

                nx, ny = np.shape(img)
                # image-grid stamp: .img is on the model's own grid for PSF_SAMP != 1
                psf = native_psf_stamp(self.get_psfmodel(band))
                scl = 1
                zoomed_psf = ndimage.zoom(psf, scl)
                zoomed_psf /= np.sum(zoomed_psf)
                zoomed_wcs = read_wcs(self.wcs[band], scl)
                tr_img = Image(
                    data=np.zeros((scl*nx, scl*ny)),
                    invvar=np.ones((scl*nx, scl*ny)),
                    psf=PixelizedPSF(zoomed_psf),
                    wcs=zoomed_wcs,
                    photocal=FluxesPhotoCal(band),
                    sky=ConstantSky(0)
                    )
                srcs = []
                for i, sid in enumerate(self.source_ids):
                    isrc = self.model_catalog[sid]
                    srcs.append(isrc)

                    img = Tractor([tr_img,], Catalog(*[isrc,])).getModelImage(0) * scl**2
                    flux = isrc.getBrightness().getFlux(band)
                    eflux = np.sqrt(isrc.variance.getBrightness().getFlux(band))
                    frac = eflux / flux
                    inx, iny = np.shape(img)

                    ipeakx = np.argmin(np.abs(np.linspace(extent[0], extent[1], iny))) 
                    ipeaky = np.argmin(np.abs(np.linspace(extent[2], extent[3], inx)))
                    
                    px = np.linspace(extent[2], extent[3], inx)
                    py = img[:,ipeakx]
                    py_lo = py * (1 - frac)
                    py_hi = py * (1 + frac)
                    axes[3,1].errorbar(px, py, yerr=np.abs(py*frac), c=cmap(i), capsize=0, marker='.', ls='')
                    axes[3,1].plot(px, py, c=cmap(i), marker='none')
                    if (source_id == 'group') | (sid == source_id):
                        axes[3,1].fill_between(px, py_lo, py_hi, color=cmap(i), alpha=0.5)

                    px = np.linspace(extent[0], extent[1], iny)
                    py = img[ipeaky]
                    py_lo = py * (1 - frac)
                    py_hi = py * (1 + frac)
                    axes[3,2].errorbar(px, py, yerr=np.abs(py*frac), c=cmap(i), capsize=0, marker='.', ls='')
                    axes[3,2].plot(px, py, c=cmap(i), marker='none')
                    if (source_id == 'group') | (sid == source_id):
                        axes[3,2].fill_between(px, py_lo, py_hi, color=cmap(i), alpha=0.5)

                img = Tractor([tr_img,], Catalog(*srcs)).getModelImage(0) * scl**2
                inx, iny= np.shape(img)
                ipeakx = np.argmin(np.abs(np.linspace(extent[0], extent[1], iny))) 
                ipeaky = np.argmin(np.abs(np.linspace(extent[2], extent[3], inx)))

                px = np.linspace(extent[2], extent[3], inx)
                py = img[:,ipeakx]
                axes[3,1].plot(px, py, color='grey', zorder=-99)

                px = np.linspace(extent[0], extent[1], iny)
                py = img[ipeaky]
                axes[3,2].plot(px, py, color='grey', zorder=-99)

                # residual image
                img = self.get_image('residual', band=band).copy()   #[src]
                axes[1,2].imshow(img, cmap='RdGy', norm=Normalize(-3*rms, 3*rms), extent=extent, origin='lower')
                axes[1,2].text(0.05, 0.90, 'Residual', transform=axes[1,2].transAxes, fontweight='bold')
                axes[1,2].axhline(dims[1] * (-4/10.), xmin, xmax, c='k')
                axes[1,2].text(target_center, 0.12, f'{target_scale}\"', transform=axes[1,2].transAxes, fontweight='bold', horizontalalignment='center')

                px = np.linspace(extent[2], extent[3], np.shape(img)[0])
                py = img[:,peakx]
                wgt = self.get_image('weight', band=band).copy()   #[src]
                epy = np.where(wgt<=0, 0, 1/np.sqrt(wgt))[:,peakx]
                axes[3,1].errorbar(px, py, yerr=epy, c='g', capsize=0, marker='.', ls='')

                px = np.linspace(extent[0], extent[1], np.shape(img)[1])
                py = img[peaky]
                wgt = self.get_image('weight', band=band).copy()   #[src]
                epy = np.where(wgt<=0, 0, 1/np.sqrt(wgt))[peaky]
                axes[3,2].errorbar(px, py, yerr=epy, c='g', capsize=0, marker='.', ls='')

                img = self.get_image('chi', band=band).copy()
                xcum, ycum = cumulative(img[groupmap[self.group_id][0], groupmap[self.group_id][1]])
                axes[3,3].plot(xcum, ycum, color='grey')
                # axes[3,3].hist(img[groupmap>0].flatten(), color='grey', histtype='step', bins=histbins)
                for i, sid in enumerate(source_ids):
                    if (source_id == 'group') or (sid == source_id):
                        # axes[3,3].hist(img[segmap==sid].flatten(), color=cmap(i), histtype='step', bins=histbins)
                        xcum, ycum = cumulative(img[segmap[sid][0], segmap[sid][1]])
                        axes[3,3].plot(xcum, ycum, color=cmap(i))
                axes[3,3].set(xlim=(-3, 3), ylim=(0, 1), xlabel='$\chi$')
                axes[3,3].text(0.05, 0.90, 'CDF($\chi$)', transform=axes[3,3].transAxes, fontweight='bold')

                # science image
                img = self.get_image('science', band=band).copy()   #[src]
                axes[1,3].imshow(img, cmap='RdGy', norm=Normalize(-3*rms, 3*rms), extent=extent, origin='lower')
                axes[1,3].text(0.05, 0.90, 'Science', transform=axes[1,3].transAxes, fontweight='bold')
                axes[1,3].axhline(dims[1] * (-4/10.), xmin, xmax, c='k')
                axes[1,3].text(target_center, 0.12, f'{target_scale}\"', transform=axes[1,3].transAxes, fontweight='bold', horizontalalignment='center')

                # weight image
                img = self.get_image('weight', band=band).copy()   #[src]
                vmax = np.nanmax(img)
                vmin = np.nanmin(img)
                axes[2,0].imshow(img, cmap='Greys', norm=Normalize(vmin, vmax), extent=extent, origin='lower')
                axes[2,0].text(0.05, 0.90, 'Weight', transform=axes[2,0].transAxes, fontweight='bold')
                axes[2,0].axhline(dims[1] * (-4/10.), xmin, xmax, c='k')
                axes[2,0].text(target_center, 0.12, f'{target_scale}\"', transform=axes[2,0].transAxes, fontweight='bold', horizontalalignment='center')

                # background
                img = self.get_image('background', band=band).copy()   #[src]
                vmin, vmax = np.nanmin(img), np.nanmax(img)
                axes[2,1].imshow(img, cmap='Greys', norm=Normalize(vmin, vmax), extent=extent, origin='lower')
                backtype = self.get_property('backtype', band=band)
                backregion = self.get_property('backregion', band=band)
                axes[2,1].text(0.05, 0.90, f'Background ({backtype}, {backregion})', transform=axes[2,1].transAxes, fontweight='bold')
                axes[2,1].axhline(dims[1] * (-4/10.), xmin, xmax, c='k')
                axes[2,1].text(target_center, 0.12, f'{target_scale}\"', transform=axes[2,1].transAxes, fontweight='bold', horizontalalignment='center')

                # mask image
                img = self.get_image('mask', band=band).copy().astype(np.int16)  #[src]
                y, x = self.get_image(band=band, imgtype='groupmap')[self.group_id]
                img[y, x] = 1
                colors = ['white','grey']
                bounds = [0, 1, 2]
                for i, sid in enumerate(source_ids):
                    img[segmap[sid][0], segmap[sid][1]] = i + 2
                    colors.append(cmap(i))
                    bounds.append(i + 3)
                # make a color map of fixed colors
                cust_cmap = ListedColormap(colors)
                norm = BoundaryNorm(bounds, cust_cmap.N)
                axes[2,2].imshow(img, cmap=cust_cmap, norm=norm, extent=extent, origin='lower')
                axes[2,2].text(0.05, 0.90, 'Pixel Assignment', transform=axes[2,2].transAxes, fontweight='bold')
                axes[2,2].axhline(dims[1] * (-4/10.), xmin, xmax, c='k')
                axes[2,2].text(target_center, 0.12, f'{target_scale}\"', transform=axes[2,2].transAxes, fontweight='bold', horizontalalignment='center')

                # chi
                img = self.get_image('chi', band=band).copy()   #[src]
                axes[2,3].imshow(img, cmap='RdGy', norm=Normalize(-3, 3), extent=extent, origin='lower')
                axes[2,3].text(0.05, 0.90, r'$\chi$', transform=axes[2,3].transAxes, fontweight='bold')
                axes[2,3].axhline(dims[1] * (-4/10.), xmin, xmax, c='k')
                axes[2,3].text(target_center, 0.12, f'{target_scale}\"', transform=axes[2,3].transAxes, fontweight='bold', horizontalalignment='center')

                # PSF
                # image-grid stamp, so the axis below is in image pixels x pixscl
                psfmodel = native_psf_stamp(self.get_psfmodel(band=band))
                pixscl = (self.pixel_scales[band][0]).to(u.arcsec).value
                xax = np.arange(-np.shape(psfmodel)[0]/2 + 0.5,  np.shape(psfmodel)[0]/2+0.5)
                [axes[3,0].plot(xax * pixscl, psfmodel[x], c='royalblue', alpha=0.5) for x in np.arange(0, np.shape(psfmodel)[1])]
                axes[3,0].axvline(0, ls='dashed', c='k')
                axes[3,0].text(0.05, 0.90, f'PSF', transform=axes[3,0].transAxes, fontweight='bold')
                
                axes[3,0].axvline(-hwhm, ls='dotted', c='grey')
                axes[3,0].axvline(hwhm, ls='dotted', c='grey')

                x = xax
                y = x.copy()
                xv, yv = np.meshgrid(x, y)
                radius = np.sqrt(xv**2 + yv**2)
                cumcurve = np.array([np.sum(psfmodel[radius<i]) for i in np.arange(0, np.shape(psfmodel)[0]/2)])
                hxax = np.arange(0, np.shape(psfmodel)[0]/2) * pixscl
                axes[3,0].plot(hxax, cumcurve, c='grey')
                allp = hxax[np.argmin(abs(cumcurve - 0.9999))]
                axes[3,0].set(xlim=(-allp, allp), yscale='log', ylim=(1e-6, 1), xlabel='arcsec')

                pdf.savefig(fig)
                plt.close()

            self.logger.info(f'Saving figure: {outname}') 
            pdf.close()

    def transfer_maps(self, bands=None, catalog_band='detection', overwrite=False):
        """Reproject segmentation and group maps from the detection band to other bands.

        For each target band, checks whether another already-mapped band
        shares the same pixel scale (in which case the existing dict is
        reused) or calls ``map_discontinuous`` to remap the detection-band
        segmap and groupmap to the target WCS and shape. Results are stored
        in ``self.data[band]['segmap']`` and ``self.data[band]['groupmap']``.

        Args:
            bands: List of band identifiers to transfer maps to. If
                ``None``, uses ``self.bands``.
            catalog_band: Source band whose maps are transferred. Defaults
                to ``'detection'``.
            overwrite: If ``True``, deletes existing segmap and groupmap
                before retransferring. Defaults to ``False``.
        """
        # rescale segmaps and groupmaps to other bands
        segmap = self.data[catalog_band]['segmap']
        groupmap = self.data[catalog_band]['groupmap']
        catalog_pixscl = np.array([self.pixel_scales[catalog_band][0].value, self.pixel_scales[catalog_band][1].value])

        if bands is None:
            bands = self.bands
        elif np.isscalar(bands):
            bands = [bands,]

        if overwrite:
            for band in bands:
                if band == catalog_band or band not in self.data: continue
                if 'groupmap' in self.data[band]:
                    del self.data[band]['groupmap']
                if 'segmap' in self.data[band]:
                    del self.data[band]['segmap']

        # loop over bands
        for band in bands:
            if band == catalog_band:
                continue
            # Skip bands that weren't loaded (e.g., all weight pixels are zero)
            if band not in self.data:
                self.logger.warning(f'Band {band} not in data. Skipping transfer_maps.')
                continue
            if ('segmap' in self.data[band]) & ('groupmap' in self.data[band]) & (not overwrite):
                self.logger.debug(f'Segmap and groupmap for {band} already exists! Skipping.')
                continue
            pixscl = np.array([self.pixel_scales[band][0].value, self.pixel_scales[band][1].value])
            
            already_made = False
            for mband in self.bands:
                if mband == catalog_band: continue
                if mband == band: continue
                if 'groupmap' in self.data[mband]:
                    mpixscl = np.array([self.pixel_scales[mband][0].value, self.pixel_scales[mband][1].value])
                    # HACK -- this is a lot stupid. Should use WCS params instead.
                    if np.isclose(pixscl, mpixscl).all():
                        already_made = True
                        break
                    
            if already_made:
                self.logger.info(f'Mapping for segmap and groupmap of {mband} to {band} already exists!')
                self.logger.debug(f'Using the {mband} mapping for {band}')
                self.data[band]['segmap']= self.data[mband]['segmap']
                self.data[band]['groupmap'] = self.data[mband]['groupmap']
                self.logger.info(f'Copied maps for segmap and groupmap of {mband} to {band} by ({mpixscl} -> {pixscl})')
            
            else:
                self.logger.info(f'Creating mapping for segmap and groupmap of {catalog_band} to {band}')
                self.data[band]['segmap']= map_discontinuous((segmap.data, segmap.wcs), self.wcs[band], np.shape(self.data[band]['science'].data), force_simple=conf.FORCE_SIMPLE_MAPPING)
                self.data[band]['groupmap'] = map_discontinuous((groupmap.data, groupmap.wcs), self.wcs[band], np.shape(self.data[band]['science'].data), force_simple=conf.FORCE_SIMPLE_MAPPING)
                self.logger.debug(f'Created maps for segmap and groupmap of {catalog_band} to {band}')

    def write(self, filetype=None, allow_update=False, filename=None):
        """Write image data, headers, and catalog to disk.

        Dispatches to ``write_hdf5``, ``write_fits``, and ``write_catalog``
        based on ``filetype``. When ``filetype`` is ``None``, writes all
        three formats if catalogs are present.

        Args:
            filetype: One of ``None`` (write all), ``'hdf5'``, ``'fits'``,
                or ``'cat'``.
            allow_update: If ``True``, existing files are updated rather
                than raising an error. Defaults to ``False``.
            filename: Output filename. If ``None``, uses
                ``self.filename``.

        Raises:
            RuntimeError: When ``filetype='cat'`` is requested but no
                catalogs are present.
        """
        if (filetype is None):
            filename = self.filename
            self.write_hdf5(allow_update=allow_update, filename=filename)
            self.write_fits(allow_update=allow_update, filename=filename.replace('.h5', '.fits'))
            if bool(self.catalogs):
                if np.sum([bool(self.catalogs[key]) for key in self.catalogs]) >= 1:
                    self.write_catalog(allow_update=allow_update, filename=filename.replace('.h5', '.cat'))
        elif filetype == 'hdf5':
            self.write_hdf5(allow_update=allow_update, filename=filename)
        elif filetype == 'fits':
            self.write_fits(allow_update=allow_update, filename=filename.replace('.h5', '.fits'))
        elif filetype == 'cat':
            if bool(self.catalogs):
                if np.sum([bool(self.catalogs[key]) for key in self.catalogs]) >= 1:
                    self.write_catalog(allow_update=allow_update, filename=filename.replace('.h5', '.cat'))
                else:
                    raise RuntimeError('Cannot write catalogs to disk as none are present!')
            else:
                raise RuntimeError('Cannot write catalogs to disk as none are present!')

    def write_fits(self, bands=None, imgtypes=None, allow_update=False, tag=None, filename=None, directory=conf.PATH_ANCILLARY):
        """Write image data to a multi-extension FITS file.

        Creates or updates a FITS file in ``directory``. Each image type for
        each band becomes a separate ``ImageHDU`` named ``{band}_{imgtype}``,
        ordered so that model/residual/chi appear directly after science.
        WCS headers are written from ``self.headers[band]``. PSF extensions
        and non-``Cutout2D`` objects (segmap/groupmap dicts) are skipped.
        Catalogs stored as ``Table`` objects are appended as ``BinTableHDU``
        extensions.

        Args:
            bands: List of band identifiers to write. If ``None``, writes
                all bands in ``self.data``.
            imgtypes: List of image type keys to include. If ``None``,
                writes all types for each band.
            allow_update: If ``True``, opens an existing file in update
                mode. Defaults to ``False``.
            tag: String inserted before ``.fits`` in the filename. Defaults
                to ``None``.
            filename: Output filename. If ``None``, uses
                ``self.filename`` with ``.h5`` replaced by ``.fits``.
            directory: Output directory path. Defaults to
                ``conf.PATH_ANCILLARY``.

        Raises:
            RuntimeError: If the file already exists and
                ``allow_update=False``.
        """
        # Brick.extract sets is_empty when detection found nothing, and detect_sources
        # already honours it -- but the writers did not, so any brick with no sources
        # crashed here or in write_catalog. getattr keeps this safe for bricks loaded
        # from HDF5 that predate the attribute.
        if getattr(self, 'is_empty', False):
            self.logger.warning(f'{self.filename}: no sources detected, skipping FITS write.')
            return

        if filename is None:
            filename = self.filename.replace('.h5', '.fits')
        if tag is not None:
            filename = filename.replace('.fits', f'_{tag}.fits')
        self.logger.info(f'Writing to {filename} (allow_update = {allow_update})')
        path = os.path.join(directory, filename)
        if os.path.exists(path):
            if not allow_update:
                raise RuntimeError(f'Cannot update {filename}! (allow_update = False)')
            else:
                # open files and add to them
                hdul = fits.open(path, mode='update')
                makenew = False
        else:
            # make new files
            hdul = fits.HDUList()
            hdul.append(fits.PrimaryHDU(header=provenance_header(
                extra=getattr(self, 'psf_aperture_correction', None))))
            makenew = True

        if bands is not None:
            write_bands = bands
        else:
            write_bands = self.data

        if np.isscalar(write_bands):
            write_bands = [write_bands,]
        
        self.logger.debug(f'... adding data to fits')
        for band in write_bands:
            for attr in self.data[band]:
                if imgtypes is not None:
                    if attr not in imgtypes: 
                        continue
                if attr.startswith('psf'): # skip this stuff.
                    continue
                if (band != 'detection') & ('map' in attr):
                    self.logger.warning(f'Writing {attr} for {band} is not possible.')
                    continue
                ext_name = f'{band}_{attr}'
                try:
                    hdul[ext_name]
                except KeyError:
                    if np.sum([(band.upper() in hdu.name) for hdu in hdul]) == 0:
                        hdul.append(fits.ImageHDU(name=ext_name))
                        self.logger.debug(f'Appended {attr} {band}')
                    else: 
                        if attr == 'model': # go after science
                            if f'{band}_SCIENCE' not in hdul:
                                idx = np.argmax([band.upper() in hdu.name for hdu in hdul])
                                hdul.insert(idx+1, fits.ImageHDU(name=ext_name))
                            else:
                                hdul.insert(hdul.index_of(f'{band}_SCIENCE')+1, fits.ImageHDU(name=ext_name))
                        elif attr == 'residual': # go after model
                            if f'{band}_MODEL' not in hdul:
                                idx = np.argmax([band.upper() in hdu.name for hdu in hdul])
                                hdul.insert(idx+1, fits.ImageHDU(name=ext_name))
                            else:
                                hdul.insert(hdul.index_of(f'{band}_MODEL')+1, fits.ImageHDU(name=ext_name))
                        elif attr == 'chi': # go after residual
                            if f'{band}_RESIDUAL' not in hdul:
                                idx = np.argmax([band.upper() in hdu.name for hdu in hdul])
                                hdul.insert(idx+1, fits.ImageHDU(name=ext_name))
                            else:
                                hdul.insert(hdul.index_of(f'{band}_RESIDUAL')+1, fits.ImageHDU(name=ext_name))
                        else:
                            idx = [hdul.index_of(hdu.name) for hdu in hdul if (band.upper() == '_'.join(hdu.name.split('_')[:-1]))][-1] + 1
                            if idx == len(hdul):
                                hdul.append(fits.ImageHDU(name=ext_name))
                            else:
                                hdul.insert(idx, fits.ImageHDU(name=ext_name))
                if not hasattr(self.data[band][attr], 'data'):
                    continue # segmap + groupmappings
                if self.data[band][attr].data.dtype == bool:
                    hdul[ext_name].data = self.data[band][attr].data.astype(int)
                else:
                    hdul[ext_name].data = self.data[band][attr].data
                # update WCS in header
                if attr in self.headers[band]:
                    for (key, value, comment) in self.headers[band]['science'].cards:
                        if key == 'EXTNAME': 
                            continue
                        hdul[ext_name].header[key] = (value, comment)
                for (key, value, comment) in self.data[band][attr].wcs.to_header().cards:
                    hdul[ext_name].header[key] = (value, comment)
                
                self.logger.debug(f'... added {attr} for {band}')

            if isinstance(self.catalogs[band], Table):
                ext_name = f'{band}_catalog'
                try:
                    hdul[ext_name]
                except KeyError:
                    hdul.append(fits.BinTableHDU(name=ext_name))
                hdul[ext_name].data = self.catalogs[band]
                
                self.logger.debug(f'... added catalog for {band}')


        if makenew:
            hdul.writeto(path, overwrite=conf.OVERWRITE)
            self.logger.info(f'Wrote to {filename} (allow_update = {allow_update})')
        else:
            hdul.flush()
            self.logger.info(f'Updated {filename} (allow_update = {allow_update})')
            

    def write_aperture_catalog(self, catalog_band=None, catalog_imgtype=None,
                               allow_update=False, tag=None, filename=None,
                               directory=conf.PATH_CATALOGS, overwrite=False):
        """Write the aperture photometry to its own FITS table, beside the catalog.

        Apertures live in a separate file rather than as extra columns on the main
        catalog for two reasons. A FITS binary table is capped at
        ``FITS_MAX_COLUMNS`` columns, and each aperture costs nine columns per
        band -- on a wide run that ceiling is reachable, and it would be reached at
        the final write, after the whole brick had been fitted. And the aperture
        measurements are a cross-check on the model photometry, not the deliverable
        itself; a diagnostic should not be able to make the science product
        unwritable.

        The table carries ``id`` plus the centroid each aperture was placed on, so
        it joins to the main catalog on ``id`` and also stands alone.

        Args:
            catalog_band: Band of the catalog the apertures were measured against.
                If ``None``, uses ``self.catalog_band``.
            catalog_imgtype: Image type of that catalog. If ``None``, uses
                ``self.catalog_imgtype``.
            allow_update: If ``True``, overwrite an existing file. Defaults to
                ``False``.
            tag: String inserted before ``.cat`` in the filename.
            filename: Output filename. If ``None``, derived from ``self.filename``.
            directory: Output directory. Defaults to ``conf.PATH_CATALOGS``.
            overwrite: If ``True``, overwrite an existing file without complaint.

        Returns:
            str or None: Path written, or ``None`` if there was nothing to write.

        Raises:
            RuntimeError: If the file exists and neither ``allow_update`` nor
                ``overwrite`` is set.
        """
        if catalog_band is None:
            catalog_band = self.catalog_band
        if catalog_imgtype is None:
            catalog_imgtype = self.catalog_imgtype

        aper = getattr(self, 'aperture_catalogs', {}).get(catalog_band, {}).get(catalog_imgtype)
        if aper is None or len(aper) == 0:
            self.logger.debug('No aperture photometry to write.')
            return None

        if filename is None:
            filename = self.filename.replace('.h5', '_apertures.cat')
        if tag is not None:
            filename = filename.replace('.cat', f'_{tag}.cat')
        path = os.path.join(directory, filename)
        if os.path.exists(path) and not (allow_update or overwrite):
            raise RuntimeError(f'Cannot update {filename}! (allow_update = False)')

        out = aper.copy()
        # brick_id is not in the aperture table itself, but a joined-up catalog of
        # many bricks needs it to disambiguate ids
        if hasattr(self, 'brick_id') and 'brick_id' not in out.colnames:
            out.add_column(Column(np.full(len(out), self.brick_id, dtype=np.int32),
                                  name='brick_id'), index=0)

        ncol = len(out.colnames)
        if ncol > FITS_MAX_COLUMNS:
            raise RuntimeError(
                f'{filename} would have {ncol} columns; a FITS binary table allows '
                f'{FITS_MAX_COLUMNS}. Trim conf.APER_DIAMETERS / APER_PSF_FACTORS / '
                f'APER_REFF_FACTORS, or reduce the bands measured.')
        if ncol > 0.9 * FITS_MAX_COLUMNS:
            self.logger.warning(f'{filename} has {ncol} columns, close to the FITS '
                                f'limit of {FITS_MAX_COLUMNS}.')

        out.meta.update({k: v for k, v in provenance_header(
            extra=getattr(self, 'psf_aperture_correction', None)).items()})
        out.write(path, overwrite=conf.OVERWRITE or allow_update or overwrite, format='fits')
        self.logger.info(f'Wrote {ncol} aperture columns for {len(out)} sources to {filename}')
        return path


    def _write_model_summary(self, catalog, irow, snapshot, ps_snapshot):
        """Write one source's modelling-stage summary, under a ``model_`` prefix.

        Keeps in the primary catalog what forced photometry would otherwise erase: the
        centroid and fluxes the morphology was solved with, that fit's chi-squared, and
        the stage-1 PointSource chi-squared to weigh it against. The complete solution,
        every statistic and the PointSource fit's own photometry included, is written
        separately by ``write_model_catalog``.

        Args:
            catalog: Table being written.
            irow: Row index of this source.
            snapshot: ``get_params`` of the solved modelling stage.
            ps_snapshot: ``get_params`` of the stage-1 PointSource fit, or None.
        """
        flat = dict(flatten_params(snapshot))
        for name in MODEL_SUMMARY_COLUMNS:
            if name in flat:
                _assign_catalog_value(catalog, f'model_{name}', flat[name], irow)
        for band in snapshot.get('_bands', ()):
            for quantity in MODEL_SUMMARY_BAND_COLUMNS:
                if f'{band}_{quantity}' in flat:
                    _assign_catalog_value(catalog, f'model_{band}_{quantity}',
                                          flat[f'{band}_{quantity}'], irow)
        ps_flat = dict(flatten_params(ps_snapshot or {}))
        for name in MODEL_SUMMARY_PS_COLUMNS:
            if name in ps_flat:
                _assign_catalog_value(catalog, f'model_ps_{name}', ps_flat[name], irow)

    def write_model_catalog(self, allow_update=False, tag=None, filename=None,
                            directory=conf.PATH_CATALOGS, overwrite=False):
        """Write the full modelling-stage solution to its own FITS table.

        The primary catalog's own columns belong to the forced photometry that follows
        the decision tree, so it carries only a summary of the modelling stage (see
        ``_write_model_summary``). This file is the rest of it, per source:

        * ``model_*`` -- every parameter, flux and statistic of the solved model,
          measured in ``MODEL_BANDS`` with morphology free.
        * ``model_ps_*`` -- the same for the stage-1 PointSource fit, the reference the
          solved model was chosen over.

        It joins to the primary catalog on ``id``, and carries ``brick_id`` and
        ``group_id`` so it also stands alone. Separate rather than more columns for the
        same reason the apertures are: a FITS table is capped at ``FITS_MAX_COLUMNS``,
        and a diagnostic should not be able to make the science product unwritable.

        Only sources whose models were solved in this session have a solution to write,
        so a photometry-only run on a reloaded brick writes nothing and leaves any
        existing file untouched -- its modelling pass wrote it.

        Args:
            allow_update: If ``True``, replace an existing file. Defaults to ``False``.
            tag: String inserted before ``.cat`` in the filename.
            filename: Output filename. If ``None``, derived from ``self.filename``.
            directory: Output directory. Defaults to ``conf.PATH_CATALOGS``.
            overwrite: If ``True``, overwrite an existing file without complaint.

        Returns:
            str or None: Path written, or ``None`` if there was nothing to write.

        Raises:
            RuntimeError: If the file exists and neither ``allow_update`` nor
                ``overwrite`` is set, or if the table would exceed the FITS column cap.
        """
        solved = [(source_id, source) for source_id, source in self.model_catalog.items()
                  if getattr(source, 'model_stage', None) is not None]
        if not solved:
            self.logger.debug('No modelling-stage solutions in memory; '
                              'not writing a model catalog.')
            return None

        if filename is None:
            filename = self.filename.replace('.h5', '_models.cat')
        if tag is not None:
            filename = filename.replace('.cat', f'_{tag}.cat')
        path = os.path.join(directory, filename)
        if os.path.exists(path) and not (allow_update or overwrite):
            raise RuntimeError(f'Cannot update {filename}! (allow_update = False)')

        out = Table()
        out['id'] = np.array([int(source_id) for source_id, __ in solved], dtype=np.int32)
        out['group_id'] = np.array([int(getattr(source, 'group_id', 0))
                                    for __, source in solved], dtype=np.int32)
        if hasattr(self, 'brick_id'):
            out.add_column(Column(np.full(len(out), self.brick_id, dtype=np.int32),
                                  name='brick_id'), index=0)
        for irow, (__, source) in enumerate(solved):
            for name, value in flatten_params(source.model_stage, prefix='model_'):
                _assign_catalog_value(out, name, value, irow)
            for name, value in flatten_params(getattr(source, 'ps_stage', None) or {},
                                              prefix='model_ps_'):
                _assign_catalog_value(out, name, value, irow)

        ncol = len(out.colnames)
        if ncol > FITS_MAX_COLUMNS:
            raise RuntimeError(
                f'{filename} would have {ncol} columns; a FITS binary table allows '
                f'{FITS_MAX_COLUMNS}. Reduce conf.MODEL_BANDS.')
        if ncol > 0.9 * FITS_MAX_COLUMNS:
            self.logger.warning(f'{filename} has {ncol} columns, close to the FITS '
                                f'limit of {FITS_MAX_COLUMNS}.')

        # The modelling stage fits MODEL_BANDS, so resolve the position step over those.
        out.meta.update(self._position_step_cards(list(conf.MODEL_BANDS)))
        out.meta.update({k: v for k, v in provenance_header(
            extra=getattr(self, 'psf_aperture_correction', None)).items()})
        out.write(path, overwrite=conf.OVERWRITE or allow_update or overwrite, format='fits')
        self.logger.info(f'Wrote the modelling solution of {len(out)} sources '
                         f'({ncol} columns) to {filename}')
        return path

    def write_hdf5(self, allow_update=False, tag=None, filename=None, directory=conf.PATH_BRICKS):
        """Serialize the entire object state to an HDF5 file.

        Uses ``recursively_save_dict_contents_to_group`` to write
        ``self.__dict__`` into the HDF5 file. Creates a new file or opens
        an existing one in append mode when ``allow_update=True``.

        Args:
            allow_update: If ``True``, opens an existing file in ``r+``
                mode. Defaults to ``False``.
            tag: String inserted before ``.h5`` in the filename. Defaults
                to ``None``.
            filename: Output filename. If ``None``, uses
                ``self.filename``.
            directory: Output directory path. Defaults to
                ``conf.PATH_BRICKS``.

        Raises:
            RuntimeError: If the file already exists and
                ``allow_update=False``.
        """
        if filename is None:
            filename = self.filename
        if tag is not None:
            filename = filename.replace('.h5', f'_{tag}.h5')
        self.logger.debug(f'Writing to {filename} (allow_update = {allow_update})')
        path = os.path.join(directory, filename) 
        if os.path.exists(path):
            if not allow_update:
                raise RuntimeError(f'Cannot update {filename}! (allow_update = False)')
            else:
                # open files and add to them
                hf = h5py.File(path, 'r+')
        else:
            # make new files
            hf = h5py.File(path, 'a')

        self.logger.debug(f'... adding attributes to hdf5')
        recursively_save_dict_contents_to_group(hf, self.__dict__)

        hf.close()
        if os.path.exists(path):
            self.logger.info(f'Updated {filename} (allow_update = {allow_update})')
        else:
            self.logger.info(f'Wrote to {filename} (allow_update = {allow_update})')


    def read_hdf5(self, filename=None, directory=conf.PATH_BRICKS):
        """Load object state from an HDF5 file and return it as a dict.

        Uses ``recursively_load_dict_contents_from_group`` to reconstruct
        the nested attribute dictionary previously saved by ``write_hdf5``.

        Args:
            filename: HDF5 filename to read. If ``None``, uses
                ``self.filename``.
            directory: Directory containing the file. Defaults to
                ``conf.PATH_BRICKS``.

        Returns:
            dict: Nested dictionary of all attributes stored in the HDF5
                file.

        Raises:
            FileNotFoundError: If the file does not exist at the expected path.
                This is deliberately an OSError subclass so that the
                ``except (IOError, FileNotFoundError)`` handlers around every
                ``load_brick`` call actually catch it.
        """
        if filename is None:
            filename = self.filename

        path = os.path.join(directory, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(f'Cannot find file at {path}!')
        hf = h5py.File(path, 'r')
        attr = recursively_load_dict_contents_from_group(hf)
        hf.close()
        return attr

    def write_catalog(self, catalog_imgtype=None, band_tag='phot', catalog_band=None, allow_update=False, tag=None, filename=None, directory=conf.PATH_CATALOGS, overwrite=False):
        """Write the photometry catalog to a FITS binary table.

        Iterates over ``self.model_catalog`` and calls ``get_params`` to
        extract per-source measurements (fluxes, magnitudes, positions,
        shapes, chi-squared statistics, group timing). New columns are added
        to the base detection catalog on the fly; existing columns are
        updated in place. Stores the updated catalog back via ``set_catalog``
        and writes to disk.

        Two stages write here, and they do not share columns. The plain flux and
        statistic columns are the forced photometry, which is the deliverable. The
        modelling stage that chose each model measured its own photometry and
        chi-squared in ``MODEL_BANDS`` with morphology free, and keeps them under a
        ``model_`` prefix, alongside a ``model_ps_`` point-source reference, so that
        remeasuring those same bands cannot erase them (see
        ``_write_model_summary``; the full solution goes to ``write_model_catalog``).
        The plain morphology columns stay with the modelling solution too: a
        photometry run that thaws a ``PHOT_PRIORS`` family writes its own values for
        that family under a band prefix instead.

        Args:
            catalog_imgtype: Image type of the catalog to update. If
                ``None``, uses ``self.catalog_imgtype``.
            band_tag: Band prefix used when renaming columns during forced
                photometry with unfrozen parameters. Defaults to
                ``'phot'``.
            catalog_band: Band identifier of the catalog. If ``None``,
                uses ``self.catalog_band``.
            allow_update: If ``True``, reads and updates an existing file.
                Defaults to ``False``.
            tag: String inserted before ``.cat`` in the filename. Defaults
                to ``None``.
            filename: Output filename. If ``None``, uses
                ``self.filename`` with ``.h5`` replaced by ``.cat``.
            directory: Output directory path. Defaults to
                ``conf.PATH_CATALOGS``.
            overwrite: If ``True``, overwrites an existing file without
                reading it. Defaults to ``False``.

        Raises:
            RuntimeError: If the file exists and both ``allow_update`` and
                ``overwrite`` are ``False``.
        """
        if getattr(self, 'is_empty', False):
            self.logger.warning(f'{self.filename}: no sources detected, skipping catalog write.')
            return

        if catalog_imgtype is None:
            catalog_imgtype = self.catalog_imgtype
        if catalog_band is None:
            catalog_band = self.catalog_band
        
        if filename is None:
            filename = self.filename.replace('.h5', '.cat')
        if tag is not None:
            filename = filename.replace('.cat', f'_{tag}.cat')
        self.logger.debug(f'Preparing catalog to be written to {filename} (allow_update = {allow_update})')
        path = os.path.join(directory, filename) 
        if os.path.exists(path):
            if overwrite:
                self.logger.warning(f'I will overwrite existing file {filename}')
                catalog = self.get_catalog(catalog_band, catalog_imgtype)
            elif not allow_update:
                raise RuntimeError(f'Cannot update {filename}! (allow_update = False)')
            else:
                # open files and add to them
                catalog = Table.read(path)
                detected = self.get_catalog(catalog_band, catalog_imgtype)
                if not same_detections(catalog, detected):
                    self.logger.warning(f'{filename} lists different detections. '
                                        f'I will replace it rather than update it.')
                    catalog = detected
        else:
            # make new files from SEP base
            # NOTE What if there are new things in this run? i.e. residual sources?
            catalog = self.get_catalog(catalog_band, catalog_imgtype)

        # Map source id -> row index once, instead of scanning the whole table for
        # every source and every column.
        row_of = {int(v): i for i, v in enumerate(catalog['id'])}

        # Record why each source does or does not have measurements, so that a row of
        # NaNs can be told apart from a genuine non-detection downstream.
        if 'fit_status' not in catalog.colnames:
            status_col = Column(length=len(catalog), name='fit_status', dtype=np.int16,
                                description='0=fitted, 1=group rejected, 2=fit failed, '
                                            '3=never attempted, 4=detection-masked')
            status_col[:] = FIT_NEVER_ATTEMPTED
            catalog.add_column(status_col)
        recorded = {int(sid): int(code) for sid, code in getattr(self, 'fit_status', {}).items()}
        for sid, code in recorded.items():
            if sid in row_of:
                catalog['fit_status'][row_of[sid]] = code

        # Detection-masked sources were deliberately never handed to the engine, so
        # say that rather than leaving them as "never attempted", which is the code
        # for a source that fell through for reasons unknown. This is set last so it
        # is not overwritten by the loop above.
        if MASK_FLAG_COLUMN in catalog.colnames:
            is_masked = np.asarray(catalog[MASK_FLAG_COLUMN]).astype(bool)
            if is_masked.any():
                catalog['fit_status'][is_masked] = FIT_MASKED
                self.logger.info(f'{int(is_masked.sum())} detection-masked sources kept with '
                                 f'NaN photometry (fit_status = {FIT_MASKED}).')

        # loop over set
        n_failed = 0
        for source_id in self.model_catalog:
            source = self.model_catalog[source_id]
            if int(source_id) not in row_of:
                self.logger.warning(f'Source {source_id} is not in the catalog. Skipping.')
                continue
            irow = row_of[int(source_id)]
            status = recorded.get(int(source_id))
            if status not in (None, FIT_OK):
                # The last fit failed or was never made, so this is an earlier model
                n_failed += 1
                continue
            if not hasattr(source, 'statistics'):
                if status == FIT_OK and _row_has_model(catalog, irow):
                    continue    # fitted in an earlier session, and already in this row
                self.logger.warning(f'Source {source_id} was not fit. Skipping.')
                catalog['fit_status'][irow] = FIT_FAILED
                continue
            catalog['fit_status'][irow] = FIT_OK
            group_id = catalog['group_id'][irow]
            params = get_params(source)

            # The modelling solution, if this source still carries it (store_models
            # snapshots it; a photometry-only run on a reloaded brick does not have it,
            # and does not need it -- its own modelling pass already wrote these columns
            # and the photometry stage below no longer overwrites them).
            snapshot = getattr(source, 'model_stage', None)
            if snapshot is not None:
                self._write_model_summary(catalog, irow, snapshot,
                                          getattr(source, 'ps_stage', None))

            # for forced photometry, rename parameters if they are unfrozen
            # NOTE the old gate was `11 in self.model_tracker[source_id]`, but both
            # generate_models and photometer prune the tracker before writing, so with
            # the default keep_tracker=False it never fired and a thawed photometry stage
            # silently overwrote the modelling-stage morphology in the plain columns. The
            # model carries its own stage now. The tracker check stays as a fallback for
            # bricks written before that.
            is_photometry = (getattr(source, 'fit_stage', None) == PHOTOMETRY_STAGE) \
                or (PHOTOMETRY_STAGE in self.model_tracker.get(source_id, {}))

            # Holding the plain morphology columns for the modelling solution is only
            # right when there IS one to hold them for: in memory here, or already in the
            # file from the run that determined the models. On a photometry-only run
            # against a catalog that never saw a modelling pass, the photometry values are
            # the only fitted ones there are, so they belong in the plain columns rather
            # than leaving those holding detection positions.
            has_modelling = snapshot is not None
            if (not has_modelling) and ('model_ra' in catalog.colnames):
                has_modelling = bool(np.isfinite(catalog['model_ra'][irow]))
            if is_photometry and has_modelling:
                if np.any([prior != 'freeze' for prior in self.phot_priors.values()]):
                    if len(params['_bands']) > 1:
                        band = band_tag
                    elif len(params['_bands']) == 1:
                        band = params['_bands'][0]

                    # Each family is gated on its OWN prior. This used to sit inside an
                    # `if phot_priors['pos'] != 'freeze'`, so freezing the position also
                    # suppressed renaming of the shape/reff/fracDev columns, letting a
                    # forced-photometry run silently overwrite the modelling-stage values.
                    for name in list(params.keys()):
                        for prior, family in PRIOR_COLUMNS.items():
                            if (name in family) and (self.phot_priors[prior] != 'freeze'):
                                params[f'{band}_{name}'] = params.pop(name)
                                break

                    # The plain morphology columns belong to the modelling solution, so
                    # restore the values the renaming above just moved out of the way.
                    if snapshot is not None:
                        for name, value in flatten_params(snapshot):
                            if name in MORPHOLOGY_COLUMNS and name not in DETECTION_ANGLE_COLUMNS:
                                _assign_catalog_value(catalog, name, value, irow)

            for name in DETECTION_ANGLE_COLUMNS:
                params.pop(name, None)

            # Add group_time from statistics. get_params carries it through as well, as
            # one of the statistics that is not per band; this block is what gives the
            # column its unit, so it runs first.
            if hasattr(source, 'statistics') and 'group_time' in source.statistics:
                group_time = source.statistics['group_time']
                if 'group_time' not in catalog.colnames:
                    col = Column(length=len(catalog), name='group_time', dtype=float, unit=u.s)
                    col[:] = np.nan
                    catalog.add_column(col)
                catalog['group_time'][irow] = group_time
                self.logger.debug(f'G{group_id}.S{source_id} :: group_time = {group_time:2.2f} s')

            debug = self.logger.isEnabledFor(logging.DEBUG)
            for name, value in flatten_params(params):
                value = _assign_catalog_value(catalog, name, value, irow)
                if debug:
                    if isinstance(value, str):
                        self.logger.debug(f'G{group_id}.S{source_id} :: {name} = {value}')
                    else:
                        self.logger.debug(f'G{group_id}.S{source_id} :: {name} = {value:2.2f}')

        if n_failed:
            self.logger.warning(f'{n_failed} sources have a model but their last fit failed or was '
                                f'rejected. Their rows were not updated; see fit_status.')

        # A FITS binary table cannot hold more than 999 columns: TFIELDS is a
        # three-digit keyword, so astropy fails the write with a VerifyError on
        # TFIELDS rather than anything that names the real problem. This catalog
        # costs ~20 columns per band plus the shared block, so a wide run can get
        # there. Say so here, before the write, rather than after a whole brick
        # has been fitted.
        ncol = len(catalog.colnames)
        if ncol > FITS_MAX_COLUMNS:
            raise RuntimeError(
                f'{filename} would have {ncol} columns; a FITS binary table allows '
                f'{FITS_MAX_COLUMNS}. Drop bands, or trim the per-band statistics.')
        if ncol > 0.9 * FITS_MAX_COLUMNS:
            self.logger.warning(f'{filename} has {ncol} columns, close to the FITS '
                                f'limit of {FITS_MAX_COLUMNS}.')

        # update catalog for self
        self.set_catalog(catalog, catalog_band=catalog_band, catalog_imgtype=catalog_imgtype)

        # The group size limit actually used, which may be a process_groups override
        # rather than the configured value the provenance dump records.
        catalog.meta['GRPLIM'] = (int(getattr(self, 'group_size_limit_used',
                                              conf.GROUP_SIZE_LIMIT)),
                                  'group size limit used by process_groups')

        # Position finite-difference step and prior convention, resolved over every
        # band on this object (the brick-level minimum for 'auto').
        catalog.meta.update(self._position_step_cards(list(self.bands)))

        # Stamp provenance into the catalog's own header, so the delivered product
        # records the code version, git hash, inputs and configuration that made it.
        catalog.meta.update({k: v for k, v in provenance_header(
            extra=getattr(self, 'psf_aperture_correction', None)).items()})

        # write to disk
        if allow_update | overwrite:
            catalog.write(path, overwrite=conf.OVERWRITE, format='fits')
            self.logger.info(f'Updated {filename} (allow_update = {allow_update}, overwrite = {overwrite})')
        else:
            catalog.write(path, format='fits')
            self.logger.info(f'Wrote to {filename} (allow_update = {allow_update}, overwrite = {overwrite})')