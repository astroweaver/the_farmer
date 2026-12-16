"""Utility functions for The Farmer astronomical source detection pipeline.

This module provides core utilities for:
- Loading and processing brick position data with WCS transformations
- Source detection and grouping using morphological operations
- Optimized coordinate transformations between multi-resolution grids
- Tractor model parameter extraction and caching
- HDF5 serialization/deserialization for complex nested structures
- Segmentation map manipulation and analysis

Optimized for memory efficiency and performance on large astronomical images.
"""

import config as conf
import os
import logging

import numpy as np
from astropy.io import fits, ascii
from astropy.table import Table
from astropy.coordinates import SkyCoord
from scipy.ndimage import label, binary_dilation, binary_erosion, binary_fill_holes
import astropy.units as u
from astropy.wcs import WCS
from astropy.nddata import utils
from astropy.nddata import Cutout2D
from tractor.ellipses import EllipseESoft

from tractor.psfex import PixelizedPsfEx, PixelizedPSF #PsfExModel
# from tractor.psf import HybridPixelizedPSF
from tractor.galaxy import ExpGalaxy, FracDev, SoftenedFracDev
from tractor import PointSource, DevGalaxy, EllipseE, FixedCompositeGalaxy, Fluxes
from astrometry.util.util import Tan
from tractor import ConstantFitsWcs

import time
from collections import OrderedDict, namedtuple
from reproject import reproject_interp
from tqdm import tqdm
import h5py
from astropy.table import meta
from tractor.wcs import RaDecPos

# from concurrent.futures import ProcessPoolExecutor
from multiprocessing import Pool


# Module constants for dtype selection
# Integer type ranges
INT16_MIN = -32768
INT16_MAX = 32767
INT32_MIN = -2147483648
INT32_MAX = 2147483647
UINT16_MAX = 65535
UINT32_MAX = 4294967295

# Model type names
MODEL_TYPES = {
    'POINT': 'PointSource',
    'SIMPLE': 'SimpleGalaxy',
    'EXP': 'ExpGalaxy',
    'DEV': 'DevGalaxy',
    'COMP': 'FixedCompositeGalaxy',
}

# HDF5 string encoding
HDF5_STRING_DTYPE = '|S99'


def start_logger():
    """Configure and return the top-level ``farmer`` logger.

    Reads logging levels from ``conf.LOGFILE_LOGGING_LEVEL`` and
    ``conf.CONSOLE_LOGGING_LEVEL``.  If a log directory exists and file
    logging is enabled, a ``FileHandler`` is attached alongside the
    ``StreamHandler``; otherwise messages stream to the console only.
    An existing logfile is removed when ``conf.OVERWRITE`` is True.

    Returns:
        logging.Logger: The configured ``farmer`` root logger instance.
    """
    print('Starting up logging system...')

    # Start the logging
    import logging.config
    logger = logging.getLogger('farmer')

    if not len(logger.handlers):
        if conf.LOGFILE_LOGGING_LEVEL is not None:
            logging_level = logging.getLevelName(conf.LOGFILE_LOGGING_LEVEL)
        else:
            logging_level = logging.DEBUG
        logger.setLevel(logging_level)
        logger.propagate = False
        formatter = logging.Formatter('[%(asctime)s] %(name)s :: %(levelname)s - %(message)s', '%H:%M:%S')

        # Logging to the console at logging level
        ch = logging.StreamHandler()
        ch.setLevel(logging.getLevelName(conf.CONSOLE_LOGGING_LEVEL))
        ch.setFormatter(formatter)
        logger.addHandler(ch)

        if (conf.LOGFILE_LOGGING_LEVEL is None) | (not os.path.exists(conf.PATH_LOGS)):
            print('Logging information wills stream only to console.\n')
            
        else:
            # create file handler which logs even debug messages
            logging_path = os.path.join(conf.PATH_LOGS, 'logfile.log')
            print(f'Logging information will stream to console and {logging_path}\n')
            # If overwrite is on, remove old logger
            if conf.OVERWRITE & os.path.exists(logging_path):
                print('WARNING -- Existing logfile will be overwritten.')
                os.remove(logging_path)

            fh = logging.FileHandler(logging_path)
            fh.setLevel(logging.getLevelName(conf.LOGFILE_LOGGING_LEVEL))
            fh.setFormatter(formatter)
            logger.addHandler(fh)

    return logger

def read_wcs(wcs, scl=1):
    """Convert an astropy WCS to a Tractor-compatible ``ConstantFitsWcs``.

    Copies the CRPIX, CRVAL, and pixel scale matrix from ``wcs`` into an
    ``astrometry.util.util.Tan`` object, optionally scaling the pixel
    coordinates by ``scl``, then wraps it as a ``ConstantFitsWcs``.

    Args:
        wcs: Astropy ``WCS`` object to convert.
        scl: Pixel-scale factor applied to CRPIX and the CD matrix.
            Values > 1 up-sample; < 1 down-samples. Defaults to 1.

    Returns:
        ConstantFitsWcs: Tractor WCS wrapping the converted ``Tan`` object.
    """
    t = Tan()
    t.set_crpix(wcs.wcs.crpix[0] * scl, wcs.wcs.crpix[1] * scl)
    t.set_crval(wcs.wcs.crval[0], wcs.wcs.crval[1])
    # CDELT x PC, or CD (deg / pix). wcs.wcs.pc alone drops CDELT: 1 deg / pix for
    # any header that keeps its pixel scale there.
    cd = wcs.pixel_scale_matrix / scl
    t.set_cd(cd[0,0], cd[0,1], cd[1,0], cd[1,1])
    t.set_imagesize(wcs.array_shape[0] * scl, wcs.array_shape[1] * scl)
    wcs = ConstantFitsWcs(t)
    return wcs

# def load_brick_position(brick_id):
#     logger = logging.getLogger('farmer.load_brick_position')
#     # Do this relative to the detection image
#     ext = None
#     if 'extension' in conf.DETECTION:
#         ext = conf.DETECTION['extension']
#     wcs = WCS(fits.getheader(conf.DETECTION['science'], ext=ext))
#     nx, ny = wcs.array_shape
#     brick_width = nx / conf.N_BRICKS[0]
#     brick_height = ny / conf.N_BRICKS[1]
#     if brick_id <= 0:
#         raise RuntimeError(f'Cannot request brick #{brick_id} (<=0)!')
#     if brick_id > (nx * ny):
#         raise RuntimeError(f'Cannot request brick #{brick_id} on grid {nx} X {ny}!')
#     logger.debug(f'Using bricks of size ({brick_width:2.2f}, {brick_height:2.2f}) px, in grid {nx} X {ny} px')
#     xc = 0.5 * brick_width + int(((brick_id - 1) * brick_height) / nx) * brick_width
#     yc = 0.5 * brick_height + int(((brick_id - 1) * brick_height) % ny)
#     logger.debug(f'Brick #{brick_id} found at ({xc:2.2f}, {yc:2.2f}) px with size {brick_width:2.2f} X {brick_height:2.2f} px')
#     position = wcs.pixel_to_world(xc, yc)
#     upper = wcs.pixel_to_world(xc+brick_width/2., yc+brick_height/2.)
#     lower = wcs.pixel_to_world(xc-brick_width/2., yc-brick_height/2.)
#     size = abs(lower.ra - upper.ra) * np.cos(np.deg2rad(position.dec.to(u.degree).value)), abs(upper.dec - lower.dec)

#     logger.debug(f'Brick #{brick_id} found at ({position.ra:2.1f}, {position.dec:2.1f}) with size {size[0]:2.1f} X {size[1]:2.1f}')
#     return position, size

def read_detection_wcs():
    """WCS of the detection image (``conf.DETECTION['science']``), with ``array_shape`` set."""
    ext = None
    if 'extension' in conf.DETECTION:
        ext = conf.DETECTION['extension']
    return WCS(fits.getheader(conf.DETECTION['science'], ext=ext))


def load_brick_position(brick_id):
    """Calculate brick position and size from brick ID.

    The angular ``size`` is for cutting pixel data only. It must NOT decide which
    brick owns a source -- a width round-tripped through an angle does not tile the
    detection grid; ownership comes from ``farmer.tiling.edges_in``.
    
    Args:
        brick_id: Integer brick identifier (1-indexed)
        
    Returns:
        tuple: (center, size, buffsize) where:
            - center: SkyCoord of brick center
            - size: Tuple of (dec_height, ra_width) in degrees
            - buffsize: Tuple of buffered (dec_height, ra_width) in degrees
    """
    logger = logging.getLogger('farmer.load_brick_position')

    wcs = read_detection_wcs()
    ny, nx = wcs.array_shape
    
    # Number of bricks in x and y directions
    num_bricks_x = conf.N_BRICKS[0]
    num_bricks_y = conf.N_BRICKS[1]
    
    # Calculate the exact width and height of each brick
    brick_width = nx // num_bricks_x
    brick_height = ny // num_bricks_y
    
    if brick_id <= 0:
        raise RuntimeError(f'Cannot request brick #{brick_id} (<=0)!')
    if brick_id > (num_bricks_x * num_bricks_y):
        raise RuntimeError(f'Cannot request brick #{brick_id} on grid {num_bricks_x} X {num_bricks_y}!')
    
    # Calculate the row and column for this brick_id (0-indexed)
    row = (brick_id - 1) // num_bricks_x
    column = (brick_id - 1) % num_bricks_x
    
    # Calculate the center of the brick in pixel coordinates
    xc = (column * brick_width) + (brick_width / 2)
    yc = (row * brick_height) + (brick_height / 2)
    
    logger.debug(f'Brick #{brick_id} found at ({xc:2.2f}, {yc:2.2f}) px with size {brick_width} X {brick_height} px')
    
    # Calculate the center of the region in sky coordinates
    center = wcs.pixel_to_world(xc, yc)

    # Helper function to calculate sky size from pixel dimensions
    def _calculate_sky_size(width, height):
        """Calculate sky size from pixel dimensions centered at (xc, yc)."""
        corners_x = np.array([xc - width / 2., xc + width / 2.,
                              xc + width / 2., xc - width / 2.])
        corners_y = np.array([yc - height / 2., yc - height / 2.,
                              yc + height / 2., yc + height / 2.])
        sky_corners = wcs.pixel_to_world(corners_x, corners_y)
        ra_width = sky_corners[0].separation(sky_corners[1])
        dec_height = sky_corners[1].separation(sky_corners[2])
        return (dec_height.to(u.deg), ra_width.to(u.deg))

    # Calculate base brick size in sky coordinates
    size = _calculate_sky_size(brick_width, brick_height)

    # Calculate buffered size
    pixel_scale = wcs.proj_plane_pixel_scales()[0]
    buff_size = conf.BRICK_BUFFER.to(u.deg) / pixel_scale.to(u.deg)
    brick_buffwidth = brick_width + 2 * buff_size
    brick_buffheight = brick_height + 2 * buff_size
    buffsize = _calculate_sky_size(brick_buffwidth, brick_buffheight)
    
    logger.debug(f'Brick #{brick_id} found at ({center.ra:2.1f}, {center.dec:2.1f}) with size {size[0]:2.1f} X {size[1]:2.1f}')

    return center, size, buffsize








def clean_catalog(catalog, mask, segmap=None):
    """Remove masked sources from a catalog, renumbering the segmentation map.

    A source is dropped when its rounded centroid lands on a masked pixel. When a
    segmentation map is supplied, surviving segments are relabelled 1..N so that
    row *i* of the returned catalog owns segment *i+1*.

    Args:
        catalog: Source catalog (astropy Table) with ``x`` and ``y`` columns.
        mask: Boolean array, True where pixels are excluded.
        segmap: Segmentation map. Optional -- when omitted, sources are culled
            and no relabelling is done. Modified IN PLACE when supplied.

    Returns:
        tuple or astropy.table.Table: ``(cleaned_catalog, segmap)`` when a segmap
            was supplied, otherwise just the cleaned catalog.

    Raises:
        AssertionError: If ``mask`` and ``segmap`` have different shapes.

    Note:
        The segmentation map is modified in place for efficiency on large images.
    """
    logger = logging.getLogger('farmer.clean_catalog')
    tstart = time.time()
    logger.debug('Cleaning catalog...')

    # map the pixel coordinates to the map
    x, y = np.round(catalog['x']).astype(int), np.round(catalog['y']).astype(int)
    keep = ~mask[y, x]
    cleancat = catalog[keep]

    if segmap is None:
        # The signature has always advertised this, but `zero_seg = np.sum(segmap == 0)`
        # used to run before any guard, so passing None raised immediately.
        logger.info(f'Cleaned {np.sum(~keep)} sources, {np.sum(keep)} remain. '
                    f'({time.time()-tstart:2.2f}s)')
        return cleancat

    assert mask.shape == segmap.shape, f'Mask {mask.shape} is not the same shape as the segmentation map {segmap.shape}!'
    zero_seg = np.sum(segmap == 0)

    # Create a mapping array for vectorized relabeling
    # Original segment IDs are 1-indexed (1 to len(catalog))
    # Make mapping large enough to handle max segment ID in the map
    max_seg_id = max(len(catalog), int(np.max(segmap)))
    mapping = np.zeros(max_seg_id + 1, dtype=segmap.dtype)

    # Set removed segments to 0, kept segments to new sequential IDs
    kept_indices = np.where(keep)[0]
    new_ids = np.arange(1, len(kept_indices) + 1, dtype=segmap.dtype)
    mapping[kept_indices + 1] = new_ids

    # Apply mapping in one vectorized operation
    segmap[:] = mapping[segmap]

    pc = (np.sum(segmap==0) - zero_seg) / np.size(segmap)
    logger.info(f'Cleaned {np.sum(~keep)} sources ({pc*100:2.2f}% by area), {np.sum(keep)} remain. ({time.time()-tstart:2.2f}s)')
    return cleancat, segmap


def dilate_and_group(catalog, segmap, radius=0, fill_holes=False, exclude=None):
    """Dilate segmentation map and group nearby sources together.
    
    Uses morphological dilation to merge nearby sources into groups, then applies
    optimized union-find algorithm to handle sources split across multiple groups.
    
    Args:
        catalog: Source catalog, one row per segment. Used for its length.
        segmap: Segmentation map with source IDs. Label ``i+1`` belongs to row
            ``i`` -- the invariant ``clean_catalog`` maintains when it relabels.
        radius: Dilation radius in pixels (default: 0, no dilation)
        fill_holes: If True, fill holes in dilated regions (default: False)
        exclude: Optional boolean array, one entry per catalog row, True for
            sources that must not be grouped (detection-masked sources). Their
            pixels are dropped BEFORE dilation, not just from the output, so they
            cannot bridge two groups that would otherwise be separate -- grouping
            is then identical to a run in which those sources never existed.
            Excluded rows come back with ``group_id`` and ``group_pop`` of 0.
        
    Returns:
        tuple: (group_ids, group_populations, groupmap)
            - group_ids: Array of group IDs for each source
            - group_populations: Array of population counts for each source's group
            - groupmap: 2D array with group IDs for each pixel
            
    Note:
        Radius is assumed to be in pixels, not physical units.
    """
    logger = logging.getLogger('farmer.identify_groups')

    n_rows = len(catalog)
    if exclude is None:
        work = segmap
    else:
        exclude = np.asarray(exclude, dtype=bool)
        if len(exclude) != n_rows:
            raise ValueError(f'exclude has {len(exclude)} entries for a {n_rows}-row catalog')
        # Zero the excluded labels via a lookup rather than np.isin: at brick scale
        # this is one pass over the map instead of one per excluded label.
        lut = np.ones(max(int(segmap.max()), n_rows) + 1, dtype=segmap.dtype)
        lut[0] = 0
        lut[np.flatnonzero(exclude) + 1] = 0
        work = segmap * lut[segmap]
        logger.debug(f'Excluding {int(exclude.sum())} masked sources of {n_rows} from grouping')

    # Create binary mask
    segmask = (work > 0).astype(np.uint8)

    # dilation
    if (radius is not None) & (radius > 0):
        logger.debug(f'Dilating segments with radius of {radius:2.2f} px')
        # (2r+1, 2r+1), not (2r, 2r): an even-sized element has its geometric centre
        # at r-0.5 while create_circular_mask centres the disc at int(w/2) = r, which
        # made the dilation asymmetric and shifted grouping by half a pixel.
        struct2 = create_circular_mask(2*radius + 1, 2*radius + 1, radius=radius)
        segmask = binary_dilation(segmask, structure=struct2).astype(np.uint8)

    if fill_holes:
        logger.debug(f'Filling holes...')
        segmask = binary_fill_holes(segmask).astype(np.uint8)

    # relabel connected components
    groupmap, n_groups = label(segmask)

    # Need to check for segments split across multiple groups
    # Build mapping of segment ID -> list of group IDs it appears in
    logger.debug('Checking for split segments...')
    
    # Vectorized approach: get all (segment, group) pairs
    seg_mask = work > 0
    if not np.any(seg_mask):
        # Nothing left to group: either nothing was detected, or every detection
        # was masked. Either way return a full-length answer, not an empty one.
        logger.debug('No groupable segments.')
        return (np.zeros(n_rows, dtype=int), np.zeros(n_rows, dtype=np.int16), groupmap)
        
    seg_vals = work[seg_mask]
    grp_vals = groupmap[seg_mask]
    
    # Find segments appearing in multiple groups
    # Use numpy's efficient group-by functionality
    unique_segs = np.unique(seg_vals)
    seg_to_groups = {}
    
    for seg_id in unique_segs:
        seg_pixels = (seg_vals == seg_id)
        groups_for_seg = np.unique(grp_vals[seg_pixels])
        if len(groups_for_seg) > 1:
            seg_to_groups[seg_id] = groups_for_seg
    
    if seg_to_groups:
        logger.debug(f'Found {len(seg_to_groups)} segments split across multiple groups')
        
        # Union-find with path compression
        group_mapping = np.arange(n_groups + 1, dtype=np.int32)
        
        for seg_id, groups in seg_to_groups.items():
            # Merge all groups to the smallest one
            primary_group = groups[0]
            for bad_group in groups[1:]:
                group_mapping[bad_group] = primary_group
                logger.debug(f'  * merging group {bad_group} into {primary_group}')
        
        # Vectorized path compression using find-root operation
        # This replaces the slow Python loop
        def find_root(mapping):
            """Find root for all nodes with path compression."""
            changed = True
            while changed:
                new_mapping = mapping[mapping]
                changed = not np.array_equal(mapping, new_mapping)
                mapping = new_mapping
            return mapping
        
        group_mapping = find_root(group_mapping)
        
        # Apply mapping to groupmap
        groupmap = group_mapping[groupmap]
    
    # Renumber groups to be sequential starting from 1
    unique_groups = np.unique(groupmap[groupmap > 0])
    n_groups = len(unique_groups)
    final_mapping = np.zeros(groupmap.max() + 1, dtype=groupmap.dtype)
    final_mapping[unique_groups] = np.arange(1, n_groups + 1, dtype=groupmap.dtype)
    groupmap = final_mapping[groupmap]

    # report back
    logger.debug(f'Found {np.max(groupmap)} groups for {np.max(work)} sources.')
    segid, idx = np.unique(work.flatten(), return_index=True)
    kept_labels = segid[segid > 0]
    kept_group_ids = groupmap.flatten()[idx[segid > 0]]

    # Vectorized group population counting
    unique_gids, gid_counts = np.unique(kept_group_ids, return_counts=True)
    gid_to_count = dict(zip(unique_gids, gid_counts))
    kept_pops = np.array([gid_to_count[gid] for gid in kept_group_ids], dtype=np.int16)

    # Scatter back to full catalog length. Excluded rows keep 0/0, which is what
    # marks them as ungrouped everywhere downstream.
    group_ids = np.zeros(n_rows, dtype=kept_group_ids.dtype)
    group_pops = np.zeros(n_rows, dtype=np.int16)
    group_ids[kept_labels - 1] = kept_group_ids
    group_pops[kept_labels - 1] = kept_pops

    # Population statistics describe the groups that actually run.
    group_ids_stats, group_pops_stats = kept_group_ids, kept_pops
    
    __, idx_first = np.unique(group_ids_stats, return_index=True)
    ugroup_pops, ngroup_pops = np.unique(group_pops_stats[idx_first], return_counts=True)

    for i in np.arange(1, 5):
        if np.sum(ugroup_pops == i) == 0:
            ngroup = 0
        else:
            ngroup = ngroup_pops[ugroup_pops==i][0]
        pc = ngroup / n_groups
        logger.debug(f'... N  = {i}: {ngroup} ({pc*100:2.2f}%) ')
    ngroup = np.sum(ngroup_pops[ugroup_pops>=5])
    pc = ngroup / n_groups
    logger.debug(f'... N >= {5}: {ngroup} ({pc*100:2.2f}%) ')

    return group_ids, group_pops, groupmap


def models_from_catalog(path, bands=None, with_variance=True):
    """Rebuild a brick's Tractor model catalog from its written `.cat` file.

    The catalog is a complete record of the fit: it stores the fitted position,
    the model class, and the NATIVE Tractor shape parameters (``logre``/``ee1``/
    ``ee2``, ``softfracdev``, and the exp/dev pairs) rather than derived
    quantities like reff or position angle. So this is a reader, not an inversion
    -- nothing is reconstructed approximately.

    That makes the catalog a complete restart point, which is why bricks do not
    need a separate multi-GB HDF5 checkpoint: ``B{id}_fin.h5`` was 9.9 GB per
    brick of which 9.0 GB was a second copy of pixel planes already present in
    ``B{id}.h5``, while the models it existed to preserve are attributes measured
    in megabytes.

    The returned dict is exactly what ``update_models(existing_catalog=...)`` and
    ``Brick.model_catalog`` already expect, so it plugs into the existing
    machinery unchanged.

    IMPORTANT -- what does NOT come back. Model ``.statistics`` are not stored in
    the catalog (they are the source of its own chi-squared and per-band
    diagnostic columns). A rebuilt model therefore carries its fitted parameters
    but no statistics, so:

      * you CAN restart PHOTOMETRY from a catalog and then write a new one;
      * you CANNOT regenerate a catalog from one without re-fitting, because the
        statistics columns would come out empty.

    This is the same constraint the HDF5 round trip has.

    Args:
        path: Path to a ``B{id}.cat`` written by ``write_catalog``, or that
            catalog already read into a ``Table`` (e.g. only the columns needed,
            via ``read_catalog_columns``).
        bands: Band names whose fluxes to restore. ``None`` discovers them from
            the ``<band>_flux`` columns, which is what you want unless you are
            deliberately restricting the fit.
        with_variance: Also attach a ``.variance`` model built from the ``_err``
            columns, so ``get_params`` can emit uncertainties. Variance models
            hold VARIANCES, so each error is squared on the way in.

    Returns:
        tuple: ``(model_catalog, fit_status)`` -- an ``OrderedDict`` of
            ``source_id -> Tractor model``, and a dict of ``source_id -> FIT_*``
            code. Only rows with a usable model class are included; masked and
            unmodelled rows carry an empty ``name`` and are skipped, which
            reproduces what ``_unmodelled_sources`` would conclude.
    """
    logger = logging.getLogger('farmer.models_from_catalog')
    if isinstance(path, Table):
        tab, path = path, getattr(path, 'meta', {}).get('path', 'catalog')
    else:
        tab = Table.read(path)
    cols = set(tab.colnames)

    if bands is None:
        bands = [c[:-5] for c in tab.colnames
                 if c.endswith('_flux') and (c + '_err') in cols]
    if not bands:
        raise RuntimeError(f'{path}: no <band>_flux columns found')

    names = np.asarray(tab['name']).astype(str)
    ids = np.asarray(tab['id']).astype(int)
    status = np.asarray(tab['fit_status']).astype(int) if 'fit_status' in cols \
        else np.zeros(len(tab), dtype=int)

    def col(name):
        return np.asarray(tab[name], dtype=float) if name in cols else None

    ra, dec = col('ra'), col('dec')
    ra_e, dec_e = col('ra_err'), col('dec_err')
    flux = {b: col(f'{b}_flux') for b in bands}
    flux_e = {b: col(f'{b}_flux_err') for b in bands}

    def _shape(i, suffix=''):
        lr, e1, e2 = col(f'logre{suffix}'), col(f'ee1{suffix}'), col(f'ee2{suffix}')
        return EllipseESoft(float(lr[i]), float(e1[i]), float(e2[i]))

    def _shape_var(i, suffix=''):
        lr, e1, e2 = (col(f'logre{suffix}_err'), col(f'ee1{suffix}_err'),
                      col(f'ee2{suffix}_err'))
        if lr is None:
            return EllipseESoft(0., 0., 0.)
        return EllipseESoft(float(lr[i])**2, float(e1[i])**2, float(e2[i])**2)

    def _build(i, variance):
        nm = names[i]
        if variance:
            pos = RaDecPos(float(ra_e[i])**2 if ra_e is not None else 0.,
                           float(dec_e[i])**2 if dec_e is not None else 0.)
            fl = Fluxes(**{b: (float(flux_e[b][i])**2 if flux_e[b] is not None else 0.)
                           for b in bands})
        else:
            pos = RaDecPos(float(ra[i]), float(dec[i]))
            fl = Fluxes(**{b: float(flux[b][i]) for b in bands})

        if nm == MODEL_TYPES['POINT']:
            m = PointSource(pos, fl); m.name = nm
        elif nm == MODEL_TYPES['SIMPLE']:
            m = SimpleGalaxy(pos, fl)
        elif nm == MODEL_TYPES['EXP']:
            m = ExpGalaxy(pos, fl, _shape_var(i) if variance else _shape(i))
        elif nm == MODEL_TYPES['DEV']:
            m = DevGalaxy(pos, fl, _shape_var(i) if variance else _shape(i))
        elif nm == MODEL_TYPES['COMP']:
            sf = col('softfracdev_err' if variance else 'softfracdev')
            f = float(sf[i])**2 if variance else float(sf[i])
            m = FixedCompositeGalaxy(
                pos, fl, SoftenedFracDev(f),
                _shape_var(i, '_exp') if variance else _shape(i, '_exp'),
                _shape_var(i, '_dev') if variance else _shape(i, '_dev'))
        else:
            return None
        return m

    out = OrderedDict()
    fit_status = {}
    n_skip = 0
    for i in range(len(tab)):
        m = _build(i, variance=False)
        if m is None:
            n_skip += 1
            continue
        if with_variance:
            v = _build(i, variance=True)
            if v is not None:
                m.variance = v
        out[int(ids[i])] = m
        fit_status[int(ids[i])] = int(status[i])

    logger.info(f'Rebuilt {len(out)} models from {os.path.basename(path)} '
                f'({len(bands)} bands); skipped {n_skip} rows with no model class.')
    return out, fit_status


def read_catalog_columns(path, names, hdu=1):
    """Read only the named columns of a FITS catalog.

    A brick catalog carries roughly twenty columns per band. Rebuilding one band
    needs about fifteen of them, so they are read from the memory-mapped table
    instead of loading every column.

    Args:
        path: FITS catalog path, e.g. a ``B{id}.cat``.
        names: Column names wanted. Names not in the file are skipped silently,
            so optional columns (composite shapes, ``fit_status``) can be asked
            for unconditionally; check ``colnames`` for the required ones.
        hdu: Table extension. Defaults to 1.

    Returns:
        astropy.table.Table: The columns found, in file order, with ``meta['path']``
            set to ``path``. Values are copied out of the map, so the file is
            closed on return.
    """
    wanted = set(names)
    with fits.open(path, memmap=True) as hdul:
        data = hdul[hdu].data
        tab = Table({name: np.array(data[name]) for name in data.names if name in wanted})
    tab.meta['path'] = path
    return tab


# Keywords that describe a FITS data block rather than the image, and so must not be
# copied onto a new file with a different data block.
_FITS_STRUCTURAL_KEYWORDS = {'SIMPLE', 'BITPIX', 'NAXIS', 'EXTEND', 'XTENSION', 'PCOUNT',
                             'GCOUNT', 'GROUPS', 'BSCALE', 'BZERO', 'BLANK', 'CHECKSUM',
                             'DATASUM', 'EXTNAME', 'EXTVER', 'END'}


def create_fits_memmap(path, shape, header=None, overwrite=False):
    """Preallocate a float32 FITS image on disk and memory-map its data block.

    A full-field model at survey scale is ~10 GB per band (e.g. 48k x 48k
    pixels), so it is never held in memory. The header is written, the file is
    extended to its final padded size (zero bytes, i.e. an image of 0.0, sparse
    on most filesystems), and the data block is mapped for in-place writes.

    Args:
        path: Output path.
        shape: ``(ny, nx)`` in pixels.
        header: Optional header to carry over (WCS, BUNIT, provenance). Its
            structural keywords (BITPIX, NAXISn, BZERO, ...) are dropped; a
            BZERO/BSCALE would make astropy rescale the zeros on read.
        overwrite: Replace an existing file.

    Returns:
        numpy.memmap: Writable ``(ny, nx)`` view of the data, big-endian float32
            as FITS stores it (numpy converts on assignment). Call ``flush()``,
            then drop the reference, when done.

    Raises:
        RuntimeError: If ``path`` exists and ``overwrite`` is False.
    """
    if os.path.exists(path) and not overwrite:
        raise RuntimeError(f'{path} already exists! (overwrite = False)')
    ny, nx = (int(n) for n in shape)
    hdr = fits.Header()
    hdr['SIMPLE'] = True
    hdr['BITPIX'] = -32
    hdr['NAXIS'] = 2
    hdr['NAXIS1'] = nx
    hdr['NAXIS2'] = ny
    if header is not None:
        for card in header.cards:
            key = card.keyword
            if key in _FITS_STRUCTURAL_KEYWORDS or key.startswith('NAXIS'):
                continue
            hdr.append(card)
    hdr.tofile(path, overwrite=True)            # padded to a 2880-byte block
    offset = os.path.getsize(path)
    nbytes = nx * ny * 4
    with open(path, 'r+b') as f:
        f.truncate(offset + -(-nbytes // 2880) * 2880)
    return np.memmap(path, dtype='>f4', mode='r+', offset=offset, shape=(ny, nx))


def validate_psfmodel(band, return_psftype=False):
    """Validate and classify the PSF model configured for a band.

    Attempts to read the PSF model path from ``conf.BANDS[band]['psfmodel']``.
    If the path is a catalog with ``ra``/``dec`` columns, the PSF is treated as
    spatially variable; otherwise it is treated as constant.  In either case
    the first PSF file is loaded to confirm it is readable.

    Args:
        band: Band name whose PSF to validate (key in ``conf.BANDS``).
        return_psftype: If True, also return the PSF type string.
            Defaults to False.

    Returns:
        tuple: ``(psfcoords, psflist)`` where ``psfcoords`` is either a
            ``SkyCoord`` array (variable) or the string ``'none'`` (constant),
            and ``psflist`` is the corresponding array of file paths.
        tuple: ``((psfcoords, psflist), psftype)`` if ``return_psftype``
            is True, where ``psftype`` is ``'variable'`` or ``'constant'``.

    Raises:
        RuntimeError: If the PSF path does not exist or the file cannot be
            loaded in any known format.
    """
    logger = logging.getLogger('farmer.validate_psfmodel')
    psfmodel_path = conf.BANDS[band]['psfmodel']

    if not os.path.exists(psfmodel_path):
        raise RuntimeError(f'PSF path for {band} does not exist!\n({psfmodel_path})')

    # maybe it's a table of ra, dec, and path_ending?
    try:
        psfgrid = Table.read(psfmodel_path)
        ra_try = ('ra', 'RA', 'ra_deg')
        dec_try = ('dec', 'DEC', 'dec_deg')

        if np.any([ra in psfgrid.colnames for ra in ra_try]) & np.any([dec in psfgrid.colnames for dec in dec_try]):
            ra_matches = [ra for ra in ra_try if ra in psfgrid.colnames]
            dec_matches = [dec for dec in dec_try if dec in psfgrid.colnames]
            if not ra_matches or not dec_matches:
                raise RuntimeError(f'Could not find ra, dec columns in {psfmodel_path}!')
            ra_col = ra_matches[0]
            dec_col = dec_matches[0]

            psfgrid_ra = psfgrid[ra_col]
            psfgrid_dec = psfgrid[dec_col]
        
        else:
            raise RuntimeError(f'Could not find ra, dec columns in {psfmodel_path}!')
            
        psfcoords = SkyCoord(ra=psfgrid_ra*u.degree, dec=psfgrid_dec*u.degree)
        # I'm expecting that all of these psfnames are based in PATH_PSFMODELS
        psflist = np.array(psfgrid['filename'])
        psftype = 'variable'

    except (IOError, OSError, KeyError, ValueError, RuntimeError):
        # Not a valid table or missing required columns - treat as single file
        psfcoords = 'none'
        psflist = os.path.join(conf.PATH_PSFMODELS, psfmodel_path)
        psftype = 'constant'

    psfmodel = (psfcoords, psflist)

    # try out the first one
    if psftype == 'constant':
        # psfmodel[1] is the path STRING for a constant PSF, so [0] took its first
        # CHARACTER -- '/' -- which matched neither .psf nor .fits, and this whole
        # validation block silently did nothing.
        fname = str(psfmodel[1])

        if fname.endswith('.psf'):
            # Try loading as PsfEx format first
            try:
                PixelizedPsfEx(fn=fname)
                logger.debug(f'PSF model for {band} identified as {psftype} PixelizedPsfEx.')

            except (ValueError, RuntimeError):
                # Fall back to generic pixelized PSF format
                img = fits.open(fname)[0].data
                img = img.astype('float32')
                PixelizedPSF(img)
                logger.debug(f'PSF model for {band} identified as {psftype} PixelizedPSF.')
            
        elif fname.endswith('.fits'):
            img = fits.open(fname)[0].data
            img = img.astype('float32')
            PixelizedPSF(img)
            logger.debug(f'PSF model for {band} identified as {psftype} PixelizedPSF.')

        else:
            raise RuntimeError(
                f'PSF model for {band} has an unrecognised extension: {fname}. '
                f'Expected a .fits or .psf file.')

    if return_psftype:
        return psfmodel, psftype
    else:
        return psfmodel


def header_from_dict(params):
    """Build a FITS header from a configuration dictionary.

    Iterates over all public entries in ``params`` (those not starting with
    ``__``) and stores scalar strings, floats, and integers as single header
    cards, while lists and tuples are stored as indexed sub-cards.

    Args:
        params: Dictionary of configuration key-value pairs.

    Returns:
        astropy.io.fits.Header: FITS header populated with the dictionary
            entries as ``CONF{i}`` cards.
    """
    logger = logging.getLogger('farmer.header_from_dict')
    hdr = fits.Header()
    total_public_entries = np.sum([not k.startswith('__') for k in params.keys()])
    logger.debug(f'header_from_dict :: Dictionary has {total_public_entries} entries')
    tstart = time.time()        # `time` is the module, not the function
    skipped = []
    for i, attr in enumerate(params.keys()):
        if attr.startswith('__'):
            continue
        logger.debug(f'header_from_dict ::   {attr}')
        value = params[attr]
        card = f'CONF{i+1}'
        if isinstance(value, u.Quantity):
            # Quantities used to fall through every branch and vanish silently --
            # that dropped BRICK_BUFFER, GROUP_BUFFER, DILATION_RADIUS and every
            # prior width from the recorded configuration.
            hdr.set(card, f'{value.value} {value.unit}', attr)
        elif isinstance(value, str):
            hdr.set(card, value, attr)
        elif isinstance(value, bool):
            hdr.set(card, int(value), attr)
        elif isinstance(value, (float, int, np.floating, np.integer)):
            hdr.set(card, float(value) if isinstance(value, (float, np.floating)) else int(value), attr)
        elif isinstance(value, (list, tuple)):
            for j, val in enumerate(value):
                hdr.set(f'{card}_{j+1}', str(val), f'{attr}_{j+1}')
        elif value is None:
            hdr.set(card, 'None', attr)
        elif isinstance(value, dict):
            # e.g. BANDS -- record the keys, not the whole nested structure
            hdr.set(card, ','.join(str(k) for k in value.keys())[:68], attr)
        else:
            skipped.append(attr)

    if skipped:
        logger.debug(f'header_from_dict :: could not serialise {len(skipped)} entries: {skipped}')
    logger.debug(f'header_from_dict :: Completed writing header ({time.time() - tstart:2.3f}s)')
    return hdr


def provenance_header(extra=None):
    """Build a FITS header recording what produced a data product.

    Nothing in the package used to stamp its outputs, so a catalog could not be
    traced back to the code, configuration or inputs that made it -- and the two
    git dependencies that define every number are themselves unpinned.

    Args:
        extra: Optional dict of additional cards to append, e.g. per-band PSF
            aperture corrections.

    Returns:
        astropy.io.fits.Header: Provenance cards. Never raises; anything that
            cannot be determined is recorded as 'unknown'.
    """
    import datetime
    import subprocess
    from .version import __version__

    hdr = fits.Header()
    hdr['FARMERV'] = (__version__, 'The Farmer version')
    try:
        sha = subprocess.check_output(
            ['git', '-C', os.path.dirname(os.path.abspath(__file__)),
             'rev-parse', '--short', 'HEAD'],
            stderr=subprocess.DEVNULL, timeout=5).decode().strip()
    except Exception:
        sha = 'unknown'
    hdr['GITHASH'] = (sha, 'farmer git commit')
    hdr['DATE'] = (datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                   'UTC write time')
    try:
        hdr['DETIMG'] = (os.path.basename(conf.DETECTION['science']), 'detection image')
    except (AttributeError, KeyError):
        pass
    for i, (band, props) in enumerate(getattr(conf, 'BANDS', {}).items()):
        hdr[f'BAND{i:02d}'] = (band, f'band {i}')
        hdr[f'IMG{i:02d}'] = (os.path.basename(props.get('science', 'unknown')), f'{band} science')
        hdr[f'ZPT{i:02d}'] = (props.get('zeropoint', -99), f'{band} AB zeropoint')
        hdr[f'WTYP{i:02d}'] = (props.get('weight_type', 'invvar'), f'{band} weight convention')
    for j, key in enumerate((
            'THRESH', 'MINAREA', 'DEBLEND_NTHRESH', 'DEBLEND_CONT', 'FILTER_KERNEL',
            'DILATION_RADIUS', 'GROUP_SIZE_LIMIT', 'GROUP_BUFFER', 'BRICK_BUFFER',
            'MODEL_BANDS', 'SUFFICIENT_THRESH', 'SIMPLEGALAXY_PENALTY',
            'RENORM_PSF', 'USE_CERES', 'MAX_STEPS', 'DLNP_CRIT', 'DAMPING',
            'SUBTRACT_BW', 'SUBTRACT_BH', 'BACK_BW', 'BACK_BH', 'N_BRICKS')):
        value = getattr(conf, key, None)
        if isinstance(value, u.Quantity):
            value = f'{value.value} {value.unit}'
        elif isinstance(value, (list, tuple)):
            value = ','.join(str(v) for v in value)
        elif value is None:
            value = 'None'
        elif isinstance(value, bool):
            value = int(value)
        # Indexed cards, not truncated names: 'C_' + key[:6] collided
        # (DEBLEND_NTHRESH/DEBLEND_CONT, GROUP_BUFFER/GROUP_SIZE_LIMIT), silently
        # overwriting one of each pair. The real name lives in the comment.
        hdr[f'CFG{j:02d}'] = (str(value)[:68], key)
    if extra:
        for j, (k, v) in enumerate(extra.items()):
            hdr[f'APCOR{j:02d}'] = (str(v)[:68], f'PSF aperture correction, {k}')
    return hdr


def log_memory_usage(logger, tag='', verbose=False):
    """Log the current process resident set size.

    Referenced by ``detect_sources_lite`` but never defined, so importing it
    raised ImportError and made that entry point unusable.

    Args:
        logger: Logger to write to.
        tag: Short label identifying the call site.
        verbose: If True, log at INFO level instead of DEBUG.

    Returns:
        float or None: Resident set size in GB, or None if psutil is unavailable.
    """
    try:
        import psutil
    except ImportError:
        logger.debug(f'{tag}: psutil not installed, cannot report memory usage')
        return None
    rss = psutil.Process(os.getpid()).memory_info().rss / 1e9
    (logger.info if verbose else logger.debug)(f'{tag}: RSS = {rss:.2f} GB')
    return rss





def create_circular_mask(h, w, center=None, radius=None):
    """Create a binary circular mask of a given size.

    Pixels whose distance from ``center`` is less than or equal to ``radius``
    are set to 1; all others are 0.

    Args:
        h: Height of the output mask in pixels.
        w: Width of the output mask in pixels.
        center: ``[x, y]`` pixel coordinates of the circle center.
            Defaults to the image midpoint when None.
        radius: Radius of the circle in pixels.  Defaults to the largest
            radius that fits entirely within the image when None.

    Returns:
        numpy.ndarray: Integer array of shape ``(h, w)`` with 1 inside the
            circle and 0 outside.
    """
    if center is None: # use the middle of the image
        center = [int(w/2), int(h/2)]
    if radius is None: # use the smallest distance between the center and image walls
        radius = min(center[0], center[1], w-center[0], h-center[1])

    Y, X = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((X - center[0])**2 + (Y-center[1])**2)

    mask = np.zeros((h, w), dtype=int)
    mask[dist_from_center <= radius] = 1
    return mask


def _select_optimal_dtype(coordinates):
    """Select optimal numpy dtype based on coordinate range.
    
    Chooses the smallest dtype that can represent the coordinate values,
    preferring unsigned types for non-negative coordinates.
    
    Args:
        coordinates: Array-like or iterable of coordinate values
        
    Returns:
        numpy dtype: Optimal dtype (uint16, uint32, uint64, int16, int32, or int64)
        
    Examples:
        >>> _select_optimal_dtype([0, 100, 1000])
        dtype('uint16')
        >>> _select_optimal_dtype([-100, 100])
        dtype('int16')
    """
    if not hasattr(coordinates, '__len__') or len(coordinates) == 0:
        return np.uint16  # Default for empty
    
    coords_array = np.asarray(coordinates)
    if coords_array.size == 0:
        return np.uint16
        
    max_coord = coords_array.max()
    min_coord = coords_array.min()
    
    # Select appropriate dtype based on data range
    if min_coord < 0:
        # Need signed integer
        if max_coord < INT16_MAX and min_coord >= INT16_MIN:
            return np.int16
        elif max_coord < INT32_MAX and min_coord >= INT32_MIN:
            return np.int32
        else:
            return np.int64
    else:
        # Can use unsigned integer (more range for same bytes)
        if max_coord < UINT16_MAX:
            return np.uint16  # 2 bytes, range: 0-65,535
        elif max_coord < UINT32_MAX:
            return np.uint32  # 4 bytes, range: 0-4,294,967,295
        else:
            return np.uint64  # 8 bytes
    


class SimpleGalaxy(ExpGalaxy):
    """Exponential galaxy with a fixed, spherical shape.

    Defines the ``SIMP`` profile used to stand in for marginally-resolved
    sources. The effective radius and ellipticity are frozen, so only position
    and flux are free parameters during fitting.

    The radius comes from ``conf.SIMPLEGALAXY_REFF`` (arcsec). The 0.45"
    fallback is inherited from the Legacy Survey SIMP model, which was tuned for
    roughly 1.2" ground-based seeing; it is too large for a space-based PSF. For
    Euclid NISP, whose PSF FWHM runs 0.32-0.45", 0.45" exceeds the resolution
    limit in most bands, and 82% of fitted ExpGalaxy radii fall below it
    (CDFS median 0.296"). Set it per field -- 0.25-0.30" is a reasonable
    starting point for NISP.

    NOTE this is a CLASS attribute on purpose. ``__init__`` forwards only
    ``(pos, brightness)`` to ``ExpGalaxy``, which reads the third parameter off
    the class; that is also why ``getNamedParams`` has two entries and why
    ``isParamFrozen('shape')`` is hardcoded to True. Making it an instance
    attribute would desynchronise those. It is therefore evaluated once at
    import, so it is a per-run setting, not a per-band one.
    """

    shape = EllipseE(float(getattr(conf, 'SIMPLEGALAXY_REFF', 0.45)), 0., 0.)

    def __init__(self, *args):
        """Initialize SimpleGalaxy with position and brightness arguments.

        Args:
            *args: Positional arguments forwarded to ``ExpGalaxy.__init__``,
                typically ``(pos, brightness)``.
        """
        super(SimpleGalaxy, self).__init__(*args)

    def __str__(self):
        """Return a human-readable string representation.

        Returns:
            str: Description including name, position, and brightness.
        """
        return (self.name + ' at ' + str(self.pos)
                + ' with ' + str(self.brightness))

    def __repr__(self):
        """Return an unambiguous string representation.

        Returns:
            str: Repr string including class name, position, and brightness.
        """
        return (self.name + '(pos=' + repr(self.pos) +
                ', brightness=' + repr(self.brightness) + ')')

    @staticmethod
    def getNamedParams():
        """Return the mapping of parameter names to indices.

        Returns:
            dict: ``{'pos': 0, 'brightness': 1}``
        """
        return dict(pos=0, brightness=1)

    def getName(self):
        """Return the model name string.

        Returns:
            str: ``'SimpleGalaxy'``
        """
        return 'SimpleGalaxy'

    ### HACK -- for Galaxy.getParamDerivatives()
    def isParamFrozen(self, pname):
        """Check whether a named parameter is frozen.

        Always returns True for ``'shape'`` so that the effective radius
        and ellipticity are not optimised.  All other parameters delegate
        to the parent ``ExpGalaxy``.

        Args:
            pname: Parameter name to query.

        Returns:
            bool: True if the parameter is frozen, False otherwise.
        """
        if pname == 'shape':
            return True
        return super(SimpleGalaxy, self).isParamFrozen(pname)




def _identity_pixel_map(array, logger=None):
    """Group a labelled array's pixel coordinates by label, without reprojecting.

    Used when the input and output grids are identical, or when the caller has
    forced simple mapping, so that an output pixel is just the input pixel.

    Args:
        array: 2-D integer label map, 0 meaning unlabelled.
        logger: Optional logger for progress messages.

    Returns:
        dict: ``{label_id: (y_array, x_array)}`` of pixel coordinates per label.
            Empty if the array has no labelled pixels.
    """
    if logger is not None:
        logger.info('Building a mapping dictionary...')
    y, x = np.nonzero(array)
    if len(y) == 0:
        return {}
    labels = array[y, x]
    dtype = _select_optimal_dtype(np.concatenate([y, x]))

    # Sort once by label and slice, rather than rescanning the whole coordinate
    # list for every unique label (which was O(n_labels x n_pixels)).
    order = np.argsort(labels, kind='stable')
    labels = labels[order]
    y, x = y[order].astype(dtype), x[order].astype(dtype)
    boundaries = np.flatnonzero(np.diff(labels)) + 1
    starts = np.concatenate(([0], boundaries))
    stops = np.concatenate((boundaries, [len(labels)]))
    return {labels[s]: (y[s:e], x[s:e]) for s, e in zip(starts, stops)}


def map_discontinuous(input, out_wcs, out_shape, force_simple=False):
    """Map a labeled integer array from one WCS grid to another.

    Reprojects a discontinuous map (e.g., segmentation map) by tracking
    which output pixels each labeled region covers.  When the input and
    output grids share the same shape and pixel scale, a fast direct index
    copy is used.  Otherwise the mapping is computed via
    :func:`map_ids_to_coarse_pixels` (single-core) or
    :func:`parallel_process` (multi-core, controlled by ``conf.NCPUS``).

    Args:
        input: Tuple ``(array, in_wcs)`` where ``array`` is the 2-D
            integer label map and ``in_wcs`` is its astropy ``WCS``.
        out_wcs: Astropy ``WCS`` for the output (coarse) grid.
        out_shape: ``(ny, nx)`` pixel dimensions of the output grid.
        force_simple: If True, bypass reprojection and apply a direct
            pixel-coordinate copy even when grids differ.  Small regions
            may be lost. Defaults to False.

    Returns:
        dict: Mapping ``{label_id: (y_array, x_array)}`` giving the
            output-grid pixel coordinates occupied by each label.
    """
    # for some resolution regimes, you cannot make a new, complete segmap with the new pixel scale!
    array, in_wcs = input
    logger = logging.getLogger('farmer.map_discontinuous')
    logger.info(f'Mapping {len(np.unique(array)[1:])} regions to new resolution...')

    scl_in = np.array([val.value for val in in_wcs.proj_plane_pixel_scales()])
    scl_out = np.array([val.value for val in out_wcs.proj_plane_pixel_scales()])

    # Same grid: an output pixel IS the input pixel, so skip the WCS round-trip
    # entirely. NOTE: this used to fall through into the reprojection below, which
    # silently discarded the result it had just computed.
    if (array.shape == out_shape) & (np.abs(scl_in - scl_out).max() < 0.001):
        logger.debug('No reprojection needed -- same shape and pixel scale')
        return _identity_pixel_map(array, logger)

    if force_simple:
        logger.warning('Simple mapping has been forced! Small regions may be cannibalized... ')
        return _identity_pixel_map(array, logger)

    # The grids genuinely differ: reproject pixel by pixel.
    # NOTE: Multiprocessing is disabled by default (NCPUS=0) due to high memory overhead
    # when copying WCS objects across processes. The vectorized single-core version
    # (map_ids_to_coarse_pixels) is typically faster for most use cases.
    if conf.NCPUS == 0:
        logger.info('Mapping to a different pixel grid using single-core vectorized reprojection')
        return map_ids_to_coarse_pixels(array, out_wcs, in_wcs)

    logger.info(f'Mapping to a different pixel grid using multiprocessing (NCPU = {conf.NCPUS})')
    logger.warning('Multiprocessing may consume significant memory due to WCS object copying')
    return parallel_process(array, out_wcs, in_wcs, n_processes=conf.NCPUS)



def map_ids_to_coarse_pixels(fine_pixel_data, coarse_wcs, fine_wcs, offset=0):
    """Map object IDs from fine grid to coarse grid pixels.
    
    Vectorized implementation for performance - transforms all pixels in batches
    rather than looping over individual pixels.
    
    Args:
        fine_pixel_data: 2D array with object IDs
        coarse_wcs: WCS for coarse (output) grid
        fine_wcs: WCS for fine (input) grid
        offset: Y-offset for parallel processing chunks (default: 0)
        
    Returns:
        dict: Mapping of object_id -> (y_coords, x_coords) as numpy arrays
        
    Note:
        Uses sets to eliminate duplicate coordinates, then converts to
        memory-efficient numpy arrays with optimal dtype.
    """
    logger = logging.getLogger('farmer.map_ids_to_coarse_pixels')
    
    # Get non-zero pixels (vectorized)
    y_fine, x_fine = np.nonzero(fine_pixel_data)
    obj_ids = fine_pixel_data[y_fine, x_fine]
    
    if len(obj_ids) == 0:
        logger.warning('No objects found in fine pixel data')
        return {}
    
    logger.debug(f'Processing {len(obj_ids)} non-zero pixels from {len(np.unique(obj_ids))} objects')
    
    # Process in chunks to avoid memory issues with very large images
    chunk_size = 10000  # Adjust based on available memory
    id_to_coarse_pixel_map = {}
    
    for chunk_start in range(0, len(obj_ids), chunk_size):
        chunk_end = min(chunk_start + chunk_size, len(obj_ids))
        y_chunk = y_fine[chunk_start:chunk_end]
        x_chunk = x_fine[chunk_start:chunk_end]
        ids_chunk = obj_ids[chunk_start:chunk_end]
        
        # Create all 4 corners for all pixels in this chunk (vectorized)
        # Shape: (n_pixels, 4) for each coordinate
        x_corners = np.column_stack([
            x_chunk,        # bottom-left
            x_chunk + 1,    # bottom-right
            x_chunk,        # top-left
            x_chunk + 1     # top-right
        ])
        y_corners = np.column_stack([
            y_chunk + offset,      # bottom-left
            y_chunk + offset,      # bottom-right
            y_chunk + offset + 1,  # top-left
            y_chunk + offset + 1   # top-right
        ])
        
        # Flatten to transform all corners at once
        x_all = x_corners.flatten()
        y_all = y_corners.flatten()
        
        # Batch WCS transformation (much faster than individual transforms)
        try:
            world_coords = fine_wcs.pixel_to_world_values(x_all, y_all)
            coarse_coords = coarse_wcs.world_to_pixel_values(world_coords[0], world_coords[1])
        except Exception as e:
            logger.error(f'WCS transformation failed: {e}')
            # Fall back to pixel-by-pixel for this chunk
            logger.warning(f'Falling back to slow per-pixel processing for chunk {chunk_start}-{chunk_end}')
            for i, (y, x, obj_id) in enumerate(zip(y_chunk, x_chunk, ids_chunk)):
                if obj_id == 0:
                    continue
                pixel_corners = [(x, y + offset), (x + 1, y + offset), 
                                (x, y + offset + 1), (x + 1, y + offset + 1)]
                try:
                    world_corners = fine_wcs.pixel_to_world_values(
                        [c[0] for c in pixel_corners], [c[1] for c in pixel_corners])
                    coarse_pixel_coords = coarse_wcs.world_to_pixel_values(
                        world_corners[0], world_corners[1])
                    
                    min_x = int(np.floor(min(coarse_pixel_coords[0])))
                    max_x = int(np.ceil(max(coarse_pixel_coords[0])))
                    min_y = int(np.floor(min(coarse_pixel_coords[1])))
                    max_y = int(np.ceil(max(coarse_pixel_coords[1])))
                    
                    if obj_id not in id_to_coarse_pixel_map:
                        id_to_coarse_pixel_map[obj_id] = set()
                    for cx in range(min_x, max_x):
                        for cy in range(min_y, max_y):
                            id_to_coarse_pixel_map[obj_id].add((cy, cx))
                except Exception as e2:
                    logger.warning(f'Failed to process pixel ({x}, {y}): {e2}')
                    continue
            continue
        
        # Reshape back to (n_pixels, 4, 2) - 4 corners per pixel
        coarse_x = coarse_coords[0].reshape(-1, 4)
        coarse_y = coarse_coords[1].reshape(-1, 4)
        
        # For each pixel, find bounding box in coarse grid
        min_x = np.floor(coarse_x.min(axis=1)).astype(int)
        max_x = np.ceil(coarse_x.max(axis=1)).astype(int)
        min_y = np.floor(coarse_y.min(axis=1)).astype(int)
        max_y = np.ceil(coarse_y.max(axis=1)).astype(int)
        
        # Accumulate coordinates for each object
        for i, obj_id in enumerate(ids_chunk):
            if obj_id == 0:
                continue
                
            if obj_id not in id_to_coarse_pixel_map:
                id_to_coarse_pixel_map[obj_id] = set()
            
            # Add all pixels in the bounding box
            for cx in range(min_x[i], max_x[i]):
                for cy in range(min_y[i], max_y[i]):
                    id_to_coarse_pixel_map[obj_id].add((cy, cx))
    
    logger.debug(f'Mapped {len(id_to_coarse_pixel_map)} objects to coarse grid')
    
    # Convert sets to numpy arrays for efficient storage and usage
    # Determine optimal dtype based on coordinate range
    all_coords = [c for coords_set in id_to_coarse_pixel_map.values() for c in coords_set]
    dtype = _select_optimal_dtype([c[0] for c in all_coords] + [c[1] for c in all_coords] if all_coords else [])
    
    for obj_id in id_to_coarse_pixel_map:
        coords_set = id_to_coarse_pixel_map[obj_id]
        if len(coords_set) > 0:
            coords = np.array(list(coords_set), dtype=dtype)
            # Keep as numpy arrays - much more memory efficient than Python lists
            id_to_coarse_pixel_map[obj_id] = (coords[:, 0], coords[:, 1])
        else:
            id_to_coarse_pixel_map[obj_id] = (np.array([], dtype=dtype), np.array([], dtype=dtype))

    return id_to_coarse_pixel_map

def parallel_process(fine_pixel_data, coarse_wcs, fine_wcs, n_processes=1):
    """Map object IDs from a fine grid to a coarse grid using multiple processes.

    Splits ``fine_pixel_data`` into ``n_processes`` row-chunks and processes
    each chunk with :func:`map_ids_to_coarse_pixels` in a
    ``multiprocessing.Pool``.  Results are merged by concatenating the
    coordinate arrays for each object ID across all chunks.

    Args:
        fine_pixel_data: 2-D array with integer object IDs on the fine grid.
        coarse_wcs: Astropy ``WCS`` for the coarse (output) grid.
        fine_wcs: Astropy ``WCS`` for the fine (input) grid.
        n_processes: Number of parallel worker processes.  Values < 1 are
            treated as 1. Defaults to 1.

    Returns:
        collections.OrderedDict: Mapping ``{obj_id: (y_coords, x_coords)}``
            sorted by object ID, where arrays give coarse-grid pixel positions.
    """
    if n_processes < 1:
        n_processes = 1

    # Split the fine grid into chunks
    chunks = np.array_split(fine_pixel_data, n_processes)
    arrs = np.array_split(np.arange(len(fine_pixel_data)), n_processes)
    offsets = [0]
    for i, arr in enumerate(arrs[:-1]):
        offsets.append(offsets[i] + len(arr))
    # print(offsets)
    
    # # Use multiprocessing to process chunks in parallel
    with Pool(n_processes) as pool:
        results = pool.starmap(map_ids_to_coarse_pixels, [(chunk, coarse_wcs, fine_wcs, offset) for (chunk, offset) in zip(chunks, offsets)])

    # Combine results from all processes
    combined_results = {}
    for result in results:
        for obj_id, pixels in result.items():
            if obj_id in combined_results:
                # Concatenate numpy arrays efficiently
                combined_results[obj_id] = (
                    np.concatenate([combined_results[obj_id][0], pixels[0]]),
                    np.concatenate([combined_results[obj_id][1], pixels[1]])
                )
            else:
                combined_results[obj_id] = pixels

    # Sort the combined results by object ID and return as an OrderedDict
    sorted_combined_results = OrderedDict(sorted(combined_results.items()))
    
    return sorted_combined_results

# Dictionaries keyed by source or group id, which must lose ids on disk when they do in memory
HDF5_PRUNED_DICTS = ('model_catalog', 'fit_status', 'segmap', 'groupmap')


def recursively_save_dict_contents_to_group(h5file, dic, path='/'):
    """Recursively save dictionary to HDF5 group.
    
    Optimized version with type checking ordered by frequency of occurrence
    and pre-compiled type tuples for faster isinstance() checks.
    
    Args:
        h5file: Open h5py file handle
        dic: Dictionary to save
        path: HDF5 group path (default: '/')
        
    Raises:
        ValueError: If arguments are invalid types
    """
    logger = logging.getLogger('farmer.hdf5')

    # Argument type checking
    if not isinstance(dic, dict):
        raise ValueError("must provide a dictionary")        
    if not isinstance(path, str):
        raise ValueError("path must be a string")
    if not isinstance(h5file, h5py._hl.files.File):
        raise ValueError("must be an open h5py file")
    
    # Pre-compiled type tuples (faster than repeating in each isinstance call)
    numeric_types = (np.int32, np.int64, np.float64, str, float, np.float32, int)
    tractor_model_types = (PointSource, SimpleGalaxy, ExpGalaxy, DevGalaxy, FixedCompositeGalaxy)
    
    # Ensure path exists
    if path not in h5file.keys():
        h5file.create_group(path)
    
    # Save items to the hdf5 file
    for key, item in dic.items():
        logger.debug(f'  ... {path}{key} ({type(item)})')
        key = str(key)
        # 'logger' is not serialisable; 'group_bboxes' is a derived cache of thousands
        # of tiny tuples that is far cheaper to recompute than to write as thousands of
        # HDF5 datasets (see Brick.get_group_bbox, which rebuilds it on demand).
        # 'aperture_catalogs' is written to its own FITS file by
        # BaseImage.write_aperture_catalog and is recomputable in a single pass. It is
        # skipped here because it is wide by construction -- nine columns per aperture
        # per band -- and HDF5 caps a compound datatype at a 64 KB object header
        # message, so a wide enough aperture table fails write_hdf5 with "object header
        # message is too large" and takes the whole brick write down with it.
        if key in ('logger', 'group_bboxes', 'aperture_catalogs'):
            continue
            
        # Convert lists/tuples to numpy arrays early
        if isinstance(item, (list, tuple)):
            try:
                item = np.array(item)
            except (ValueError, TypeError):
                # Items are Quantity objects - extract values in degrees
                item = np.array([i.to(u.deg).value for i in item])
        
        # Most common types first for faster short-circuiting
        # 1. Numpy arrays (most common in scientific code)
        if isinstance(item, np.ndarray):
            if key == 'bands':
                # Convert band names to byte strings for HDF5 compatibility
                item = np.array(item).astype(HDF5_STRING_DTYPE)
                try:
                    h5file[path].create_dataset(key, data=item)
                except (ValueError, RuntimeError):
                    # Dataset already exists - delete and recreate
                    item = np.array(item)
                    del h5file[path][key]
                    h5file[path].create_dataset(key, data=item)
            else:
                # Try creating new dataset, update if exists, convert to bytes as last resort
                try:
                    existing = h5file[path].get(key)
                    if isinstance(existing, h5py.Dataset) and existing.shape != item.shape:
                        # e.g. the segments and group ids of a brick detected again
                        del h5file[path][key]
                    try:
                        h5file[path].create_dataset(key, data=item)
                    except (ValueError, RuntimeError):
                        # Dataset exists - update in place
                        h5file[path][key][...] = item
                except (TypeError, ValueError):
                    # Type incompatible - try as byte string
                    try:
                        item = np.array(item).astype(HDF5_STRING_DTYPE)
                        h5file[path].create_dataset(key, data=item)
                    except (ValueError, RuntimeError):
                        # Update existing dataset
                        h5file[path][key][...] = item
        
        # 2. Dictionaries (also very common)
        elif isinstance(item, dict):
            if key in HDF5_PRUNED_DICTS and isinstance(h5file[path].get(key), h5py.Group):
                # Keyed by source or group id. An update only adds and overwrites, so
                # ids dropped since the last write would come back on reload.
                stored, current = h5file[path][key], {str(k) for k in item}
                for container in (stored, stored.attrs):
                    for old in [k for k in container if k not in current]:
                        del container[old]
            if len(item) == 0:
                try:
                    h5file[path][key]
                except KeyError:
                    h5file[path].create_group(key)  # empty group
            else:
                recursively_save_dict_contents_to_group(h5file, item, path + key + '/')
        
        # 3. Simple numeric types (attributes)
        elif isinstance(item, numeric_types):
            h5file[path].attrs[key] = item
        
        # 4. Boolean (needs conversion)
        elif isinstance(item, np.bool_):
            h5file[path].attrs[key] = int(item)
        
        # 5. Tractor model types (recursive)
        elif isinstance(item, tractor_model_types):
            if key == 'variance':
                continue
            # thawAllRecursive, NOT unfreezeParams (nor thawAllParams): set_priors
            # freezes INSIDE the sub-objects -- pos.freezeAllParams(),
            # shape.freezeParam(i) -- and neither of the other two recurses into
            # them. With all-frozen phot_priors that made every serialised model
            # 'brightness.* + name' and nothing else: no position, no shape, so a
            # reloaded brick could not rebuild its models at all (KeyError on
            # 'pos.ra' in the reader below). Leaving the model thawed afterwards is
            # harmless: set_priors re-applies the freezing before every fit.
            item.thawAllRecursive()
            item.variance.thawAllRecursive()
            model_params = dict(zip(item.getParamNames(), item.getParams()))
            model_params['name'] = item.name
            model_params['variance'] = dict(zip(item.variance.getParamNames(), item.variance.getParams()))
            model_params['variance']['name'] = item.name
            recursively_save_dict_contents_to_group(h5file, model_params, path + key + '/')
        
        # 6. Astropy Table
        elif isinstance(item, Table):
            # NOTE: Default astropy.table handler creates a new file - we already have one open!
            if any(col.info.dtype.kind == "U" for col in item.itercols()):
                item = item.copy(copy_data=False)
                item.convert_unicode_to_bytestring()
            
            header_yaml = meta.get_yaml_from_table(item)
            header_encoded = np.array([h.encode("utf-8") for h in header_yaml])
            if key in h5file[path]:
                del h5file[path][key]
                del h5file[path][f"{key}.__table_column_meta__"]
            h5file[path].create_dataset(key, data=item.as_array())
            h5file[path].create_dataset(f"{key}.__table_column_meta__", data=header_encoded)
        
        # 7. Astropy Quantity
        elif isinstance(item, u.quantity.Quantity):
            h5file[path].attrs[key] = item.value
            h5file[path].attrs[key + '_unit'] = item.unit.to_string()
        
        # 8. Astropy SkyCoord
        elif isinstance(item, SkyCoord):
            h5file[path].attrs[key] = item.to_string(precision=10)
        
        # 9. WCS
        elif isinstance(item, WCS):
            h5file[path].attrs[key] = item.to_header_string()
        
        # 10. FITS Header
        elif isinstance(item, fits.header.Header):
            h5file[path].attrs[key] = item.tostring()
        
        # 11. Cutout2D (recursive)
        elif isinstance(item, utils.Cutout2D):
            recursively_save_dict_contents_to_group(h5file, item.__dict__, path + key + '/')
        
        # Other types cannot be saved
        else:
            logger.debug(f'Cannot save {key} of type {type(item)}')

def recursively_load_dict_contents_from_group(h5file, path='/', ans=None):
    """Recursively load an HDF5 group into a nested Python dictionary.

    Traverses all datasets and sub-groups under ``path``, converting each
    to an appropriate Python/NumPy/Astropy object.  Handles the following
    special cases automatically:

    - ``bands`` datasets are decoded to a Python list of strings.
    - ``size`` / ``buffsize`` / ``pixel_scales`` datasets are restored with
      ``astropy.units.deg`` attached.
    - Catalog datasets are restored as ``astropy.table.Table`` objects.
    - ``Cutout2D``-backed image groups (``science``, ``segmap``, etc.) are
      reconstructed from their stored WCS and pixel position.
    - Tractor source model groups are reconstructed as the appropriate
      model objects (``PointSource``, ``ExpGalaxy``, etc.).
    - Group attributes containing WCS strings, FITS headers, ``SkyCoord``
      strings, and Quantity unit pairs are restored to their native types.

    Args:
        h5file: Open ``h5py.File`` object to read from.
        path: HDF5 path of the group to load. Defaults to ``'/'``.
        ans: Accumulator dictionary; populated recursively. Pass ``None``
            to start a fresh dictionary. Defaults to None.

    Returns:
        dict: Nested dictionary mirroring the HDF5 group hierarchy.
    """
    logger = logging.getLogger('farmer.hdf5')

    # return h5file[path]
    if ans is None:
        ans = {}
    if path == '/':
        for attr in h5file.attrs:
            value = h5file.attrs[attr]
            if attr == 'position':
                ans[attr] = SkyCoord(value, unit=u.deg)
            else:
                ans[attr] = value
    for key, item in h5file[path].items():
        try:
            key = int(key)
        except (ValueError, TypeError):
            pass  # Key is not an integer, keep as string
        logger.debug(f'  ... {item.name} ({type(item)})')
        if isinstance(item, h5py._hl.dataset.Dataset):
            if '.__table_column_meta__' in item.name:
                continue
            if item.shape is None:
                ans[key] = {}
            elif item[...].dtype in (HDF5_STRING_DTYPE, '|S9'):
                if key == 'bands':
                    ans[key] = item[...].astype(str).tolist()
                else:
                    ans[key] = item[...].astype(str)
            elif ('pixel_scales' in item.name) | (key in ('size', 'buffsize')):
                dx, dy = item[...]
                ans[key] = (dx*u.deg, dy*u.deg)
            elif ('catalogs' in item.name):
                ans[key] = Table.read(h5file.filename, item.name)
                ans[key]['ra'].unit = u.deg
                ans[key]['dec'].unit = u.deg
            else:
                ans[key] = item[...] 
        elif isinstance(item, h5py._hl.group.Group):
            ans[key] = {}
            if key == 'model_catalog':
                ans[key] = OrderedDict()
            if ('data' in item.name) & (key in ('science', 'weight', 'mask', 'segmap', 'groupmap', 'background', 'rms', 'model', 'residual', 'chi')):
                if 'data' in item.keys():
                    awcs = WCS(fits.header.Header.fromstring(item.attrs['wcs']))
                    ppix = item['input_position_cutout'][...]
                    pos = awcs.pixel_to_world(ppix[0], ppix[1])
                    # read the array ONCE -- `item['data'][...]` twice in one
                    # expression pulled every image out of the file two times over
                    arr = item['data'][...]
                    ans[key] = Cutout2D(arr, pos, np.shape(arr), wcs=awcs)
                    logger.debug(f'  ...... building cutout')
                    for key2 in item:
                        logger.debug(f'          * {key2}')
                        # 'data' is already loaded; re-reading it here made it three
                        ans[key].__dict__[key2] = arr if key2 == 'data' else item[key2][...]
                    for key2 in item.attrs.keys():
                        logger.debug(f'          * {key2}')
                        if key2 != 'wcs':
                            ans[key].__dict__[key2] = item.attrs[key2]
                elif (('detection') not in path) & (key in ('segmap', 'groupmap')):
                    ans[key] = recursively_load_dict_contents_from_group(h5file, path + str(key) + '/', ans[key])

            elif 'variance' in item.name:
                # TODO
                continue

            elif ('model' in item.name) & ('name' in item.attrs):
                is_variance = False
                for item in (item, item['variance']):
                    name = item.attrs['name']
                    _attrs = item.attrs
                    def _a(key, _attrs=_attrs):
                        """Model parameter, or NaN if this is a legacy checkpoint.

                        Files written before the thawAllRecursive fix above carry only
                        brightness.* and name. NaN rather than a default so that an
                        unrepaired model fails loudly instead of quietly fitting at
                        (0, 0) with a round profile; callers that reload such a brick
                        must restore pos/shape from the brick's .cat first.
                        """
                        return _attrs[key] if key in _attrs else np.nan
                    pos = RaDecPos(_a('pos.ra'), _a('pos.dec'))
                    fluxes = {}
                    for param in item.attrs:
                        if param.startswith('brightness'):
                            fluxes[param.split('.')[-1]] = item.attrs[param]
                    flux = Fluxes(**fluxes)
        
                    if name == 'PointSource':
                        model = PointSource(pos, flux)
                        model.name = name
                    elif name == 'SimpleGalaxy':
                        model = SimpleGalaxy(pos, flux)
                    elif name == 'ExpGalaxy':
                        shape = EllipseESoft(_a('shape.logre'), _a('shape.ee1'), _a('shape.ee2'))
                        model = ExpGalaxy(pos, flux, shape)
                    elif name == 'DevGalaxy':
                        shape = EllipseESoft(_a('shape.logre'), _a('shape.ee1'), _a('shape.ee2'))
                        model = DevGalaxy(pos, flux, shape)
                    elif name == 'FixedCompositeGalaxy':
                        shape_exp = EllipseESoft(_a('shapeExp.logre'), _a('shapeExp.ee1'), _a('shapeExp.ee2'))
                        shape_dev = EllipseESoft(_a('shapeDev.logre'), _a('shapeDev.ee1'), _a('shapeDev.ee2'))
                        model = FixedCompositeGalaxy(pos, flux, SoftenedFracDev(_a('fracDev.SoftenedFracDev')), shape_exp, shape_dev)
                    
                    if not is_variance:
                        ans[key] = model
                        is_variance = True
                    else:
                        ans[key].variance = model

            else:
                ans[key] = recursively_load_dict_contents_from_group(h5file, path + str(key) + '/', ans[key])
                for key2 in item.attrs:
                    logger.debug(f'  ...... attribute: {key2}')
                    if '_unit' in key2: continue
                    value = item.attrs[key2]
                    if key2 == 'psfcoords':
                        if np.any(value == 'none'):
                            ans[key][key2] = value
                        else:
                            if np.isscalar(value):
                                value = np.array([value])
                            ra, dec = np.array([val.split() for val in value]).astype(np.float64).T
                            ans[key][key2] = SkyCoord(ra*u.deg, dec*u.deg)
                    elif 'headers' in item.name:
                        ans[key][key2] = fits.header.Header.fromstring(value)
                    elif 'wcs' in item.name:
                        ans[key][key2] = WCS(fits.header.Header.fromstring(value))
                    elif 'position' in item.name:
                        ans[key][key2] = SkyCoord(value, unit=u.deg)
                    elif (key2+'_unit' in item.attrs):
                        ans[key][key2] = value * u.Unit(item.attrs[key2+'_unit'])
                    else:
                        ans[key][key2] = value
    return ans   
     


def dcoord_to_offset(coord1, coord2, offset='arcsec', pixel_scale=None):
    """Calculate offset between two sky coordinates.
    
    Computes the angular or pixel offset between two SkyCoord objects,
    accounting for spherical geometry with cosine declination correction.
    
    Args:
        coord1: First astropy SkyCoord
        coord2: Second astropy SkyCoord (reference position)
        offset: Output unit - 'arcsec' or 'pixel' (default: 'arcsec')
        pixel_scale: Tuple of (RA, Dec) pixel scales with units (required if offset='pixel')
        
    Returns:
        tuple: (dra, ddec) offset in specified units
            - dra: RA offset with cosine declination correction (negative for westward)
            - ddec: Declination offset
            
    Note:
        Uses midpoint declination for cosine correction to handle large separations.
    """
    if offset == 'arcsec':
        corr = np.cos(0.5*(coord1.dec.to(u.rad).value + coord2.dec.to(u.rad).value))
        dra = (corr * (coord1.ra - coord2.ra)).to(u.arcsec).value
        ddec = (coord1.dec - coord2.dec).to(u.arcsec).value
    elif offset == 'pixel':
        corr = np.cos(0.5*(coord1.dec.to(u.rad).value + coord2.dec.to(u.rad).value))
        dra = ((coord1.ra - coord2.ra) * corr / pixel_scale[0]).value
        ddec = ((coord1.dec - coord2.dec) / pixel_scale[1]).value
    return -dra, ddec


def cumulative(x):
    """Compute cumulative distribution function from data.
    
    Args:
        x: Array of numeric values (may contain NaN)
        
    Returns:
        tuple: (sorted_values, cumulative_probabilities)
            - sorted_values: x sorted in ascending order (NaN removed)
            - cumulative_probabilities: Normalized cumulative distribution [0, 1]
            
    Note:
        The plotting positions run from exactly 0 at the minimum to exactly 1 at
        the maximum, i.e. ``i/(N-1)``. That is fine for eyeballing a distribution
        on a plot, which is all this is used for, but it is a biased estimator of
        the underlying CDF -- do not use it for a KS test.

    Example:
        >>> x = np.array([3., 1., 2., np.nan, 4.])
        >>> vals, cdf = cumulative(x)
        >>> vals
        array([1., 2., 3., 4.])
        >>> cdf
        array([0.        , 0.33333333, 0.66666667, 1.        ])
    """
    x = x[~np.isnan(x)]
    N = len(x)
    if N == 0:
        return x, np.array([])
    if N == 1:
        return np.sort(x), np.array([0.])
    return np.sort(x), np.linspace(0., 1., N)


def _soften_fracdev(fracdev):
    """Invert SoftenedFracDev's sigmoid so a model STARTS at the requested fracDev.

    ``SoftenedFracDev.clipped()`` returns ``1/(1 + exp(4*(0.5 - f)))``, so passing a
    desired physical fraction straight into the constructor does not give you that
    fraction. This returns the soft parameter ``f`` that yields it.

    Args:
        fracdev: Desired deVaucouleurs flux fraction, 0 to 1. ``fracDev = 1`` is
            pure deV (tractor weights the dev component by ``f`` and exp by
            ``1 - f``), so a BETTER dev fit means a HIGHER fracDev.

    Returns:
        float: The soft parameter to hand to ``SoftenedFracDev``. The input is
            clipped to [0.02, 0.98] first, since the sigmoid diverges at the ends.
    """
    p = float(np.clip(fracdev, 0.02, 0.98))
    return 0.5 - np.log((1. - p) / p) / 4.


def get_params(model):
    """Extract source parameters from a Tractor model.

    Args:
        model: Tractor model object (PointSource, ExpGalaxy, DevGalaxy, etc.).
            ``model.statistics`` is optional: a model rebuilt from a catalog or an
            HDF5 file has none, and asking for its parameters should give the
            parameters rather than an AttributeError.

    Returns:
        OrderedDict: Dictionary of source parameters and errors
    """
    source = OrderedDict()

    if isinstance(model, PointSource):
        name = MODEL_TYPES['POINT']
    else:
        name = model.name
    source['name'] = name
    
    # Cache frequently accessed attributes
    brightness = model.getBrightness()
    variance_brightness = model.variance.getBrightness()
    source['_bands'] = np.array(list(brightness.getParamNames()))
    statistics = getattr(model, 'statistics', None) or {}

    # position
    pos = model.pos
    var_pos = model.variance.pos
    source['ra'] = pos.ra * u.deg
    source['ra_err'] = np.sqrt(var_pos.ra) * u.deg
    source['dec'] = pos.dec * u.deg
    source['dec_err'] = np.sqrt(var_pos.dec) * u.deg

    # Statistics that are not per band. The stage's 'total' group becomes total_<stat>;
    # every other entry is already a qualified name -- 'group_time', and the '*_ref'
    # cross-references store_models adds -- and keeps it. Prefixing those as well is
    # what used to produce columns called total_total_chisq_ref and total_group_time.
    for stat, value in statistics.items():
        if (stat in source['_bands']) or (stat in ('model', 'variance')):
            continue
        if stat == 'total':
            for substat, subvalue in value.items():
                source[f'total_{substat}'] = subvalue
        else:
            source[stat] = value

    # Helper function for shape parameters (reduces duplication)
    def _extract_shape_params(shape, variance_shape, suffix=''):
        """Extract shape parameters with optional suffix for composite models."""
        logre = shape.logre
        e = shape.e
        theta = shape.theta
        
        source[f'logre{suffix}'] = logre
        source[f'logre{suffix}_err'] = np.sqrt(variance_shape.logre)
        source[f'ellip{suffix}'] = e
        source[f'ellip{suffix}_err'] = np.sqrt(variance_shape.e)
        source[f'ee1{suffix}'] = shape.ee1
        source[f'ee1{suffix}_err'] = np.sqrt(variance_shape.ee1)
        source[f'ee2{suffix}'] = shape.ee2
        source[f'ee2{suffix}_err'] = np.sqrt(variance_shape.ee2)

        theta_deg = np.rad2deg(theta)
        source[f'theta{suffix}'] = theta_deg * u.deg
        source[f'theta{suffix}_err'] = np.rad2deg(np.sqrt(variance_shape.theta)) * u.deg

        reff = np.exp(logre) * u.arcsec
        source[f'reff{suffix}'] = reff
        # logre is a natural log (reff = exp(logre)), so d(reff)/d(logre) = reff.
        # A ln(10) factor here would only be right for reff = 10**logre.
        source[f'reff{suffix}_err'] = np.sqrt(variance_shape.logre) * reff

        abs_e = np.abs(e)
        boa = (1. - abs_e) / (1. + abs_e)
        if abs_e == 1:
            boa_sig = np.inf
        else:
            # boa depends on |e| alone: d(boa)/d|e| = -2/(1+|e|)**2. The previous
            # ratio form treated the (1-e) and (1+e) terms as independent, but both
            # come from the same e -- that understated boa_err by up to sqrt(2) at
            # low ellipticity. e is signed here (EllipseESoft unwraps it), so the
            # guard tests |e|: e == -1 also divides by zero.
            boa_sig = 2. * np.sqrt(variance_shape.e) / (1. + abs_e)**2
        source[f'ba{suffix}'] = boa
        source[f'ba{suffix}_err'] = boa_sig
        
        # Position angle East of North, degrees, wrapped to [0, 180) since an ellipse
        # has no head or tail. Tractor's shape.theta is ALREADY that angle: EllipseE.
        # getRaDecBasis maps the major axis to (dRA, dDec) = (sin theta, cos theta),
        # so atan2(East, North) = theta. The old `90 deg + theta` reported the MINOR
        # axis instead.
        source[f'pa{suffix}'] = (theta_deg % 180.) * u.deg
        # pa is theta up to a constant wrap, so pa_err is exactly theta_err
        source[f'pa{suffix}_err'] = np.rad2deg(np.sqrt(variance_shape.theta)) * u.deg

    # shape
    if model.name == 'SimpleGalaxy':
        pass  # SimpleGalaxy has fixed shape
    elif isinstance(model, (ExpGalaxy, DevGalaxy)):
        _extract_shape_params(model.shape, model.variance.shape)
    elif isinstance(model, FixedCompositeGalaxy):
        frac_dev = model.fracDev
        var_frac_dev = model.variance.fracDev
        source['softfracdev'] = frac_dev.getValue()
        source['fracdev'] = frac_dev.clipped()
        source['softfracdev_err'] = np.sqrt(var_frac_dev.getValue())
        source['fracdev_err'] = np.sqrt(var_frac_dev.clipped())
        
        _extract_shape_params(model.shapeExp, model.variance.shapeExp, '_exp')
        _extract_shape_params(model.shapeDev, model.variance.shapeDev, '_dev')

    # Photometry - cache constants
    log10_e = np.log10(np.e)
    
    for band in source['_bands']:
        # photometry - cache method calls
        flux = brightness.getFlux(band)
        var_flux = variance_brightness.getFlux(band)
        flux_err = np.sqrt(var_flux)
        mask = ((flux_err > 0) & np.isfinite(flux_err)).astype(np.int8)
        
        source[f'{band}_flux'] = flux * mask
        source[f'{band}_flux_err'] = flux_err * mask
        
        zpt = conf.BANDS[band]['zeropoint']
        source[f'_{band}_zpt'] = zpt
        
        # Pre-calculate conversion factor
        flux_to_ujy = 10**(-0.4 * (zpt - 23.9))
        source[f'{band}_flux_ujy'] = flux * flux_to_ujy * u.microjansky * mask
        source[f'{band}_flux_ujy_err'] = flux_err * flux_to_ujy * u.microjansky * mask

        # Guard the whole block: log10 of a non-positive flux is NaN/-inf while
        # the mag_err expression stays finite and negative, so a non-detection
        # would carry no mag but a negative error -- which passes any
        # mag_err < threshold cut. mag stays a Quantity in the NaN branch
        # because image.py reads .value off it for a diagnostic plot label.
        if mask and np.isfinite(flux) and flux > 0:
            source[f'{band}_mag'] = -2.5 * np.log10(flux) * u.mag + zpt * u.mag
            source[f'{band}_mag_err'] = 2.5 * log10_e / (flux / flux_err)
        else:
            source[f'{band}_mag'] = np.nan * u.mag
            source[f'{band}_mag_err'] = np.nan

        # statistics
        if band in statistics:
            for stat in statistics[band]:
                source[f'{band}_{stat}'] = statistics[band][stat]

    return source

APER_KIND_FIXED = 'fixed'
APER_KIND_PSF = 'psf'
APER_KIND_REFF = 'reff'


def _fmt_aper_tag(value):
    """Format an aperture size into a column-name-safe token (1.0 -> ``'1p0'``)."""
    return f'{value:g}'.replace('.', 'p').replace('-', 'm')


def build_aperture_specs():
    """Turn the aperture configuration into a list of aperture definitions.

    Reads ``conf.APER_DIAMETERS`` (fixed on-sky diameters), ``conf.APER_PSF_FACTORS``
    (diameters in units of the band PSF FWHM) and ``conf.APER_REFF_FACTORS``
    (diameters in units of each source's fitted effective radius). Any of the
    three may be empty.

    Returns:
        list[tuple[str, str, float]]: One ``(tag, kind, value)`` per aperture.
            ``kind`` is ``APER_KIND_FIXED``/``APER_KIND_PSF``/``APER_KIND_REFF``.
            For a fixed aperture the value is a diameter in arcsec; for the other
            two it is a dimensionless multiplier applied to a per-band or
            per-source size. ``tag`` goes into the output column names.
    """
    specs = []

    diameters = getattr(conf, 'APER_DIAMETERS', None)
    if diameters is not None:
        for diam in np.atleast_1d(diameters):
            diam_as = diam.to(u.arcsec).value if hasattr(diam, 'unit') else float(diam)
            specs.append((f'aper{_fmt_aper_tag(diam_as)}as', APER_KIND_FIXED, diam_as))

    for kind, attr, prefix in ((APER_KIND_PSF, 'APER_PSF_FACTORS', 'aperpsf'),
                               (APER_KIND_REFF, 'APER_REFF_FACTORS', 'aperreff')):
        factors = getattr(conf, attr, None)
        if factors is None:
            continue
        for factor in np.atleast_1d(factors):
            factor = float(factor)
            specs.append((f'{prefix}{_fmt_aper_tag(factor)}', kind, factor))

    return specs


def get_model_reff(model):
    """Effective radius of a fitted Tractor model, in arcsec.

    A PointSource has no size and returns NaN -- deliberately, so that a
    reff-scaled aperture on an unresolved source reads as missing rather than
    silently borrowing some other radius. SimpleGalaxy carries the fixed
    class-level shape from ``conf.SIMPLEGALAXY_REFF``. FixedCompositeGalaxy has
    two shapes, combined here with the clipped bulge fraction -- the same
    weighting the model itself uses to mix the two profiles.

    Args:
        model: Tractor model object.

    Returns:
        float: Effective radius in arcsec, or ``np.nan`` where undefined.
    """
    try:
        if isinstance(model, SimpleGalaxy):
            return float(getattr(conf, 'SIMPLEGALAXY_REFF', 0.45))
        if isinstance(model, FixedCompositeGalaxy):
            frac_dev = float(model.fracDev.clipped())
            reff_exp = float(np.exp(model.shapeExp.logre))
            reff_dev = float(np.exp(model.shapeDev.logre))
            return (1. - frac_dev) * reff_exp + frac_dev * reff_dev
        shape = getattr(model, 'shape', None)
        if shape is None:
            return np.nan
        # logre is a natural log of the radius in arcsec (see get_params)
        return float(np.exp(shape.logre))
    except (AttributeError, TypeError, ValueError):
        return np.nan


def _half_max_radius(profile, half):
    """Distance from ``profile[0]`` to where the profile first drops below ``half``.

    ``profile[0]`` is the peak end of a 1-D cut. The crossing is linearly
    interpolated between the bracketing samples, which is what makes this
    sub-pixel rather than a pixel count.

    Args:
        profile: 1-D array running outwards from the peak.
        half: Half of the peak value.

    Returns:
        float or None: Distance in pixels, or ``None`` if the profile never drops
            below ``half`` (the stamp is too small to contain the FWHM).
    """
    below = np.flatnonzero(profile < half)
    if len(below) == 0:
        return None
    i = below[0]
    if i == 0:
        return 0.
    hi, lo = float(profile[i - 1]), float(profile[i])
    if hi == lo:
        return float(i)
    return (i - 1) + (hi - half) / (hi - lo)


def _fwhm_half_max_crossing(img):
    """FWHM of a PSF stamp, in stamp pixels, from the interpolated half-max crossing.

    Interpolating the half-max crossing is what makes this sub-pixel. Counting the
    pixels above half maximum and reporting their extent instead -- which is what
    this used to do -- gives a whole number of pixels and lands up to a pixel low.
    A PSF is only a few pixels across, so that one-pixel bias is a ~25 percent
    error in anything scaled to the FWHM, including every PSF aperture. This is
    exact for a centred stamp and does not assume a Gaussian profile.

    Args:
        img: 2-D PSF stamp.

    Returns:
        float: FWHM in stamp pixels, or ``np.nan`` if it cannot be measured.
    """
    img = np.asarray(img, dtype=float)
    if not np.isfinite(img).any():
        return np.nan
    filled = np.where(np.isfinite(img), img, -np.inf)
    peak = filled.max()
    if not (peak > 0):
        return np.nan
    half = peak / 2.
    iy, ix = np.unravel_index(np.argmax(filled), filled.shape)

    widths = []
    for profile, centre in ((filled[iy, :], ix), (filled[:, ix], iy)):
        inward = _half_max_radius(profile[:centre + 1][::-1], half)
        outward = _half_max_radius(profile[centre:], half)
        if inward is None or outward is None:
            continue
        widths.append(inward + outward)
    if len(widths) == 0:
        return np.nan
    return float(np.mean(widths))


def native_psf_stamp(psfmodel, x=0., y=0.):
    """Unit-flux point-source stamp exactly as Tractor renders it on the image grid.

    For a sampling-1 ``PixelizedPSF`` this is the input stamp itself. For a
    model sampled on its own grid (PsfEx ``PSF_SAMP != 1``) it is the
    resampled image-pixel stamp -- the one that defines fitted fluxes -- which
    ``.img`` is not: that is on the model grid, with its own normalisation.

    Args:
        psfmodel: Tractor PSF object.
        x: Image x coordinate at which to evaluate a spatially varying PSF (pix).
        y: Image y coordinate at which to evaluate a spatially varying PSF (pix).

    Returns:
        numpy.ndarray or None: Odd-sized (ny, nx) stamp centred on its middle
            pixel, cropped symmetric about the PSF centre; None if no stamp.
    """
    # Integer position: a zero sub-pixel offset makes the Lanczos shift an
    # identity, so a sampling-1 stamp comes back unaltered.
    ix, iy = round(float(x)), round(float(y))       # pix
    patch = psfmodel.getPointSourcePatch(ix, iy)
    if patch is None:
        return None
    img = patch.patch
    ny, nx = img.shape
    cx, cy = ix - patch.x0, iy - patch.y0           # pix, PSF centre in the patch
    # A resampled stamp can come back even-sized with the centre off the middle.
    r = int(min(cx, cy, nx - 1 - cx, ny - 1 - cy))
    if r < 0:
        return None
    return img[cy - r:cy + r + 1, cx - r:cx + r + 1]


def group_centres(group_ids, ra, dec):
    """Sky centre of each group of sources, safe across RA = 0.

    Args:
        group_ids: Per-source group id. Id 0 is the ungrouped bucket, not a
            group: each such source is its own centre, or scattered companions
            would drag a shared "centre" across the field.
        ra: Source right ascensions, deg.
        dec: Source declinations, deg.

    Returns:
        tuple: ``(inverse, centres)`` -- per-source index into ``centres``, and
            a ``SkyCoord`` array of the normalised mean member unit vectors.
    """
    group_ids = np.asarray(group_ids, dtype=int)
    keys = np.where(group_ids != 0, group_ids, -(np.arange(group_ids.size) + 1))
    __, inverse = np.unique(keys, return_inverse=True)
    inverse = inverse.ravel()
    ra_rad, dec_rad = np.deg2rad(ra), np.deg2rad(dec)
    cx = np.bincount(inverse, weights=np.cos(dec_rad) * np.cos(ra_rad))
    cy = np.bincount(inverse, weights=np.cos(dec_rad) * np.sin(ra_rad))
    cz = np.bincount(inverse, weights=np.sin(dec_rad))
    centres = SkyCoord(np.rad2deg(np.arctan2(cy, cx)) % 360.,
                       np.rad2deg(np.arctan2(cz, np.hypot(cx, cy))), unit='deg')
    return inverse, centres


def get_psf_fwhm(psfmodel, pixel_scale, x=0., y=0.):
    """Full-width at half-maximum of a PSF model, on the sky.

    Args:
        psfmodel: Tractor PSF object (``PixelizedPSF``, ``PixelizedPsfEx``, ...).
        pixel_scale: Image pixel scale as an angle ``Quantity`` per pixel.
        x: Image x coordinate at which to evaluate a spatially varying PSF (pix).
        y: Image y coordinate at which to evaluate a spatially varying PSF (pix).

    Returns:
        astropy.units.Quantity: FWHM in arcsec, NaN arcsec if unmeasurable.
    """
    if psfmodel is None:
        return np.nan * u.arcsec
    try:
        # constantPsfAt returns self for a constant PSF and evaluates the basis
        # for a PsfEx model, so this one call covers both.
        stamp = psfmodel.constantPsfAt(float(x), float(y)).img
    except (AttributeError, TypeError, ValueError):
        return np.nan * u.arcsec

    fwhm_stamp = _fwhm_half_max_crossing(stamp)     # PSF-stamp pixels
    if not np.isfinite(fwhm_stamp):
        return np.nan * u.arcsec
    # A PSF stamp may be sampled more finely than the image it belongs to.
    # Tractor's `sampling` is the stamp step measured in image pixels, so this
    # converts stamp pixels -> image pixels BEFORE the pixel scale is applied.
    # Skipping it silently rescales every PSF aperture by the oversampling factor.
    sampling = getattr(psfmodel, 'sampling', 1.) or 1.
    return (fwhm_stamp * float(sampling)) * pixel_scale.to(u.arcsec)


def get_psf_curve_of_growth(psfmodel, x=0., y=0., subpix=5, nrad=64):
    """Encircled-energy curve of a PSF model, for point-source aperture corrections.

    Sums the unit-flux point-source stamp AS TRACTOR RENDERS IT ON THE IMAGE
    GRID (``getPointSourcePatch``) in ``nrad`` log-spaced circular apertures
    about its centre. That rendered stamp is what defines the fitted model
    fluxes (a fitted flux ``F`` means ``F x stamp`` matches the image), so
    dividing an aperture flux by this ``ee`` lands on the fitted-flux scale for
    a point source under ANY stamp convention. The stamp sum is deliberately
    NOT divided out: stamps normalised so the TRUE total is unity, with the
    wings extrapolated beyond the footprint, sum to the in-stamp fraction
    (< 1), and ``1/ee`` then restores the out-of-stamp wings too. Dividing by
    the stamp sum would silently cancel exactly that encoding --
    unit-normalising the stamp -- and cap the correction at the stamp edge.

    The PSF model's own pixel grid is NOT used: a PsfEx model with
    ``PSF_SAMP != 1`` sums to ~``1/PSF_SAMP**2`` on its grid but renders to
    ~unit sum on the image, so an encircled energy taken off the model grid is
    wrong by ``PSF_SAMP**2`` (19% for PSF_SAMP = 1.09; 4x for 0.5). For a
    ``PixelizedPSF`` at sampling 1 the rendered stamp IS the input stamp.

    Args:
        psfmodel: Tractor PSF object (``PixelizedPSF``, ``PixelizedPsfEx``, ...).
        x: Image x coordinate at which to evaluate a spatially varying PSF (pix).
        y: Image y coordinate at which to evaluate a spatially varying PSF (pix).
        subpix: sep sub-pixel edge sampling; pass the aperture photometry's own
            value so the correction and the measurement integrate identically.
        nrad: Number of radial samples.

    Returns:
        tuple: ``(radii, ee)`` -- aperture radii in IMAGE pixels and the
        enclosed stamp flux at each, both led by an exact ``(0, 0)`` anchor and
        ready for ``np.interp``; ``(None, None)`` if there is no usable stamp.
    """
    import sep

    if psfmodel is None:
        return None, None
    try:
        stamp = native_psf_stamp(psfmodel, x=x, y=y)
    except (AttributeError, TypeError, ValueError):
        return None, None
    if stamp is None:
        return None, None

    stamp = np.ascontiguousarray(stamp, dtype=np.float32)
    total = float(np.nansum(stamp))
    ny, nx = stamp.shape
    cx, cy = float(nx // 2), float(ny // 2)         # pix, PSF centre in the stamp
    rmax = min(cx, cy)                              # largest circle fully inside the stamp
    if not np.isfinite(total) or total <= 0 or rmax <= 1:
        return None, None

    radii = np.geomspace(0.25, rmax, int(nrad))     # image pixels
    flux, __, __ = sep.sum_circle(stamp, np.full(radii.size, cx),
                                  np.full(radii.size, cy), radii, subpix=subpix)
    # The true enclosed flux is monotone in radius; enforce it so a noise dip
    # in the wings cannot spike a 1/ee correction. No division by the stamp
    # sum (`total` above is only a junk guard) -- see the docstring.
    ee = np.maximum.accumulate(np.clip(flux, 0., None))

    return np.concatenate(([0.], radii)), np.concatenate(([0.], ee))


def set_priors(model, priors, prior_pos_on_sky=False):
    """Apply positional and morphological priors to a Tractor model.

    Reads the ``priors`` dictionary and freezes or adds Gaussian priors to the
    model's ``pos``, ``fracDev``, ``shape``, ``shapeDev``, ``shapeExp``, and
    ``reff`` parameters as specified.

    Args:
        model: Tractor model object (e.g. ``PointSource``, ``ExpGalaxy``).
        priors: Dictionary with any subset of keys:

            - ``'pos'``: ``'fix'``/``'freeze'`` to freeze position, a
              ``Quantity`` angle to add a Gaussian prior, or ``'none'`` to
              leave free.
            - ``'fracDev'``: ``'fix'``/``'freeze'`` to freeze the bulge
              fraction, or omit to leave free.
            - ``'shape'``: ``'fix'``/``'freeze'`` to freeze ellipticity
              parameters (keeping reff free), or omit to leave free.
            - ``'reff'``: ``'fix'``/``'freeze'`` to freeze effective radius,
              a ``Quantity`` angle for a Gaussian prior, or ``'none'`` to
              leave free.
        prior_pos_on_sky: If ``True``, the position prior is an on-sky angle:
            the RA prior sigma (deg) is ``sigma / cos(dec)``. If ``False``
            (legacy), ``sigma`` in degrees is used on both axes, which on the
            sky is a ``cos(dec)``-tighter RA prior (0.41x at dec 66). Callers
            pass ``conf.PRIOR_POS_ON_SKY``; see :func:`position_step_settings`.

    Returns:
        Tractor model with priors/freezes applied.
    """
    logger = logging.getLogger('farmer.priors')

    if priors is None:
        logger.warning('I was asked to set priors but I have none!')
        return model

    params = model.getNamedParams()
    for name in params:
        idx = params[name]
        if name == 'pos':
            if 'pos' in priors:
                if priors['pos'] in ('fix', 'freeze'):
                    model[idx].freezeAllParams()
                    logger.debug('Froze position')
                elif priors['pos'] != 'none':
                    sigma = priors['pos'].to(u.deg).value     # deg, on the sky
                    psigma = priors['pos'].to(u.arcsec)
                    # model[idx] is the RaDecPos: [ra, dec] in deg. An on-sky sigma is
                    # sigma / cos(dec) in RA; the legacy form skipped that factor.
                    sigma_ra = sigma
                    if prior_pos_on_sky:
                        sigma_ra = sigma / np.cos(np.deg2rad(model[idx][1]))
                    model[idx].addGaussianPrior('ra', mu=model[idx][0], sigma=sigma_ra)
                    model[idx].addGaussianPrior('dec', mu=model[idx][1], sigma=sigma)
                    logger.debug(f'Set positon prior +/- {psigma} (on sky: {prior_pos_on_sky})')
                else:
                    logger.debug('Position is free to vary')

        elif name == 'fracDev':
            if 'fracDev' in priors:
                if priors['fracDev'] in ('fix', 'freeze'):
                    model.freezeParam(idx)
                    logger.debug(f'Froze {name}')
                    # params = model[idx].getParamNames()
                    # for i, param in enumerate(params):
                    #     model[idx].freezeParam(i)
                    #     logger.debug(f'Froze {param}')
                else:
                    logger.debug('fracDev is free to vary') 

        elif name in ('shape', 'shapeDev', 'shapeExp'):
            if 'shape' in priors:
                if priors['shape'] in ('fix', 'freeze'):
                    sparams = model[idx].getParamNames()
                    for i, param in enumerate(sparams):
                        if i != 0: # leave reff alone
                            model[idx].freezeParam(i)
                            logger.debug(f'Froze {param}')
                else:
                    logger.debug(f'{name} is free to vary')   

            if 'reff' in priors:
                if priors['reff'] in ('fix', 'freeze'):
                    model[idx].freezeParam(0)
                    logger.debug(f'Froze {name} radius')
                elif priors['reff'] != 'none':
                    sigma = np.log(priors['reff'].to(u.arcsec).value)
                    psigma = priors['reff'].to(u.arcsec)
                    model[idx].addGaussianPrior('logre', mu=model[idx][0], sigma=sigma)    
                    logger.debug(f'Set {name} radius prior +/- {psigma}')   
                else:
                    logger.debug(f'{name} radius is free to vary')
    return model


# Position finite-difference step ------------------------------------------------
# PixelizedPSF and PixelizedPsfEx have no analytic position derivatives, so every
# model class differences the model in RA and Dec with the step from
# RaDecPos.getStepSizes() (tractor/pointsource.py, tractor/galaxy.py). RaDecPos
# hard-codes 1e-4 deg = 0.36", about two VIS FWHM: across a space-based PSF core the
# secant badly underestimates the slope and position fits barely move. The helpers
# below read the config keys that expose the step, resolve it for a set of staged
# bands, and stamp it on a model. Legacy configs without the keys keep Tractor's step.

POS_STEP_TRACTOR = 'tractor'        # leave RaDecPos' built-in 1e-4 deg
POS_STEP_AUTO = 'auto'              # POS_STEP_PIXFRAC x the finest staged pixel scale
TRACTOR_POS_STEP_DEG = 1e-4         # deg, RaDecPos.__init__ (tractor/wcs.py)
POS_STEP_PIXFRAC_DEFAULT = 0.1      # pix, used when POS_STEP is set but POS_STEP_PIXFRAC is not

PositionStep = namedtuple('PositionStep', ['step', 'band', 'pixscale'])
"""A resolved position step.

``step`` is the on-sky step as an arcsec ``Quantity``, or ``None`` for Tractor's
default. For ``'auto'``, ``band`` is the band whose pixel scale set it and
``pixscale`` that scale in arcsec/pix; both are ``None`` otherwise.
"""

_legacy_position_warned = False


def position_step_settings(conf):
    """Read and validate ``POS_STEP``, ``POS_STEP_PIXFRAC`` and ``PRIOR_POS_ON_SKY``.

    A config that sets neither ``POS_STEP`` nor ``PRIOR_POS_ON_SKY`` gets the legacy
    behaviour (Tractor's 1e-4 deg step, RA prior sigma in degrees) and a one-time
    WARNING saying so, so that existing field configs reproduce earlier runs until
    someone opts in. Anything else invalid raises; there is no silent fallback.

    Args:
        conf: Config namespace (the ``config`` module, or any object with the keys
            as attributes).

    Returns:
        dict: ``'pos_step'`` (``'auto'``, ``'tractor'`` or an angle ``Quantity``),
        ``'pixfrac'`` (float, pix), ``'prior_pos_on_sky'`` (bool) and ``'legacy'``
        (bool, True when both keys were absent).

    Raises:
        ValueError: On an unrecognised ``POS_STEP``, a non-positive or non-finite
            step or pixel fraction, or a non-boolean ``PRIOR_POS_ON_SKY``.
    """
    global _legacy_position_warned
    logger = logging.getLogger('farmer.priors')

    has_step = hasattr(conf, 'POS_STEP')
    has_sky = hasattr(conf, 'PRIOR_POS_ON_SKY')
    legacy = not (has_step or has_sky)
    if legacy and not _legacy_position_warned:
        logger.warning('Config sets neither POS_STEP nor PRIOR_POS_ON_SKY: keeping the legacy '
                       f'position step ({TRACTOR_POS_STEP_DEG} deg = '
                       f'{TRACTOR_POS_STEP_DEG * 3600:.2f}") and RA prior in degrees. '
                       'See config/config.py to opt in.')
        _legacy_position_warned = True

    pos_step = getattr(conf, 'POS_STEP', POS_STEP_TRACTOR)
    if isinstance(pos_step, str):
        pos_step = pos_step.lower()
        if pos_step not in (POS_STEP_AUTO, POS_STEP_TRACTOR):
            raise ValueError(f"POS_STEP must be 'auto', 'tractor' or an angle Quantity, got {pos_step!r}")
    elif isinstance(pos_step, u.Quantity):
        try:
            step_arcsec = pos_step.to(u.arcsec).value
        except u.UnitConversionError as exc:
            raise ValueError(f'POS_STEP must be an angle, got {pos_step!r}') from exc
        if not (np.isscalar(step_arcsec) and np.isfinite(step_arcsec) and step_arcsec > 0):
            raise ValueError(f'POS_STEP must be a single positive finite angle, got {pos_step!r}')
    else:
        raise ValueError(f"POS_STEP must be 'auto', 'tractor' or an angle Quantity, got {pos_step!r}")

    pixfrac = getattr(conf, 'POS_STEP_PIXFRAC', POS_STEP_PIXFRAC_DEFAULT)
    if isinstance(pixfrac, bool) or not isinstance(pixfrac, (int, float, np.integer, np.floating)):
        raise ValueError(f'POS_STEP_PIXFRAC must be a positive number (pixels), got {pixfrac!r}')
    pixfrac = float(pixfrac)
    if not (np.isfinite(pixfrac) and pixfrac > 0):
        raise ValueError(f'POS_STEP_PIXFRAC must be a positive number (pixels), got {pixfrac!r}')

    on_sky = getattr(conf, 'PRIOR_POS_ON_SKY', False)
    if not isinstance(on_sky, (bool, np.bool_)):
        raise ValueError(f'PRIOR_POS_ON_SKY must be True or False, got {on_sky!r}')

    return {'pos_step': pos_step, 'pixfrac': pixfrac,
            'prior_pos_on_sky': bool(on_sky), 'legacy': legacy}


def resolve_position_step(pos_step, pixfrac, pixel_scales):
    """Resolve a ``POS_STEP`` setting to an on-sky step for one fit.

    Args:
        pos_step: ``'auto'``, ``'tractor'`` or an angle ``Quantity`` (as returned by
            :func:`position_step_settings`).
        pixfrac: Step as a fraction of the finest pixel (pix); used for ``'auto'``.
        pixel_scales: Dict band -> pixel scale, as an angle ``Quantity`` (scalar or
            a per-axis array, as ``BaseImage.pixel_scales`` holds them) of the bands
            actually staged for the fit. ``'detection'`` is ignored: it is not a
            fitted band. The position is shared across bands, so the finest band
            sets the step.

    Returns:
        PositionStep: see its docstring. ``step`` is ``None`` for ``'tractor'``.

    Raises:
        ValueError: ``'auto'`` with no fitted band to resolve against.
    """
    if isinstance(pos_step, str) and pos_step.lower() == POS_STEP_TRACTOR:
        return PositionStep(None, None, None)
    if isinstance(pos_step, u.Quantity):
        return PositionStep(pos_step.to(u.arcsec), None, None)
    if not (isinstance(pos_step, str) and pos_step.lower() == POS_STEP_AUTO):
        raise ValueError(f'Unrecognised position step {pos_step!r}')

    finest, finest_band = None, None
    for band, scale in pixel_scales.items():
        if band == 'detection':
            continue
        scl = np.min(np.atleast_1d(u.Quantity(scale).to(u.arcsec).value))   # arcsec / pix
        if finest is None or scl < finest:
            finest, finest_band = scl, band
    if finest is None:
        raise ValueError("POS_STEP = 'auto' but no fitted band was staged to resolve it against")
    return PositionStep((pixfrac * finest) * u.arcsec, finest_band, finest)


def describe_position_step(settings, resolved):
    """One-line human summary of the position step and RA prior convention, for logs."""
    pos_step = settings['pos_step']
    if resolved.step is None:
        text = f'tractor ({TRACTOR_POS_STEP_DEG} deg = {TRACTOR_POS_STEP_DEG * 3.6e6:.0f} mas)'
    elif isinstance(pos_step, str):
        text = (f'auto -> {resolved.step.to(u.mas).value:.2f} mas '
                f'({settings["pixfrac"]:g} x {resolved.pixscale:.3f}"/px, band {resolved.band})')
    else:
        text = f'{resolved.step.to(u.mas).value:.2f} mas (configured)'
    legacy = ' [legacy config]' if settings['legacy'] else ''
    return f'position step: {text}; RA prior on-sky: {settings["prior_pos_on_sky"]}{legacy}'


def set_position_step(model, step):
    """Set the ``RaDecPos`` finite-difference step on ``model``.

    Mirrors Tractor's own convention: the step is an on-sky angle ``s`` applied as
    ``[s / cos(dec), s]`` in degrees of RA and Dec.

    Args:
        model: Tractor source whose position is a ``RaDecPos`` (``PointSource`` and
            every galaxy class farmer stages).
        step: On-sky angle ``Quantity``, or ``None`` to leave Tractor's 1e-4 deg.

    Returns:
        The same model, with the step set.
    """
    if step is None:
        return model
    pos = model.pos
    s = step.to(u.deg).value                        # deg, on the sky
    cosd = np.cos(np.deg2rad(pos.dec))
    # setAllStepSizes, not setStepSizes: the latter writes thawed slots only, so a
    # position frozen by PHOT_PRIORS before this call would silently keep the old step.
    pos.setAllStepSizes([s / cosd, s])
    return model


def position_step_header(settings, resolved):
    """FITS cards recording the position step and prior convention of a catalogue.

    Args:
        settings: From :func:`position_step_settings`.
        resolved: From :func:`resolve_position_step`, over the bands of the product.

    Returns:
        dict: ``POSSTEP`` (configured rule as a string), ``POSSTEPM`` (resolved step
        in mas, -1 for Tractor's default), ``POSPIXFR`` (pixel fraction, only for
        ``'auto'``) and ``PRIORSKY`` (RA prior is an on-sky angle).
    """
    pos_step = settings['pos_step']
    if isinstance(pos_step, str):
        rule = pos_step
    else:
        rule = f'{pos_step.to(u.arcsec).value:g} arcsec'
    cards = {'POSSTEP': (rule, 'position finite-difference step rule'),
             'POSSTEPM': (-1.0 if resolved.step is None else float(resolved.step.to(u.mas).value),
                          'position step on sky [mas], -1 = tractor default')}
    if rule == POS_STEP_AUTO:
        cards['POSPIXFR'] = (settings['pixfrac'], 'POS_STEP_PIXFRAC: step / finest pixel')
    cards['PRIORSKY'] = (bool(settings['prior_pos_on_sky']), 'position prior sigma is an on-sky angle')
    return cards


def get_detection_kernel(filter_kernel):
    """Load or generate a convolution kernel for source detection.

    Accepts either a filename string pointing to a kernel stored under
    ``config/conv_filters/``, or a scalar FWHM (in pixels) from which
    a Gaussian kernel is constructed.

    Args:
        filter_kernel: Either a string kernel filename (looked up in the
            ``config/conv_filters/`` directory relative to this module) or
            a scalar FWHM in pixels used to build a ``Gaussian2DKernel``.

    Returns:
        numpy.ndarray: 2-D convolution kernel array.

    Raises:
        FileExistsError: If ``filter_kernel`` is a string and the file is
            not found.
        RuntimeError: If ``filter_kernel`` is not a recognised type.
    """
    kernel_kwargs = {}
    # if string, grab from config
    if isinstance(filter_kernel, str):
        dirname = os.path.dirname(__file__)
        # use the argument, not conf.FILTER_KERNEL -- passing any other kernel name
        # to this function was silently ignored
        filename = os.path.join(dirname, '../config/conv_filters/' + filter_kernel)
        if os.path.exists(filename):
            convfilt = np.array(np.array(ascii.read(filename, data_start=1)).tolist())
        else:
            raise FileExistsError(f"Convolution file at {filename} does not exist!")
        return convfilt

    elif np.isscalar(filter_kernel):
        from astropy.convolution import Gaussian2DKernel
        # else, assume FWHM in pixels
        kernel_kwargs['x_stddev'] = filter_kernel/2.35
        kernel_kwargs['factor']=1
        convfilt = np.array(Gaussian2DKernel(**kernel_kwargs))
        return convfilt
    
    else:
        raise RuntimeError(f'Requested kernel {filter_kernel} not understood!')

def build_regions(catalog, pixel_scale, outpath='objects.reg', scale_factor=2.0):
    """Write a DS9 region file from a source catalog.

    Creates one elliptical sky region per source based on the catalog's
    semi-major axis ``a``, semi-minor axis ``b``, and position angle
    ``theta`` columns, scaled by ``scale_factor`` and converted from
    pixels to sky using ``pixel_scale``.

    Args:
        catalog: Astropy ``Table`` with columns ``ra``, ``dec``, ``a``,
            ``b``, ``theta`` (angle in radians), and ``id``.
        pixel_scale: Angular size of one pixel (``astropy.units.Quantity``
            with angular units, e.g. ``u.arcsec``).
        outpath: Output path for the ``.reg`` file.
            Defaults to ``'objects.reg'``.
        scale_factor: Multiplicative factor applied to the ellipse axes
            before writing. Defaults to 2.0.

    Returns:
        None
    """
    from regions import EllipseSkyRegion, Regions
    detcoords = SkyCoord(catalog['ra'], catalog['dec'])
    regs = []
    for coord, obj in tqdm(zip(detcoords, catalog), total=len(catalog)):
        width = scale_factor * 2 * obj['a'] * pixel_scale
        height = scale_factor * 2 * obj['b'] * pixel_scale
        angle = np.rad2deg(obj['theta']) * u.deg
        objid = str(obj['id'])
        regs.append(EllipseSkyRegion(coord, width, height, angle, meta={'text':objid}))
    bigreg = Regions(regs)
    bigreg.write(outpath, overwrite=True, format='ds9')


def prepare_psf(filename, outfilename=None, pixel_scale=None, mask_radius=None,
                clip_radius=None, norm=None, norm_radius=None,
                target_pixel_scale=None, ext=0):
    """Pre-process a PSF FITS image for use with The Farmer.

    Performs optional resampling, background subtraction, spatial clipping,
    and flux normalisation on a PSF model stored as a FITS file, then writes
    the result to disk.

    Args:
        filename: Path to the input PSF FITS file.
        outfilename: Path for the output file.  Overwrites ``filename`` in
            place when None. Defaults to None.
        pixel_scale: Angular pixel scale of the PSF image as an astropy
            ``Quantity``.  Read from the FITS header when None.
        mask_radius: Radius of the source aperture used to estimate and
            subtract a background plateau (astropy ``Quantity``).  No
            background subtraction when None.
        clip_radius: Radius at which to spatially clip the PSF
            (astropy ``Quantity``).  No clipping when None.
        norm: Target integrated flux within ``norm_radius``.  No
            renormalisation when None.
        norm_radius: Aperture radius used for flux normalisation (astropy
            ``Quantity``).  Required when ``norm`` is not None.
        target_pixel_scale: Resample the PSF to this pixel scale (astropy
            ``Quantity``) using bilinear zoom.  No resampling when None.
        ext: FITS extension index to read/write. Defaults to 0.

    Returns:
        numpy.ndarray: The processed PSF model array.
    """
    # NOTE: THESE INPUTS NEED ASTROPY UNITS!

    hdul = fits.open(filename)
    psfmodel = hdul[ext].data

    if pixel_scale is None:
        w = WCS(hdul[ext].header)
        # proj_plane_pixel_scales is a METHOD -- without the call this raised
        # TypeError, so the read-from-header path never worked
        pixel_scale = w.proj_plane_pixel_scales()[0] * u.deg
        hdul[ext].header.update(w.wcs.to_header())

    if target_pixel_scale is not None:
        from scipy.ndimage import zoom
        zoom_factor = pixel_scale / target_pixel_scale
        psfmodel = zoom(psfmodel, zoom_factor.value, order=1)
        print(f'Resampled image from {pixel_scale}/pixel to {target_pixel_scale}/pixel')

    # estimate plateau
    if mask_radius is not None:
        pw, ph = np.shape(psfmodel)
        cmask = create_circular_mask(pw, ph, radius=mask_radius / pixel_scale)
        bcmask = ~cmask.astype(bool) & (psfmodel > 0)
        back_level = np.nanpercentile(psfmodel[bcmask], q=95)
        print(f'Subtracted back level of {back_level} based on {np.sum(bcmask)} pixels outside {mask_radius}')
        psfmodel -= back_level
        psfmodel[(psfmodel < 0) | np.isnan(psfmodel)] = 1e-31

    if clip_radius is not None:
        pw, ph = np.shape(psfmodel)
        psf_rad_pix = int(clip_radius / pixel_scale)
        if psf_rad_pix%2 == 0:
            psf_rad_pix += 0.5
        print(f'Clipping PSF ({psf_rad_pix}px radius)')
        psfmodel = psfmodel[int(pw/2.-psf_rad_pix):int(pw/2+psf_rad_pix), int(ph/2.-psf_rad_pix):int(ph/2+psf_rad_pix)]
        print(f'New shape: {np.shape(psfmodel)}')
        
    if norm is not None:
        print(f'Normalizing PSF to {norm:4.4f} within {norm_radius} radius circle')
        norm_radpix = norm_radius / pixel_scale
        pw, ph = np.shape(psfmodel)
        cmask = create_circular_mask(pw, ph, radius=norm_radpix).astype(bool)
        psfmodel *= norm / np.sum(psfmodel[cmask])

    if outfilename is None:
        outfilename = filename

    hdul[ext].data = psfmodel
    # overwrite=True: the default in-place mode (outfilename is None -> filename)
    # always raised OSError because the file it was writing already existed
    hdul.writeto(outfilename, overwrite=True)
    hdul.close()
    print(f'Wrote updated PSF to {outfilename}')

    return psfmodel

def _run_group_inline(group, mode='all'):
    """Run group modelling in the calling process and return results.

    Executes the requested processing mode on an already-spawned ``Group``
    object, records wall-clock elapsed time in ``model_tracker``, logs
    completion, and returns the group's output before deleting it.

    Args:
        group: An instantiated ``Group`` object (not rejected).
        mode: Processing mode — one of ``'all'``, ``'model'``,
            ``'photometry'``, or ``'pass'``. Defaults to ``'all'``.

    Returns:
        tuple: ``(group_id, model_catalog, model_tracker)`` shallow copies.
            ``model_catalog`` is empty if the group was rejected or its fit failed.
    """
    import time

    tstart = time.time()

    status = False
    if not group.rejected:
        if mode == 'all':
            status = group.determine_models()
            if status:
                status = group.force_models()

        elif mode == 'model':
            status = group.determine_models()

        elif mode == 'photometry':
            status = group.force_models()

        elif mode == 'pass':
            status = True       # nothing to fit, so nothing can fail

    # Record group processing time in model_tracker for all sources
    elapsed = time.time() - tstart
    for source_id in group.source_ids:
        if source_id in group.model_tracker:
            # Find the final stage that was run for this source
            if len(group.model_tracker[source_id]) > 0:
                final_stage = max(group.model_tracker[source_id].keys())
                if final_stage not in group.model_tracker[source_id]:
                    group.model_tracker[source_id][final_stage] = {}
                group.model_tracker[source_id][final_stage]['group_time'] = elapsed

    # Log completion
    if status:
        group.logger.info(f'Group #{group.group_id} processing completed ({elapsed:.2f}s)')
        model_catalog = group.model_catalog.copy()
    else:
        group.logger.warning(f'Group #{group.group_id} was rejected/failed ({elapsed:.2f}s)')
        # A fit that stops part way leaves placeholders and starting values in the
        # group's catalog. Returned, they would be recorded as a successful fit.
        model_catalog = OrderedDict()

    output = group.group_id, model_catalog, group.model_tracker.copy()
    del group
    return output


def _run_group_timeout_worker(group, mode, result_queue):
    """Child-process target that runs a group and puts the result on a queue.

    Intended to be launched via ``multiprocessing.Process`` by
    :func:`run_group` so that a hard wall-clock timeout can be enforced by
    the parent.  Sends ``('ok', result)`` on success or
    ``('err', (repr(exc), traceback_str))`` on failure.

    Args:
        group: ``Group`` object to process.
        mode: Processing mode string forwarded to :func:`_run_group_inline`.
        result_queue: ``multiprocessing.Queue`` used to return the outcome.
    """
    import traceback

    try:
        result = _run_group_inline(group, mode=mode)
        result_queue.put(('ok', result))
    except Exception as exc:
        result_queue.put(('err', (repr(exc), traceback.format_exc())))


def run_group(group, mode='all'):
    """Process an already-spawned group object with an optional hard timeout.

    When ``conf.GROUP_TIMEOUT`` is None, runs the group inline in the
    calling process via :func:`_run_group_inline`.  Otherwise spawns a
    child process via :func:`_run_group_timeout_worker` and waits up to
    ``conf.GROUP_TIMEOUT`` seconds; if the child does not respond in time
    it is terminated and the group is marked as rejected.

    On any unhandled exception, if ``conf.IGNORE_FAILURES`` is True the group
    is rejected and processing continues; otherwise the exception is re-raised.

    Args:
        group: An instantiated ``Group`` object to process.
        mode: Processing mode — one of ``'all'``, ``'model'``,
            ``'photometry'``, or ``'pass'``. Defaults to ``'all'``.

    Returns:
        tuple: ``(group_id, model_catalog, model_tracker)`` shallow copies.
            ``model_catalog`` is empty if the group was rejected, failed or timed out.

    Raises:
        RuntimeError: If the worker process fails or times out and
            ``conf.IGNORE_FAILURES`` is False.
    """
    import time
    import queue as queue_mod
    import traceback
    import config as conf

    tstart = time.time()

    timeout = conf.GROUP_TIMEOUT

    def _reject_and_return(reason, elapsed=None):
        """Mark the group as rejected, log the reason, and return a null result tuple."""
        if elapsed is None:
            elapsed = time.time() - tstart
        try:
            group.logger.error(reason)
        except Exception:
            pass
        try:
            group.rejected = True
        except Exception:
            pass
        try:
            for source_id in group.source_ids:
                if source_id in group.model_tracker and len(group.model_tracker[source_id]) > 0:
                    final_stage = max(group.model_tracker[source_id].keys())
                    if final_stage not in group.model_tracker[source_id]:
                        group.model_tracker[source_id][final_stage] = {}
                    group.model_tracker[source_id][final_stage]['group_time'] = elapsed
        except Exception:
            pass
        try:
            group.logger.warning(f'Group #{group.group_id} was rejected/failed ({elapsed:.2f}s)')
        except Exception:
            pass

        group_id = getattr(group, 'group_id', None)
        model_tracker = getattr(group, 'model_tracker', {})
        try:
            model_tracker = model_tracker.copy()
        except Exception:
            model_tracker = {}
        # No models: whatever the group holds predates this fit or is half finished.
        return group_id, OrderedDict(), model_tracker

    if timeout is None:
        try:
            return _run_group_inline(group, mode=mode)
        except Exception as exc:
            if conf.IGNORE_FAILURES:
                msg = f'Group #{group.group_id} inline worker failed: {repr(exc)}\n{traceback.format_exc()}'
                return _reject_and_return(msg)
            raise

    import multiprocessing as mp

    proc = None
    try:
        # 'forkserver' forks the timeout child from a small pristine server rather
        # than from the caller. The caller here is a pool worker already holding a
        # multi-GB brick, and the child only needs the pickled Group, so forking from
        # it copies ~1.7 GB for nothing. See the preload/probe block in
        # farmer/__init__.py, which brings the server up while the process is still
        # small -- without it the server is spawned lazily inside a loaded worker and
        # the saving is lost.
        try:
            ctx = mp.get_context('forkserver')
        except (ValueError, AttributeError):
            try:
                ctx = mp.get_context('fork')
            except (ValueError, AttributeError):
                ctx = mp.get_context()

        result_queue = ctx.Queue(maxsize=1)
        proc = ctx.Process(target=_run_group_timeout_worker, args=(group, mode, result_queue))
        try:
            proc.start()
        except (ChildProcessError, OSError) as exc:
            # A pathos pool worker is FORKED from the parent, so it inherits the
            # parent's multiprocessing.forkserver module state -- including the
            # server's pid. forkserver.ensure_running() then calls os.waitpid() on
            # that pid, which is the worker's SIBLING, not its child: ChildProcessError.
            # Fall back to 'fork' for this call. Only the parent gets the forkserver
            # memory win; a worker forking a child is no worse than before.
            logging.getLogger('farmer.run_group').debug(
                f'forkserver unavailable in this process ({exc!r}); falling back to fork')
            ctx = mp.get_context('fork')
            result_queue = ctx.Queue(maxsize=1)
            proc = ctx.Process(target=_run_group_timeout_worker, args=(group, mode, result_queue))
            proc.start()

        try:
            state, payload = result_queue.get(timeout=float(timeout))
        except queue_mod.Empty:
            if not proc.is_alive():
                msg = (
                    f'Group #{group.group_id} worker exited unexpectedly '
                    f'(exitcode={proc.exitcode}) without returning a result'
                )
                if conf.IGNORE_FAILURES:
                    return _reject_and_return(msg)
                raise RuntimeError(msg)

            proc.terminate()
            proc.join(timeout=5)
            if proc.is_alive() and hasattr(proc, 'kill'):
                proc.kill()
                proc.join(timeout=5)

            msg = f"Group #{group.group_id} timed out after {timeout}s; subprocess terminated"
            return _reject_and_return(msg)

        proc.join(timeout=5)

        if state == 'ok':
            return payload

        error_repr, tb = payload
        if conf.IGNORE_FAILURES:
            msg = f'Group #{group.group_id} worker failed: {error_repr}\n{tb}'
            return _reject_and_return(msg)
        raise RuntimeError(f'Group #{group.group_id} worker failed: {error_repr}\n{tb}')

    except Exception as exc:
        if conf.IGNORE_FAILURES:
            msg = f'Group #{group.group_id} run_group failed unexpectedly: {repr(exc)}\n{traceback.format_exc()}'
            return _reject_and_return(msg)
        raise

    finally:
        if proc is not None and proc.is_alive():
            proc.terminate()
            proc.join(timeout=2)
            if proc.is_alive() and hasattr(proc, 'kill'):
                proc.kill()
                proc.join(timeout=2)
