import os
import astropy.units as u

# General Controls
CONSOLE_LOGGING_LEVEL = 'DEBUG'																# VERBOSE console level ('INFO', 'INFO', 'WARNING', 'ERROR', 'CRITICAL')
LOGFILE_LOGGING_LEVEL = None																	# VERBOSE logfile level (same options, but can also be None)
PLOT = 0																	# Plot level (0 to 3)
NCPUS = 0															# Number of threads to run on (0 is serial)
OVERWRITE = True																				# Overwrite existing files without warning?
OUTPUT = True
AUTOLOAD = True

# Directory Structure
# Set FARMER_DATA to point at your data tree, or edit the fallback below. The
# fallback is a machine-specific absolute path, so anyone else must either export
# FARMER_DATA or edit this line (which leaves their working tree permanently dirty).
PATH_DATA = os.environ.get('FARMER_DATA', '/Users/jweaver/Projects/Software/the_farmer/data/')
PATH_BRICKS = os.path.join(PATH_DATA, 'interim/bricks')
PATH_FIGURES = os.path.join(PATH_DATA, 'output/figures')
PATH_PSFMODELS = os.path.join(PATH_DATA, 'interim/psfmodels')
PATH_CATALOGS = os.path.join(PATH_DATA, 'output/catalogs')
PATH_ANCILLARY = os.path.join(PATH_DATA, 'output/ancillary')
PATH_LOGS = os.path.join(PATH_DATA, 'interim/logs')

# Image Configuration
BANDS = {}
# 'weight_type' declares what the weight map actually contains: 'invvar' (default),
# 'sigma', or 'variance'. Everything downstream assumes inverse variance, so getting
# this wrong rescales every uncertainty in the catalog with no other symptom.
BANDS['hsc_i'] = {
    'science': os.path.join(PATH_DATA, 'external/COSMOS_Cgalsim_hsc_i_22626PS.fits'),
    'weight': os.path.join(PATH_DATA, 'external/COSMOS_Cgalsim_hsc_i_noise_WEIGHT.fits'),
    'weight_type': 'invvar',
    'psfmodel': os.path.join(PATH_PSFMODELS, 'hsc_i.fits'), # can either be a PSF file, or a table of ra/dec/psf_path
    'subtract_background': True, 
    'backtype': 'flat',
    'backregion': 'mosaic',
    'name': r'HSC $i$',
    'zeropoint': 31.4,
}
BANDS['hsc_z'] = {
    'science': os.path.join(PATH_DATA, 'external/COSMOS_Cgalsim_hsc_z_22626PS.fits'),
    'weight': os.path.join(PATH_DATA, 'external/COSMOS_Cgalsim_hsc_z_noise_WEIGHT.fits'),
    'psfmodel': os.path.join(PATH_PSFMODELS, 'hsc_z.fits'),
    'subtract_background': True, 
    'backtype': 'flat',
    'backregion': 'mosaic',
    'name': r'HSC $z$',
    'zeropoint': 31.4,
}
BANDS['uvista_ks'] = {
    'science': os.path.join(PATH_DATA, 'external/COSMOS_Cgalsim_uvista_ks_22626PS.fits'),
    'weight': os.path.join(PATH_DATA, 'external/COSMOS_Cgalsim_uvista_ks_noise_WEIGHT.fits'),
    'psfmodel': os.path.join(PATH_PSFMODELS, 'uvista_ks.fits'),
    'subtract_background': True, 
    'backtype': 'flat',
    'backregion': 'mosaic',
    'name': r'UVISTA $K_s$',
    'zeropoint': 31.4,
}
BANDS['irac_ch1'] = {
    'science': os.path.join(PATH_DATA, 'external/COSMOS_Cgalsim_irac_ch1.fits'),
    'weight': os.path.join(PATH_DATA, 'external/COSMOS_Cgalsim_irac_ch1_noise.fits'),
    'psfmodel': os.path.join(PATH_PSFMODELS, 'irac_ch1.fits'),
    'backtype': 'flat',
    'backregion': 'mosaic',
    'subtract_background': True, 
    'name': 'IRAC ch1',
    'zeropoint': 23.94,
}

# Source Detection
DETECTION = {
    'science': os.path.join(PATH_DATA, 'external/COSMOS_Cgalsim_izKs_CHIMEAN.fits'),
    'backtype': 'flat',
    'backregion': 'mosaic',
    'subtract_background': True, 
}
USE_DETECTION_WEIGHT = False   # uses the weight -- thresh is then relative!
USE_DETECTION_MASK = False     # applies mask before detection
APPLY_DETECTION_MASK = False    # applies mask after detection: flags sources, which are then not fitted
BACK_BW = 32																					# Background mesh box width
BACK_BH = 32																					# Background mesh box height
BACK_FW = 2																					# Background filter box width
BACK_FH = 2																					# Background filter box height
THRESH = 1.5																					# If weight is used, this is a relative threshold in sigma. If not, then absolute.
MINAREA = 5
CLEAN = False
CLEAN_PARAM = 1.0																				# Minumum contiguous area above threshold required for detection
FILTER_KERNEL = 'gauss_2.0_5x5.conv'															# Detection convolution kernel
FILTER_TYPE = 'matched' 																		# Detection convolution kernel type
DEBLEND_NTHRESH = 2**8																		# Debelnding n-threshold
DEBLEND_CONT = 1E-10																		# Deblending continuous threshold
PIXSTACK_SIZE = 1000000	

# Bricks
N_BRICKS = (2, 4) # Number of bricks along x, y
BRICK_BUFFER = 0.1 * u.arcmin

# Background Subtraction for Photometry
SUBTRACT_BW = 64																				# Background mesh box width
SUBTRACT_BH = 64																				# Background mesh box height
SUBTRACT_FW = 3																					# Background filter box width
SUBTRACT_FH = 3	

# Source Groups
GROUP_BUFFER = 2 * u.arcsec
DILATION_RADIUS = 0.2 * u.arcsec
GROUP_SIZE_LIMIT = 5
FORCE_SIMPLE_MAPPING = False

# Modeling and the Decision Tree
MODEL_BANDS = ['hsc_i', 'hsc_z', 'uvista_ks']
SUFFICIENT_THRESH = 1
SIMPLEGALAXY_PENALTY = 0.1
SIMPLEGALAXY_REFF = 0.45  # Fixed effective radius of the SimpleGalaxy model, arcsec.
                          # 0.45" is the Legacy Survey SIMP value, tuned for ~1.2"
                          # ground-based seeing. For space-based data it is too large:
                          # for Euclid NISP (PSF FWHM 0.32-0.45") it exceeds the
                          # resolution limit in most bands, and 82% of fitted ExpGalaxy
                          # radii are smaller (CDFS median 0.296"). Use 0.25-0.30" for
                          # NISP, and set it per field. Read once at import, so it is a
                          # per-run setting. Interacts with SIMPLEGALAXY_PENALTY and
                          # SUFFICIENT_THRESH -- shrinking it makes SimpleGalaxy more
                          # PSF-like, so sources migrate in BOTH directions through the
                          # decision tree. Check the model mix and total_rchisq on one
                          # brick before adopting a new value.
EXP_DEV_SIMILAR_THRESH = 0.1
RENORM_PSF = None       # Rescale every PSF stamp to this total flux (None = leave as-is).
                        # Setting it to 1.0 folds whatever PSF flux lies OUTSIDE the stamp
                        # into the fitted fluxes as an implicit aperture correction; the
                        # factor is logged once per band and stored in
                        # BaseImage.psf_aperture_correction. Leave it None if prepare_psf
                        # already normalised your stamps. For PsfEx (.psf) models the total
                        # is the one rendered on the image grid (stamp sum x PSF_SAMP^2).

# Engine
MAX_STEPS = 50
DAMPING = 1e-1            # Levenberg-Marquardt damping, passed to the solver as `damp`.
DLNP_CRIT = 1e-3
GROUP_TIMEOUT = None  # Maximum time per group in seconds (None for no limit)
IGNORE_FAILURES = True
USE_CERES = False

# Priors and parameters
# Use 'none' for no prior and 'freeze' for frozen parameter
MODEL_PRIORS = { 'pos':  0.1 * u.arcsec,
                'reff': 'none',
                'shape': 'none',
                'fracDev': 'none',
}
# Production best practice: freeze EVERYTHING but fluxes during forced photometry.
# 'pos' is one parameter per source, fit JOINTLY across all requested bands -- so a
# thawed position means a single photometry-stage recentering decoupled from the
# model-stage solution, not per-band positions. That is worth having only when a
# band carries a known astrometric offset against the detection frame; otherwise
# freeze. With every non-flux parameter frozen the fit is a linear solve in the
# fluxes (which is what makes large re-grouped photometry runs cheap), and the
# band-prefixed phot-stage position columns are no longer produced, since nothing
# moved. NOTE bricks PIN these priors at build time (Brick.__init__ stores them,
# and they round-trip through HDF5) -- changing this line affects newly built
# bricks only; set brick.phot_priors explicitly to override an existing brick.
PHOT_PRIORS = { 'pos':   'freeze',
                'reff': 'freeze',
                'shape': 'freeze',
                'fracDev': 'freeze'
}
# Finite-difference step for source positions. PixelizedPSF has no analytic position
# derivatives, so Tractor differences the model; its built-in step is 1e-4 deg = 0.36",
# wider than a space-based PSF core, and position fits barely move. Applied to every
# model farmer stages, in both modelling and photometry.
#   'auto'          -> POS_STEP_PIXFRAC x the FINEST pixel scale among the bands staged
#                      for the fit (the position is shared across bands)
#   a Quantity      -> that on-sky step for every source (e.g. 0.005 * u.arcsec)
#   'tractor'       -> leave Tractor's 1e-4 deg (legacy behaviour)
# A config that sets neither POS_STEP nor PRIOR_POS_ON_SKY keeps the legacy behaviour
# ('tractor', False) and logs a warning once. The choice is logged once per brick and
# recorded in the catalogue header (POSSTEP, POSSTEPM, POSPIXFR, PRIORSKY).
POS_STEP = 'auto'
POS_STEP_PIXFRAC = 0.1

# Position priors are on-sky angles: sigma_ra (deg) = sigma / cos(dec). False
# reproduces the pre-fix behaviour (sigma in deg on both axes, i.e. a cos(dec)-tighter
# RA prior on the sky: 0.41x at dec 66).
PRIOR_POS_ON_SKY = True

# Aperture Photometry
# Master switch. When False none of the settings below are read and no aperture
# columns are written. Apertures are measured on the same pixels Tractor fits
# (background handled by each band's 'subtract_background' property), so an
# aperture flux and a model flux for the same source are directly comparable.
DO_APERTURE_PHOT = False
# Fixed circular apertures, given as DIAMETERS on the sky.
APER_DIAMETERS = [1.0, 2.0] * u.arcsec
# Circular apertures scaled to each band's PSF: diameter = factor * PSF FWHM.
APER_PSF_FACTORS = [2.0,]
# Circular apertures scaled to each source's fitted size: diameter = factor * reff.
# Sources with no fitted size (a PointSource, or a source that was never fit)
# get NaN in these columns rather than a fallback radius.
APER_REFF_FACTORS = [2.0,]
# Image types to measure. Science only by default: models and residuals work, but
# each one costs a full extra pass per band and another block of columns.
APER_IMGTYPES = ['science',]
# sep sub-pixel sampling of the aperture edge. 0 uses the exact overlap area.
APER_SUBPIX = 5
# Each aperture writes 9 columns per band (flux, flux_err, flux_ujy, flux_ujy_err,
# mag, mag_err, diam, apcorr, flag), so the four defaults above cost 36 columns
# per band. apcorr is the multiplicative POINT-SOURCE aperture correction from
# the band's PSF curve of growth (total = flux * apcorr for an unresolved
# source); it is provided, never applied. Trim these lists on wide multi-band
# catalogs -- column count, not row count, is what makes a catalog expensive.

# Ancillary Maps: Models, Chi, Residuals, Effective Areas
RESIDUAL_BA_MIN = 0.01
RESIDUAL_REFF_MAX = 5*u.arcsec
RESIDUAL_SHOW_NEGATIVE = False