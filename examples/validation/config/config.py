"""Farmer configuration for the simulated validation field (see ../README.md)."""
import os
import astropy.units as u

# General
CONSOLE_LOGGING_LEVEL = 'WARNING'
LOGFILE_LOGGING_LEVEL = None
PLOT = 0
NCPUS = 4                   # 0 runs serially, which is easier to debug
OVERWRITE = True
OUTPUT = True
AUTOLOAD = True

# Paths
PATH_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
PATH_BRICKS = os.path.join(PATH_DATA, 'interim/bricks')
PATH_PSFMODELS = os.path.join(PATH_DATA, 'interim/psfmodels')
PATH_LOGS = os.path.join(PATH_DATA, 'interim/logs')
PATH_FIGURES = os.path.join(PATH_DATA, 'output/figures')
PATH_CATALOGS = os.path.join(PATH_DATA, 'output/catalogs')
PATH_ANCILLARY = os.path.join(PATH_DATA, 'output/ancillary')

# Images: uJy/pix with inverse-variance weights and no sky
BANDS = {}
for _band in ('Y106', 'J129', 'H158'):
    BANDS[_band] = {
        'science': os.path.join(PATH_DATA, f'external/{_band}_sci.fits'),
        'weight': os.path.join(PATH_DATA, f'external/{_band}_wht.fits'),
        'weight_type': 'invvar',
        'psfmodel': os.path.join(PATH_PSFMODELS, f'{_band}.fits'),
        'subtract_background': False,
        'backtype': 'flat',
        'backregion': 'mosaic',
        'zeropoint': 23.9,
    }
DETECTION = {
    'science': os.path.join(PATH_DATA, 'external/detection.fits'),
    'subtract_background': False,
    'backtype': 'flat',
    'backregion': 'mosaic',
}

# Detection. The detection image has unit pixel noise, which the kernel below smooths
# to 0.11, so THRESH = 0.45 is about 4 sigma on the filtered image.
USE_DETECTION_WEIGHT = False
USE_DETECTION_MASK = False
APPLY_DETECTION_MASK = False
BACK_BW = BACK_BH = 128         # pix
BACK_FW = BACK_FH = 3
THRESH = 0.45
MINAREA = 10                    # pix
CLEAN = True
CLEAN_PARAM = 1.0
FILTER_KERNEL = 6.0             # pix, Gaussian FWHM, close to the PSF
FILTER_TYPE = 'matched'
DEBLEND_NTHRESH = 32
DEBLEND_CONT = 1e-3
PIXSTACK_SIZE = 1000000

# Two bricks, so the seam between bricks is tested too
N_BRICKS = (2, 1)
BRICK_BUFFER = 0.1 * u.arcmin
SUBTRACT_BW = SUBTRACT_BH = 128     # pix
SUBTRACT_FW = SUBTRACT_FH = 3

# Grouping
GROUP_BUFFER = 2 * u.arcsec
DILATION_RADIUS = 0.2 * u.arcsec
GROUP_SIZE_LIMIT = 10
FORCE_SIMPLE_MAPPING = False

# Decision tree
MODEL_BANDS = ['Y106', 'J129', 'H158']
SUFFICIENT_THRESH = 1.0
SIMPLEGALAXY_PENALTY = 0.1
SIMPLEGALAXY_REFF = 0.15        # arcsec; the 0.45 default suits ground-based seeing
EXP_DEV_SIMILAR_THRESH = 0.1
RENORM_PSF = None

# Engine
MAX_STEPS = 50
DAMPING = 1e-1
DLNP_CRIT = 1e-3
GROUP_TIMEOUT = None
IGNORE_FAILURES = True
USE_CERES = False

# Priors
MODEL_PRIORS = {'pos': 0.1 * u.arcsec, 'reff': 'none', 'shape': 'none', 'fracDev': 'none'}
PHOT_PRIORS = {'pos': 'freeze', 'reff': 'freeze', 'shape': 'freeze', 'fracDev': 'freeze'}
POS_STEP = 'auto'
POS_STEP_PIXFRAC = 0.1
PRIOR_POS_ON_SKY = True

# Aperture photometry is off
DO_APERTURE_PHOT = False
APER_DIAMETERS = [1.0, 2.0] * u.arcsec
APER_PSF_FACTORS = [2.0]
APER_REFF_FACTORS = [2.0]
APER_IMGTYPES = ['science']
APER_SUBPIX = 5

RESIDUAL_BA_MIN = 0.01
RESIDUAL_REFF_MAX = 5 * u.arcsec
RESIDUAL_SHOW_NEGATIVE = False
