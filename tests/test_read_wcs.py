"""read_wcs must give Tractor the same WCS however the header stores the pixel scale.

It used to copy the PC matrix and drop CDELT, i.e. 1 deg/pix for CDELT-style headers.
Run with ``python -m pytest tests/test_read_wcs.py``.
"""
import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from tractor import RaDecPos

from test_position_step import utils        # farmer/utils.py, loaded without a config

S = 0.039 / 3600                                # deg / pix
C, N = np.cos(np.deg2rad(30)), np.sin(np.deg2rad(30))     # 30 deg rotation

HEADERS = {
    'cdelt': dict(CDELT1=-S, CDELT2=S),
    'cdelt_pc_rotated': dict(CDELT1=-S, CDELT2=S, PC1_1=C, PC1_2=-N, PC2_1=N, PC2_2=C),
    'cd': dict(CD1_1=-S, CD1_2=0., CD2_1=0., CD2_2=S),
    'cd_rotated': dict(CD1_1=-S * C, CD1_2=S * N, CD2_1=S * N, CD2_2=S * C),
    'pc_unit_cdelt': dict(CDELT1=1., CDELT2=1., PC1_1=-S, PC2_2=S),
}


@pytest.mark.parametrize('name', HEADERS)
@pytest.mark.parametrize('scl', [1, 4])
def test_read_wcs_matches_astropy(name, scl):
    wcs = WCS(fits.Header(dict(
        NAXIS=2, NAXIS1=1600, NAXIS2=1600, CTYPE1='RA---TAN', CTYPE2='DEC--TAN',
        CRVAL1=10., CRVAL2=-44., CRPIX1=800.5, CRPIX2=800.5, **HEADERS[name])))
    x, y = 1200., 300.                          # 0-based pix
    ra, dec = wcs.all_pix2world(x, y, 0)        # deg
    got = utils.read_wcs(wcs, scl).positionToPixel(RaDecPos(float(ra), float(dec)))
    # 1-based pixel coordinates scale with scl
    np.testing.assert_allclose(got, [(x + 1) * scl - 1, (y + 1) * scl - 1], atol=1e-3)
