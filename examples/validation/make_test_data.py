"""Simulate a small three-band field with known truth, for validating The Farmer.

Rendered with GalSim, not Tractor, so Farmer is not tested against its own
renderer. Writes to data/ next to this script:

    external/{band}_sci.fits, {band}_wht.fits   uJy/pix, inverse variance
    external/detection.fits                     S/N stack of the three bands
    interim/psfmodels/{band}.fits               PSF stamps, unit sum
    truth.fits                                  input catalogue

The pixel scale and the Gaussian PSFs follow the OpenUniverse 2024 Roman coadds
(0.039 arcsec/pix, sigma = 0.093-0.112, taken to be arcsec; arXiv:2501.05632). The noise is
white, which real coadds do not have.

    pip install galsim
    python make_test_data.py
"""
import os

import astropy.units as u
import galsim
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')

SEED = 2024
NPIX = 1600                 # pix, per side
PIXSCALE = 0.039            # arcsec / pix
RA0, DEC0 = 10.0, -44.0     # deg; off the equator so that cos(dec) matters
ZEROPOINT = 23.9            # AB; images are in uJy
EDGE = 60                   # pix, no sources closer than this to the border

PSF_SIGMA = {'Y106': 0.093, 'J129': 0.098, 'H158': 0.104}    # arcsec
DEPTH = {'Y106': 26.5, 'J129': 26.5, 'H158': 26.5}           # AB, 5 sigma, point source

NSOURCES = {'PointSource': 60, 'ExpGalaxy': 90, 'DevGalaxy': 50, 'CompositeGalaxy': 30}
MAG_RANGE = (20.0, 26.0)    # AB, H158


def make_wcs():
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.crval = [RA0, DEC0]                               # deg
    wcs.wcs.crpix = [NPIX / 2 + 0.5, NPIX / 2 + 0.5]          # pix, 1-based
    # Scale in the matrix, not CDELT, which Farmer ignored before December 2026
    wcs.wcs.cd = np.diag([-PIXSCALE, PIXSCALE]) / 3600        # deg / pix
    return wcs


def make_truth(rng, wcs):
    kind = np.concatenate([[k] * n for k, n in NSOURCES.items()])
    n = len(kind)
    tab = Table()
    tab['id'] = np.arange(1, n + 1)
    tab['type'] = kind
    tab['x'] = rng.uniform(EDGE, NPIX - EDGE, n)              # pix, 0-based
    tab['y'] = rng.uniform(EDGE, NPIX - EDGE, n)
    sky = wcs.pixel_to_world(tab['x'], tab['y'])
    tab['ra'], tab['dec'] = sky.ra.deg * u.deg, sky.dec.deg * u.deg

    # counts rising as 10^(0.25 mag)
    lo, hi = (10 ** (0.25 * m) for m in MAG_RANGE)
    h = np.log10(rng.uniform(lo, hi, n)) / 0.25
    mags = {'H158': h,
            'J129': h + rng.uniform(0.0, 0.5, n),
            'Y106': h + rng.uniform(0.1, 1.0, n)}
    for band in PSF_SIGMA:
        tab[f'{band}_mag'] = mags[band] * u.mag
        tab[f'{band}_flux_ujy'] = 10 ** (-0.4 * (mags[band] - ZEROPOINT)) * u.uJy

    # reff is the half-light radius along the MAJOR axis, as Tractor defines it
    gal = kind != 'PointSource'
    comp = kind == 'CompositeGalaxy'
    reff = np.clip(0.35 * 10 ** (-0.1 * (h - 23)) * 10 ** rng.normal(0, 0.15, n), 0.12, 1.0)
    tab['reff'] = np.where(gal, reff, np.nan) * u.arcsec      # disk scale for composites
    tab['ba'] = np.where(gal, rng.uniform(0.3, 1.0, n), np.nan)
    tab['pa'] = np.where(gal, rng.uniform(0, 180, n), np.nan) * u.deg     # East of North
    tab['fracdev'] = np.where(comp, rng.uniform(0.3, 0.7, n), np.nan)
    tab['reff_dev'] = np.where(comp, 0.5 * reff, np.nan) * u.arcsec

    coord = SkyCoord(tab['ra'], tab['dec'])
    _, sep, _ = coord.match_to_catalog_sky(coord, nthneighbor=2)
    tab['nearest'] = sep.to(u.arcsec)
    return tab


def profile(row):
    """Unit-flux GalSim profile for one truth row."""
    if row['type'] == 'PointSource':
        return None

    def ellipse(prof, reff):
        # shear() preserves area, so start from the circularised radius.
        # GalSim angles run from +x; with East to the left, PA = angle - 90 deg.
        shear = galsim.Shear(q=row['ba'], beta=(row['pa'] + 90) * galsim.degrees)
        return prof(half_light_radius=reff * np.sqrt(row['ba'])).shear(shear)

    if row['type'] == 'ExpGalaxy':
        return ellipse(galsim.Exponential, row['reff'])
    if row['type'] == 'DevGalaxy':
        return ellipse(galsim.DeVaucouleurs, row['reff'])
    return ((1 - row['fracdev']) * ellipse(galsim.Exponential, row['reff'])
            + row['fracdev'] * ellipse(galsim.DeVaucouleurs, row['reff_dev']))


def main():
    rng = np.random.default_rng(SEED)
    wcs = make_wcs()
    truth = make_truth(rng, wcs)
    for sub in ('external', 'interim/psfmodels'):
        os.makedirs(os.path.join(DATA, sub), exist_ok=True)

    profiles = [profile(row) for row in truth]
    snsum, wsum = 0.0, 0.0
    for band, sigma in PSF_SIGMA.items():
        psf = galsim.Gaussian(sigma=sigma)
        # The Gaussian is the EFFECTIVE PSF (pixel included), hence no_pixel throughout
        image = galsim.ImageD(NPIX, NPIX, scale=PIXSCALE, xmin=0, ymin=0)
        for row, prof in zip(truth, profiles):
            obj = psf if prof is None else galsim.Convolve(prof, psf)
            # a generous stamp: de Vaucouleurs wings are broad
            size = 101 if prof is None else 1001                              # pix
            stamp = obj.withFlux(row[f'{band}_flux_ujy']).drawImage(
                nx=size, ny=size, scale=PIXSCALE, method='no_pixel', dtype=float,
                center=galsim.PositionD(row['x'], row['y']))
            overlap = stamp.bounds & image.bounds
            image[overlap] += stamp[overlap]

        # sigma_flux^2 = sigma_pix^2 * 4 pi s^2 for a Gaussian PSF of width s pix
        flux5 = 10 ** (-0.4 * (DEPTH[band] - ZEROPOINT))                      # uJy
        sigma_pix = flux5 / 5 / np.sqrt(4 * np.pi) / (sigma / PIXSCALE)       # uJy / pix
        sci = image.array + rng.normal(0, sigma_pix, (NPIX, NPIX))
        wht = np.full((NPIX, NPIX), sigma_pix ** -2)                          # (uJy/pix)^-2

        header = wcs.to_header()
        header['BUNIT'], header['MAGZERO'] = 'uJy', ZEROPOINT
        path = os.path.join(DATA, 'external', band)
        fits.writeto(f'{path}_sci.fits', sci.astype('f4'), header, overwrite=True)
        fits.writeto(f'{path}_wht.fits', wht.astype('f4'), wcs.to_header(), overwrite=True)

        stamp = psf.drawImage(nx=51, ny=51, scale=PIXSCALE, method='no_pixel', dtype=float).array
        fits.writeto(os.path.join(DATA, 'interim/psfmodels', f'{band}.fits'),
                     (stamp / stamp.sum()).astype('f4'), overwrite=True)

        snsum = snsum + sci * wht
        wsum = wsum + wht
        print(f'{band}: noise {sigma_pix:.3e} uJy/pix, PSF sigma {sigma} arcsec')

    detection = snsum / np.sqrt(wsum)         # unit-variance S/N image
    fits.writeto(os.path.join(DATA, 'external/detection.fits'),
                 detection.astype('f4'), wcs.to_header(), overwrite=True)
    truth.meta['SEED'] = SEED
    truth.write(os.path.join(DATA, 'truth.fits'), overwrite=True)
    print(f'{len(truth)} sources written to {DATA}')


if __name__ == '__main__':
    main()
