"""Compare a measured catalogue with the truth of the simulated field.

    python check_catalog.py                        # Farmer output in data/output/catalogs
    python check_catalog.py sepp.fits --ra world_centroid_alpha --dec world_centroid_delta \\
        --flux '{band}_flux' --err '{band}_flux_err'     # any other catalogue, in uJy

Fluxes must be total fluxes in uJy. Types, sizes and shapes are compared only if the
catalogue has Farmer's columns for them.
"""
import argparse
import glob
import os

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table, vstack

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
BANDS = ('Y106', 'J129', 'H158')
TYPES = ('PointSource', 'ExpGalaxy', 'DevGalaxy', 'CompositeGalaxy')
BRIGHT = 24.5       # AB, H158; "bright" sample for types, sizes and positions


def column(tab, name):
    """Column as a plain float array, with masked entries as NaN."""
    return np.ma.filled(np.ma.asarray(tab[name], dtype=float), np.nan)


def robust(x):
    """Median and half the 16-84 percentile range."""
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan, np.nan
    lo, mid, hi = np.percentile(x, [16, 50, 84])
    return mid, (hi - lo) / 2


def farmer_catalogs(data=DATA):
    """Farmer's per-brick photometry catalogues."""
    files = sorted(glob.glob(os.path.join(data, 'output/catalogs/B[0-9]*.cat')))
    return [f for f in files if not f.endswith(('_models.cat', '_apertures.cat'))]


def load_matched(files, truth_path, ra='ra', dec='dec', radius=0.2):
    """Read and stack catalogues, and match them to the truth.

    Matches are mutual nearest neighbours within radius (arcsec). Returns the full
    truth and catalogue, a mask of the matched truth rows, and the matched rows of
    each table in the same order.
    """
    fmt = {'format': 'fits'} if files[0].endswith('.cat') else {}
    cat = vstack([Table.read(f, **fmt) for f in files], metadata_conflicts='silent')
    truth = Table.read(truth_path)
    tpos = SkyCoord(column(truth, 'ra'), column(truth, 'dec'), unit='deg')
    cat = cat[np.isfinite(column(cat, ra)) & np.isfinite(column(cat, dec))]
    cpos = SkyCoord(column(cat, ra), column(cat, dec), unit='deg')
    t2c, sep, _ = tpos.match_to_catalog_sky(cpos)
    c2t, _, _ = cpos.match_to_catalog_sky(tpos)
    good = (sep < radius * u.arcsec) & (c2t[t2c] == np.arange(len(truth)))
    return truth, cat, good, truth[good], cat[t2c[good]]


def offsets(t, c, ra='ra', dec='dec'):
    """Measured minus true position on the sky, East and North, in mas."""
    tpos = SkyCoord(column(t, 'ra'), column(t, 'dec'), unit='deg')
    dra, ddec = tpos.spherical_offsets_to(SkyCoord(column(c, ra), column(c, dec), unit='deg'))
    return dra.to_value(u.mas), ddec.to_value(u.mas)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('catalog', nargs='*', help='catalogue file(s); default: Farmer bricks')
    p.add_argument('--truth', default=os.path.join(DATA, 'truth.fits'))
    p.add_argument('--ra', default='ra', help='RA column, deg')
    p.add_argument('--dec', default='dec', help='Dec column, deg')
    p.add_argument('--flux', default='{band}_flux_ujy', help='flux column pattern, uJy')
    p.add_argument('--err', default='{band}_flux_ujy_err', help='flux uncertainty pattern, uJy')
    p.add_argument('--radius', type=float, default=0.2, help='match radius, arcsec')
    args = p.parse_args()

    files = args.catalog or farmer_catalogs()
    if not files:
        p.error('no catalogue found; run run_farmer.py first or name a file')
    truth, cat, good, t, c = load_matched(files, args.truth, args.ra, args.dec, args.radius)
    kind = np.asarray(t['type']).astype(str)
    mag = column(t, 'H158_mag')

    print(f'{len(files)} file(s), {len(cat)} sources; {len(truth)} true sources\n')
    print('Completeness (H158 mag)')
    allmag = column(truth, 'H158_mag')
    for lo in range(20, 26):
        sel = (allmag >= lo) & (allmag < lo + 1)
        print(f'  {lo}-{lo + 1}: {np.sum(sel & good):3d} / {np.sum(sel):3d}')
    print(f'Unmatched catalogue entries: {len(cat) - good.sum()}')

    print('\nFlux: median and half 16-84 range of (measured - true) / true, in per cent,')
    print('and the same for (measured - true) / uncertainty (ideal: 0 and 1)')
    print(f'  {"band":5} {"type":16} {"sample":10} {"n":>4} {"bias%":>7} {"scat%":>7} {"pull":>6} {"width":>6}')
    for band in BANDS:
        true = column(t, f'{band}_flux_ujy')
        flux = column(c, args.flux.format(band=band))
        err = column(c, args.err.format(band=band))
        frac, pull = 100 * (flux - true) / true, (flux - true) / err
        for name in TYPES:
            for label, sel in (('bright', mag < BRIGHT), ('faint', mag >= BRIGHT)):
                sel = sel & (kind == name)
                (b, s), (pb, pw) = robust(frac[sel]), robust(pull[sel])
                print(f'  {band:5} {name:16} {label:10} {sel.sum():4d} {b:7.1f} {s:7.1f} {pb:6.2f} {pw:6.2f}')

    bright = mag < BRIGHT
    print(f'\nPositions, H158 < {BRIGHT} (mas): median and half 16-84 range')
    for label, off in zip(('RA', 'Dec'), offsets(t, c, args.ra, args.dec)):
        m, s = robust(off[bright])
        print(f'  {label:3} {m:6.2f} {s:6.2f}')

    if 'name' not in c.colnames:
        return
    found = np.ma.filled(np.ma.asarray(c['name']).astype(str), '')
    models = ('PointSource', 'SimpleGalaxy', 'ExpGalaxy', 'DevGalaxy', 'FixedCompositeGalaxy')
    print(f'\nModel chosen, H158 < {BRIGHT} (rows: truth)')
    print('  ' + ' ' * 16 + ''.join(f'{m[:12]:>14}' for m in models))
    for name in TYPES:
        row = [np.sum(bright & (kind == name) & (found == m)) for m in models]
        print(f'  {name:16}' + ''.join(f'{n:14d}' for n in row))

    print(f'\nSizes and shapes where the right single-component type was chosen, H158 < {BRIGHT}')
    for name in ('ExpGalaxy', 'DevGalaxy'):
        sel = bright & (kind == name) & (found == name)
        size = robust(100 * (column(c, 'reff') / column(t, 'reff') - 1)[sel])
        ba = robust((column(c, 'ba') - column(t, 'ba'))[sel])
        # PA is undefined for a round source
        flat = sel & (column(t, 'ba') < 0.8)
        dpa = (column(c, 'pa') - column(t, 'pa') + 90) % 180 - 90       # deg
        pa = robust(dpa[flat])
        print(f'  {name:16} n={sel.sum():3d}  reff {size[0]:+.1f} +/- {size[1]:.1f} %   '
              f'b/a {ba[0]:+.3f} +/- {ba[1]:.3f}   PA {pa[0]:+.1f} +/- {pa[1]:.1f} deg')


if __name__ == '__main__':
    main()
