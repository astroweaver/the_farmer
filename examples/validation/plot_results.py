"""Three-page PDF of Farmer's performance on the simulated field.

    python plot_results.py            # writes data/output/performance.pdf

Compare it with expected_performance.pdf, made the same way from a known-good run.
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm

from check_catalog import (BANDS, BRIGHT, DATA, TYPES, column, farmer_catalogs, load_matched,
                           offsets, robust)

STYLE = {
    'font.family': 'serif', 'mathtext.fontset': 'dejavuserif', 'font.size': 9,
    'axes.labelsize': 9.5, 'axes.titlesize': 10, 'axes.linewidth': 1.0,
    'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'xtick.minor.visible': True, 'ytick.minor.visible': True,
    'xtick.major.size': 5, 'ytick.major.size': 5, 'xtick.minor.size': 2.5, 'ytick.minor.size': 2.5,
    'legend.frameon': False, 'legend.fontsize': 8, 'pdf.fonttype': 42,
}
RIGHT, WRONG = '#257de0', '#f47230'         # colourblind-safe pair; markers differ too
INK, MUTED, GRID = '#191919', '#666666', '#e7e7e7'
RAMP = LinearSegmentedColormap.from_list('blue', ['#ffffff', '#cce3fd', '#519ced', '#0e3d7e'])
LABEL = {'PointSource': 'Stars', 'ExpGalaxy': 'Exponential', 'DevGalaxy': 'de Vaucouleurs',
         'CompositeGalaxy': 'Composite'}
MODELS = {'PointSource': 'Point', 'SimpleGalaxy': 'Simple', 'ExpGalaxy': 'Exp',
          'DevGalaxy': 'deV', 'FixedCompositeGalaxy': 'Comp.'}
DEV_OFFSET = -5.5       # per cent; noise-free Tractor fit to an untruncated de Vaucouleurs
BAND = 'H158'
PAGE = (8.27, 11.69)    # inch, A4
PROVENANCE = (
    'How this was made. The simulation, the Farmer configuration, the analysis scripts and this document were '
    'written by Claude (Opus 5.5,\nAnthropic, through Claude Code) at the request of John Weaver. The numbers and '
    'images come from running GalSim and The Farmer on the\nsimulated field, not from a language model, and the '
    'scripts in examples/validation reproduce them. Questions: John Weaver.')
PIXSCALE = 0.039        # arcsec / pix

# Example sources on page 3: truth id and what it illustrates
EXAMPLES = [(58, 'Isolated star'), (16, 'Star with an undetected neighbour'),
            (104, 'Isolated exponential'), (200, 'Bright de Vaucouleurs'),
            (215, 'Composite'), (175, 'Extended de Vaucouleurs'),
            (75, 'Blend, fitted jointly'), (142, 'Blend, fitted jointly'),
            (109, 'Near the limit of the bright sample'), (213, 'Composite, two undetected neighbours'),
            (73, 'Exponential fitted as de Vaucouleurs'), (91, 'Faint exponential fitted as a star')]
STAMP = 4.0             # arcsec, cutout width
LINEAR, PEAK = 5, 100   # in units of the pixel RMS: end of the linear range, end of the scale


def scatter(ax, x, y, right):
    for sel, color, marker, label in ((right, RIGHT, 'o', 'fitted with the right type'),
                                      (~right, WRONG, 'D', 'fitted with another type')):
        ax.scatter(x[sel], y[sel], s=26, c=color, marker=marker, edgecolor='white',
                   linewidth=0.6, label=label, zorder=3)


def page_fluxes(pdf, t, c, kind, right, mag):
    fig = plt.figure(figsize=PAGE)
    fig.text(0.12, 0.95, 'The Farmer on the simulated validation field', fontsize=15, color=INK)
    fig.text(0.12, 0.918, 'Simulated data with known truth: 230 sources, three bands, 0.039 arcsec/pix, '
             'white noise.\nStars are the pass/fail test. Galaxy fluxes depend on whether the right '
             'model type was chosen.', fontsize=9, color=MUTED, va='center', linespacing=1.5)

    flux = {b: column(c, f'{b}_flux_ujy') for b in BANDS}
    err = {b: column(c, f'{b}_flux_ujy_err') for b in BANDS}
    true = {b: column(t, f'{b}_flux_ujy') for b in BANDS}
    frac = {b: 100 * (flux[b] / true[b] - 1) for b in BANDS}
    pull = {b: (flux[b] - true[b]) / err[b] for b in BANDS}

    grid = fig.add_gridspec(2, 2, left=0.12, right=0.95, top=0.825, bottom=0.365, hspace=0.24, wspace=0.22)
    for i, name in enumerate(TYPES):
        ax = fig.add_subplot(grid[i // 2, i % 2])
        sel, lim = kind == name, 30 if name == 'PointSource' else 100          # per cent
        ax.axhline(0, color=MUTED, lw=1)
        ax.axvline(BRIGHT, color=GRID, lw=1.2, zorder=0)
        y = frac[BAND][sel]
        if name == 'PointSource':
            ax.errorbar(mag[sel], y, 100 * (err[BAND] / true[BAND])[sel], fmt='none',
                        ecolor=RIGHT, alpha=0.45, lw=1, capsize=0, zorder=2)
        scatter(ax, mag[sel], np.clip(y, -0.96 * lim, 0.96 * lim), right[sel])
        out = np.sum(np.abs(y) > 0.96 * lim)
        if out:
            ax.text(0.03, 0.87, f'{out} off scale,\ndrawn at the edge', transform=ax.transAxes,
                    fontsize=7.5, color=MUTED)
        if name == 'DevGalaxy':
            ax.axhline(DEV_OFFSET, color=MUTED, lw=1.2, ls=(0, (6, 4)))
            ax.text(19.95, DEV_OFFSET - 10, f'profile truncation, {DEV_OFFSET}%'.replace('-', '−'),
                    fontsize=7.5, color=MUTED, va='top')
        ax.set(xlim=(19.8, 26.1), ylim=(-lim, lim), title=LABEL[name])
        if i % 2 == 0:
            ax.set_ylabel(f'{BAND} flux residual (%)')
        if i > 1:
            ax.set_xlabel(f'True {BAND} (AB mag)')
        if name == 'ExpGalaxy':
            ax.legend(loc='lower left', handletextpad=0.2, borderaxespad=0.2)
    fig.text(0.12, 0.872, 'Residuals are (measured − true) / true. The stars panel has a finer vertical '
             f'scale.\nThe grey vertical line marks {BAND} = {BRIGHT}, the limit of the bright sample.',
             fontsize=8, color=MUTED, va='center', linespacing=1.5)

    ax = fig.add_axes([0.12, 0.04, 0.83, 0.265])
    ax.axis('off')
    ax.set_title('Summary: median ± half the 16–84 percentile range', loc='left')
    rows = []
    for name in TYPES:
        for label, cut in (('bright', mag < BRIGHT), ('faint', mag >= BRIGHT)):
            sel = (kind == name) & cut
            row = [f'{LABEL[name]}, {label}', f'{sel.sum()}']
            row += ['{:+.1f} ± {:.1f}'.format(*robust(frac[b][sel])) for b in BANDS]
            row += ['{:+.2f} ± {:.2f}'.format(*robust(pull[BAND][sel]))]
            rows.append([x.replace('-', '−') for x in row])
    head = ['Sample', 'n'] + [f'{b} residual (%)' for b in BANDS] + [f'{BAND} pull (σ)']
    fig.text(0.12, 0.045, PROVENANCE, fontsize=7, color=MUTED, va='center', linespacing=1.5)
    table = ax.table(rows, colLabels=head, loc='upper center', cellLoc='right', edges='horizontal',
                     colWidths=[0.24, 0.06, 0.18, 0.18, 0.18, 0.16])
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.45)
    for (r, col), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_text_props(color=MUTED)
        if col == 0:
            cell.set_text_props(ha='left')
            cell._loc = 'left'
    pdf.savefig(fig)
    plt.close(fig)


def page_rest(pdf, truth, good, t, c, kind, found, right, mag):
    fig = plt.figure(figsize=PAGE)
    grid = fig.add_gridspec(3, 2, left=0.12, right=0.95, top=0.95, bottom=0.06, hspace=0.34, wspace=0.3,
                            height_ratios=[1, 1.15, 1.15])
    bright = mag < BRIGHT

    # Detection image, log-like stretch
    ax = fig.add_subplot(grid[0, 0])
    img = fits.getdata(os.path.join(DATA, 'external/detection.fits'))
    ax.imshow(np.arcsinh(img), origin='lower', cmap='gray_r', vmin=-1, vmax=5,
              extent=(0, img.shape[1] * 0.039, 0, img.shape[0] * 0.039))             # arcsec
    ax.set(title='Detection image', xlabel='arcsec', ylabel='arcsec')

    ax = fig.add_subplot(grid[0, 1])
    allmag = column(truth, f'{BAND}_mag')
    edges = np.arange(20, 27)
    n = np.histogram(allmag, edges)[0]
    k = np.histogram(allmag[good], edges)[0]
    ax.bar(edges[:-1] + 0.5, 100 * k / np.maximum(n, 1), width=0.6, color=RIGHT)
    for x, a, b in zip(edges[:-1] + 0.5, k, n):
        ax.text(x, 100 * a / max(b, 1) + 2, f'{a}/{b}', ha='center', fontsize=7, color=INK)
    ax.tick_params(axis='x', which='minor', top=False, bottom=False)
    ax.set(title='Detected sources', xlabel=f'True {BAND} (AB mag)', ylabel='Completeness (%)',
           xlim=(20, 26), ylim=(0, 115), yticks=range(0, 101, 20))

    # Star pulls in all bands against the unit Gaussian
    ax = fig.add_subplot(grid[1, 0])
    star = kind == 'PointSource'
    pulls = np.concatenate([((column(c, f'{b}_flux_ujy') - column(t, f'{b}_flux_ujy'))
                             / column(c, f'{b}_flux_ujy_err'))[star] for b in BANDS])
    ax.hist(pulls, np.arange(-4, 4.1, 0.5), density=True, color=RIGHT, edgecolor='white', linewidth=1)
    x = np.linspace(-4, 4, 200)
    ax.plot(x, np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi), color=INK, lw=1.5)
    ax.text(1.25, 0.27, 'unit Gaussian', fontsize=8, color=INK)
    ax.text(0.03, 0.96, 'median {:+.2f}\nwidth {:.2f}'.format(*robust(pulls)).replace('-', '−'),
            transform=ax.transAxes, va='top', fontsize=8, color=INK)
    ax.set(title='Star fluxes, all bands', xlabel='(measured − true) / uncertainty',
           ylabel='Density', xlim=(-4, 4), ylim=(0, 0.6))

    ax = fig.add_subplot(grid[1, 1])
    dra, ddec = (o[bright] for o in offsets(t, c))
    lim = 30                                                                          # mas
    ax.axhline(0, color=MUTED, lw=1)
    ax.axvline(0, color=MUTED, lw=1)
    inside = (np.abs(dra) < lim) & (np.abs(ddec) < lim)
    ax.scatter(dra[inside], ddec[inside], s=26, c=RIGHT, edgecolor='white', linewidth=0.6, zorder=3)
    note = 'RA {:+.1f} ± {:.1f} mas\nDec {:+.1f} ± {:.1f} mas'.format(*robust(dra), *robust(ddec))
    if np.any(~inside):
        note += f'\n{np.sum(~inside)} outside the panel'
    ax.text(0.03, 0.97, note.replace('-', '−'), transform=ax.transAxes, va='top', fontsize=8, color=INK, zorder=4,
            bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1.5})
    ax.set(title=f'Positions, {BAND} < {BRIGHT}', xlabel='ΔRA cos(Dec) (mas)',
           ylabel='ΔDec (mas)', xlim=(lim, -lim), ylim=(-lim, lim), aspect='equal')

    ax = fig.add_subplot(grid[2, 0])
    true, meas = column(t, 'reff'), column(c, 'reff')                                 # arcsec
    note = []
    for name, color, marker in (('ExpGalaxy', INK, 'o'), ('DevGalaxy', 'white', 'D')):
        sel = bright & right & (kind == name)
        ax.scatter(true[sel], meas[sel], s=26, c=color, marker=marker, edgecolor=INK,
                   linewidth=1, label=LABEL[name], zorder=3)
        note.append('{}: {:+.1f} ± {:.1f}%'.format(LABEL[name], *robust(100 * (meas / true - 1)[sel])))
    ax.plot([0.1, 1], [0.1, 1], color=MUTED, lw=1)
    ax.text(0.97, 0.04, '\n'.join(note).replace('-', '−'), transform=ax.transAxes, ha='right',
            fontsize=8, color=INK)
    ax.legend(loc='upper left', handletextpad=0.2)
    ax.set(title=f'Sizes, right type, {BAND} < {BRIGHT}', xlabel='True effective radius (arcsec)',
           ylabel='Measured (arcsec)', xscale='log', yscale='log', xlim=(0.11, 1.05), ylim=(0.11, 1.05),
           aspect='equal')
    ticks = [0.2, 0.3, 0.5, 1.0]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        axis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.1f'))
        axis.set_minor_formatter(matplotlib.ticker.NullFormatter())

    ax = fig.add_subplot(grid[2, 1])
    counts = np.array([[np.sum(bright & (kind == a) & (found == b)) for b in MODELS] for a in TYPES])
    ax.imshow(counts / counts.sum(axis=1, keepdims=True), cmap=RAMP, vmin=0, vmax=1, aspect='auto',
              origin='upper')
    for (i, j), v in np.ndenumerate(counts):
        dark = v / counts[i].sum() > 0.55
        ax.text(j, i, v, ha='center', va='center', color='white' if dark else INK)
    ax.minorticks_off()
    ax.tick_params(length=0)
    ax.set_xticks(range(len(MODELS)), MODELS.values())
    ax.set_yticks(range(len(TYPES)), ['Stars', 'Exp', 'deV', 'Comp.'])
    ax.set(title=f'Model chosen, {BAND} < {BRIGHT} (counts)', xlabel='Fitted type', ylabel='True type')
    pdf.savefig(fig)
    plt.close(fig)


def page_examples(pdf, truth, good, t, c, found):
    """Data, model and residual cutouts, linear within +/- LINEAR x RMS and log beyond."""
    path = os.path.join(DATA, 'output/ancillary', f'M{BAND}_{{}}.fits')
    rms = 1 / np.sqrt(np.median(fits.getdata(os.path.join(DATA, f'external/{BAND}_wht.fits'))))   # uJy / pix
    images = [fits.getdata(os.path.join(DATA, f'external/{BAND}_sci.fits')),
              fits.getdata(path.format('model')), fits.getdata(path.format('residual'))]
    norm = SymLogNorm(linthresh=LINEAR, linscale=1.5, vmin=-PEAK, vmax=PEAK, base=10)
    half = STAMP / 2 / PIXSCALE                                                       # pix

    fig = plt.figure(figsize=PAGE)
    fig.text(0.06, 0.965, f'Example fits in {BAND}', fontsize=13, color=INK)
    fig.text(0.06, 0.94, f'Each cutout is {STAMP:.0f} arcsec wide and centred on the true position of the named '
             'source. All share one colour scale.\nA clean residual does not guarantee the right flux: '
             'in the last row, the wrong model hides its error in the noise.', fontsize=8, color=MUTED,
             va='center', linespacing=1.5)
    outer = fig.add_gridspec(6, 2, left=0.06, right=0.95, top=0.885, bottom=0.085, hspace=0.3, wspace=0.08)
    for k, (sid, what) in enumerate(EXAMPLES):
        inner = outer[k // 2, k % 2].subgridspec(1, 3, wspace=0.04)
        row = np.flatnonzero(truth['id'] == sid)[0]
        x, y = truth['x'][row], truth['y'][row]                                       # 0-based pix
        text = f'{BAND} = {truth[f"{BAND}_mag"][row]:.1f}, not detected'
        if good[row]:
            j = np.flatnonzero(t['id'] == sid)[0]
            dflux = 100 * (column(c, f'{BAND}_flux_ujy')[j] / column(t, f'{BAND}_flux_ujy')[j] - 1)
            text = (f'{BAND} = {truth[f"{BAND}_mag"][row]:.1f}, fitted as {MODELS.get(found[j], found[j])}, '
                    f'flux {dflux:+.1f}%').replace('-', '\u2212')
        for i, (img, name) in enumerate(zip(images, ('Data', 'Model', 'Residual'))):
            ax = fig.add_subplot(inner[i])
            im = ax.imshow(img / rms, origin='lower', cmap='RdGy', norm=norm, interpolation='nearest')
            ax.set(xlim=(x - half, x + half), ylim=(y - half, y + half), xticks=[], yticks=[])
            ax.minorticks_off()
            if i == 0:
                ax.text(0, 1.19, what, transform=ax.transAxes, fontsize=8.5, color=INK)
                ax.text(0, 1.06, text, transform=ax.transAxes, fontsize=7.5, color=MUTED)
                if k == 0:
                    ax.plot([x - 0.85 * half, x - 0.85 * half + 1 / PIXSCALE], [y - 0.82 * half] * 2,
                            color=INK, lw=1.5)
                    ax.text(x - 0.85 * half, y - 0.74 * half, '1\u2033', fontsize=7.5, color=INK)
            if k >= len(EXAMPLES) - 2:
                ax.set_xlabel(name, fontsize=8, color=INK)
    cax = fig.add_axes([0.25, 0.042, 0.5, 0.01])
    ticks = [-PEAK, -20, -LINEAR, 0, LINEAR, 20, PEAK]
    bar = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=ticks, extend='both')
    bar.ax.minorticks_off()
    bar.ax.set_xticklabels([f'{v}'.replace('-', '\u2212') for v in ticks], fontsize=7.5)
    bar.set_label(f'Surface brightness / pixel RMS (linear within \u00b1{LINEAR}, logarithmic beyond)', fontsize=8)
    pdf.savefig(fig, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('-o', '--output', default=os.path.join(DATA, 'output/performance.pdf'))
    args = p.parse_args()
    files = farmer_catalogs()
    if not files:
        p.error('no Farmer catalogue found; run run_farmer.py first')
    truth, _, good, t, c = load_matched(files, os.path.join(DATA, 'truth.fits'))
    kind = np.asarray(t['type']).astype(str)
    found = np.ma.filled(np.ma.asarray(c['name']).astype(str), '')
    right = np.where(found == 'FixedCompositeGalaxy', 'CompositeGalaxy', found) == kind
    mag = column(t, f'{BAND}_mag')
    plt.rcdefaults()            # ignore personal matplotlibrc files, so every copy looks the same
    plt.rcParams.update(STYLE)
    with PdfPages(args.output, metadata={'Title': 'The Farmer on the simulated validation field'}) as pdf:
        page_fluxes(pdf, t, c, kind, right, mag)
        page_rest(pdf, truth, good, t, c, kind, found, right, mag)
        page_examples(pdf, truth, good, t, c, found)
    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
