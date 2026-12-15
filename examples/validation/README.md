# Validation field

A small simulated field with known truth, for checking a Farmer installation and
comparing it with other photometry codes before moving to real data.

The field is 1600 x 1600 pix at 0.039 arcsec/pix (about 1 arcmin across) in Y106, J129
and H158, with 230 sources: 60 stars, 90 exponential, 50 de Vaucouleurs and 30 composite
galaxies, 20 < H158 < 26 AB. Positions are random, so some sources are blended. The pixel
scale and Gaussian PSFs follow the OpenUniverse 2024 Roman coadds
([arXiv:2501.05632](https://arxiv.org/abs/2501.05632)). The images are rendered with
GalSim, so Farmer is not being tested against its own renderer.

## Run it

From this directory, in the environment where Farmer is installed:

```bash
pip install galsim
python make_test_data.py     # under a minute; writes about 70 MB to data/
python run_farmer.py         # 5-10 min with NCPUS = 4
python check_catalog.py      # results as text
python plot_results.py       # results as a PDF, data/output/performance.pdf
```

`config/config.py` is a complete working configuration. Set `NCPUS = 0` there if you need
to debug. `run_farmer.py` deletes the output of earlier runs.

## What you should see

[expected_performance.pdf](expected_performance.pdf) shows the results of a known-good run,
including example fits and residuals; your `performance.pdf` should look the same.

Flux residuals in H158, as the median and half the 16-84 percentile range. "Pull" is
(measured - true) / uncertainty, so 0 +/- 1 is ideal. "Bright" means H158 < 24.5.

| Sample | n | Flux bias | Flux scatter | Pull |
|---|---|---|---|---|
| Stars, bright | 24 | -0.1% | 1.5% | -0.19 +/- 1.24 |
| Stars, faint | 35 | +1.5% | 6.1% | +0.19 +/- 0.68 |
| Exponential, bright | 28 | +2.7% | 14% | +0.6 +/- 3.7 |
| de Vaucouleurs, bright | 21 | -5.2% | 6.8% | -3.4 +/- 6.0 |
| Composite, bright | 14 | +10% | 19% | +3.5 +/- 5.7 |

- All sources brighter than H158 = 25 are detected, and 104 of 114 at 25-26.
- Bright positions are unbiased to 1 mas, with a scatter of 3-4 mas per axis.
- All 24 bright stars are classified as `PointSource`.
- Where the right galaxy type was chosen, sizes are within about 2% (scatter 5%), and axis
  ratios and position angles are unbiased.

**Stars are the pass/fail test.** If their fluxes are biased by more than about 2%, or their
pull width is far from 1, something is wrong in the installation or configuration.

The galaxy numbers are worse for known reasons:

- **de Vaucouleurs fluxes are about 5% low by construction.** Tractor truncates the profile
  near 8 effective radii, and the simulated one is not truncated. Noise-free fits give the
  same offset.
- **Most large outliers come from model choice.** Of the 16 bright galaxies whose H158 flux is
  off by more than 15%, 12 were fitted with the wrong type. The 22 bright exponentials fitted
  as exponentials have a bias of 0.6% and a scatter of 4%.
- **Clean residuals do not guarantee the right flux.** Five bright galaxies are more than 50%
  too bright, yet no residual pixel in the field exceeds 5 times the RMS: the extra flux is in
  wide, faint wings. Four of them are exponential or de Vaucouleurs fits, and
  `reff_err / reff > 0.3` flags three of those four without flagging any good bright fit.
- **Galaxy flux uncertainties are too small.** Forced photometry fixes the shape, so the
  uncertainty leaves out the error on the shape and the choice of model.
- **Faint de Vaucouleurs galaxies lose about 40% of their flux**, as their wings are below
  the noise. Most (17 of 27) are fitted as point sources.

Farmer prints warnings about missing masks, unwritten segmentation maps, and fits stopping
at a parameter limit. All of them appear in a normal run of this field.

## Scoring another code

`check_catalog.py` accepts any catalogue with RA and Dec in degrees and total fluxes in uJy
(the images are in uJy/pix, AB zeropoint 23.9). For example, for a SourceXtractor++ catalogue
whose flux columns you named `Y106_flux`, `Y106_flux_err` and so on:

```bash
python check_catalog.py sepp.fits --ra world_centroid_alpha --dec world_centroid_delta \
    --flux '{band}_flux' --err '{band}_flux_err'
```

The inputs are `data/external/{band}_sci.fits`, inverse-variance weights in `{band}_wht.fits`,
and PSF stamps in `data/interim/psfmodels/{band}.fits`, on the image pixel grid with unit sum.

## What this does not test

The noise is white, the PSF is constant and exactly known, there is no sky, and the galaxies
are smooth. Passing here shows that the code is installed and configured correctly, not how it
will perform on real images.

## Moving to OpenUniverse 2024

- **Update Farmer first.** Versions from before December 2026 ignore `CDELT`. If your headers
  have the pixel scale in `CDELT1/2`, those versions place every source wrongly, and the fits
  fail or are meaningless.
- **Noise in coadds is correlated between pixels**, so uncertainties from per-pixel weights are
  too small. Calibrate them, for example with fluxes measured at empty positions.
- **Weights must match the units of the image.** Set `weight_type` to `invvar`, `sigma` or
  `variance` to say what the map contains.
- **Truth fluxes are in photons/s/cm2** in the SkyCatalog tables, so they need the Roman
  bandpasses to be converted to AB.
- **Start from this `config.py`**, not the default one, which is set up for ground-based data.
  `THRESH` here is tied to a detection image with unit noise.

## How this was made

The simulation, configuration, scripts, this README and `expected_performance.pdf` were written by
Claude (Opus 5.5, Anthropic, through Claude Code) in December 2026, at the request of John Weaver.
The results are measurements from running GalSim and The Farmer, and the commands above reproduce
them. The facts about OpenUniverse 2024 come from [arXiv:2501.05632](https://arxiv.org/abs/2501.05632);
the paper gives the PSF widths without units, and they are taken here to be in arcsec.

The reference run used Farmer 2.1.0-sdev with the `CDELT` fix, Tractor 10.6.dev4, GalSim 2.8.5,
sep 1.4.1, reproject 0.14.1, astropy 7.1.0 and numpy 2.3.3 on Python 3.12 (macOS). Farmer itself
pins older sep (1.2.1) and reproject (0.11.0) versions, so small differences are possible.
