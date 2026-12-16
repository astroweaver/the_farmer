# The Farmer

[![License](https://img.shields.io/badge/license-BSD%203--Clause-blue)](LICENSE.txt)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue)]()
[![Docs](https://readthedocs.org/projects/the-farmer/badge/?version=latest)](https://the-farmer.readthedocs.io/en/latest/)
[![Paper](https://img.shields.io/badge/paper-arXiv%3A2310.07757-red)](https://arxiv.org/abs/2310.07757)

**Model photometry for deep, multi-wavelength galaxy surveys.**

The Farmer measures precise multi-band fluxes and morphologies by fitting parametric surface brightness profiles — point sources, exponential disks, de Vaucouleurs bulges, and composite models — simultaneously for groups of blended sources. The fitting engine is [The Tractor](https://github.com/dstndstn/tractor) (Lang et al. 2016). Given a high-resolution detection image, The Farmer recovers accurate photometry even in the most crowded fields.

The code underpins several major survey catalogs:

- **COSMOS2020** — [Weaver et al. 2022, ApJS 258, 11](https://ui.adsabs.harvard.edu/abs/2022ApJS..258...11W/abstract)
- **SHELA** — [Leung et al. 2023, ApJS 269, 46](https://doi.org/10.3847/1538-4365/acfe78)
- **H20** — [Zalesky et al. 2025, A&A 695, A229](https://doi.org/10.1051/0004-6361/202451857)

If you use The Farmer in published work, please cite **[Weaver et al. 2023, ApJS 269, 20](https://doi.org/10.3847/1538-4365/acf850)**. A copy of the paper is at [`docs/The_Farmer_Weaver23.pdf`](docs/The_Farmer_Weaver23.pdf).

---

## How it works

The Farmer divides a survey mosaic into a grid of rectangular **bricks**. Within each brick, sources detected in the high-resolution image are grouped into small clusters (typically 1–5 neighbors) and fitted simultaneously. Fitted morphologies are then held fixed while fluxes are measured across every photometric band.

```
Survey Mosaic
    ↓
Brick Grid (N × M tiles)
    ↓  per brick:
Source Detection (SEP)  →  Segmentation map
    ↓
Source Grouping (morphological dilation)
    ↓  per group:
Model Determination (PointSource → SimpleGalaxy → Exp → deV → Composite)
    ↓
Forced Photometry (frozen morphology, free fluxes per band)
    ↓
HDF5 brick  +  FITS catalog
```

---

## Requirements

- Python ≥ 3.9
- A C compiler and [SWIG](https://www.swig.org), to build the next two
- [The Tractor](https://github.com/dstndstn/tractor) and [astrometry.net](https://github.com/dstndstn/astrometry.net), built from source (see below)
- The other Python packages are listed in [`pyproject.toml`](pyproject.toml) and installed automatically

---

## Installation

```bash
# 1. Clone
git clone https://github.com/astroweaver/the_farmer.git
cd the_farmer

# 2. Create and activate an environment (the astrometry.net build needs it to be active)
python -m venv .venv
source .venv/bin/activate

# 3. Build astrometry.net and Tractor from source (several minutes)
pip install numpy cython "setuptools>=77"
pip install --no-build-isolation --config-settings="--build-option=--bdist-dir=$(mktemp -d)" git+https://github.com/dstndstn/astrometry.net@baed34f655ec12265ba8ca4ac5ba6987f5fa5ac4
pip install --no-build-isolation git+https://github.com/dstndstn/tractor.git@4d8b6e401810fa19798703b0aad353cd9a39fcde

# 4. Check them: this must print nothing
python -c "from astrometry.util.util import Tan; import tractor"

# 5. Install The Farmer and its other dependencies
pip install -e .
```

Do not skip step 4. pip reports success for astrometry.net even when its build failed; see the [installation guide](https://the-farmer.readthedocs.io/en/latest/installation.html) if it raises an error.

Keep the commit hashes in step 3. These are the versions the validation field below was checked with. With Tractor 11.1 (`11.1.dev12`), fits in that field can run for more than half an hour without finishing.

> **macOS:** first run `xcode-select --install` for a C compiler, and `brew install swig`.  
> **Linux:** first install `gcc`, `python3-dev` and `swig` (or equivalent).

---

## Test your installation

[`examples/validation`](examples/validation) simulates a small three-band field with known fluxes, runs The Farmer on it (5-10 minutes) and compares the result with the truth. Run it before moving to your own data; [`expected_performance.pdf`](examples/validation/expected_performance.pdf) shows what you should get.

---

## Getting started

### 1. Set up your data directories

Put your images under one data directory. `farmer.validate()` creates the output directories it needs.

### 2. Configure

Copy `config/config.py` and edit it to point to your images:

```python
PATH_DATA = '/path/to/your/data/'

DETECTION = {
    'science': '/path/to/data/external/detection_chimean.fits',
    'subtract_background': True,
    'backtype': 'flat',
    'backregion': 'mosaic',
}

BANDS = {}
BANDS['hsc_i'] = {
    'science':  '/path/to/data/external/hsc_i.fits',
    'weight':   '/path/to/data/external/hsc_i_weight.fits',
    'psfmodel': '/path/to/data/interim/psfmodels/hsc_i.fits',
    'subtract_background': True,
    'zeropoint': 31.4,
}
# add more bands ...

N_BRICKS    = (2, 4)         # 2 columns × 4 rows
MODEL_BANDS = ['hsc_i']      # bands used for morphology fitting
```

Run Python from the directory that **contains** `config/` (not from inside it).

### 3. Validate, build, detect, model, photometer

```python
import farmer

farmer.validate()              # check paths, WCS, PSF models

farmer.build_bricks()          # cut stamps from mosaics, save HDF5
farmer.detect_sources(write=True)   # detect sources; without write=True the result is discarded
farmer.generate_models()       # fit morphologies
farmer.photometer()            # measure fluxes in all bands
```

### 4. Inspect results

```python
brick = farmer.load_brick(1)
brick.summary()

# Dig into a specific group interactively
group = farmer.quick_group(brick_id=1, group_id=42)   # detects, models and measures this group
group.plot_summary()
```

---

## Tips

**Start small.** Set your intended `N_BRICKS` grid in `config.py` but only build the central brick first. With `N_BRICKS = (nx, ny)`, the central brick ID is `(ny//2) * nx + (nx//2) + 1` — pass it directly to `build_bricks`:

```python
nx, ny = (2, 4)  # your N_BRICKS from config.py
central_id = (ny // 2) * nx + (nx // 2) + 1
farmer.build_bricks(brick_ids=central_id)
```

Set `NCPUS = 0` while debugging — serial mode makes log output easy to follow and catches configuration errors before committing to a full run.

**Detection image matters.** The detection image drives source positions and morphologies. Use the highest-resolution, deepest image available — a chi-mean stack of your best optical bands is ideal. The photometric bands do not need to match its pixel scale.

**PSF preparation.** A PSF is either a FITS stamp (`.fits`) on the pixel scale of its image, or a PSFEx model (`.psf`). Use `bin/prep_psf.py` to clip, normalize, and optionally resample a raw PSF stamp. A mismatched PSF is the most common cause of large reduced chi-squared values.

**Adding bands later.** You can add photometric bands to existing bricks without rebuilding from scratch:

```python
farmer.update_bricks(bands=['irac_ch1'])
farmer.photometer(bands=['irac_ch1'])
```

**Parallel processing.** Set `NCPUS = 8` (or however many cores you have) for production runs. Groups are distributed one at a time across workers. Each worker holds its own copy of much of the brick, so on large bricks memory, not core count, usually sets the limit.

**Timeout protection.** Long-running or diverging groups can stall a run. Set `GROUP_TIMEOUT = 120` (seconds) to skip them automatically and continue.

---

## Output

| File | Location | Contents |
|---|---|---|
| `B{id}.h5` | `PATH_BRICKS/` | Full brick state: images, catalogs, models |
| `B{id}.cat` | `PATH_CATALOGS/` | Source catalog with fluxes, magnitudes, morphologies |
| `B{id}_models.cat` | `PATH_CATALOGS/` | Full modelling-stage solution + its point-source reference |
| `B{id}_apertures.cat` | `PATH_CATALOGS/` | Aperture photometry (set `DO_APERTURE_PHOT`) |
| `*.pdf` | `PATH_FIGURES/` | Diagnostic plots (set `PLOT > 0`) |
| `B{id}.fits` | `PATH_ANCILLARY/` | Per-brick science, model, residual and chi images |
| `M{band}_{model,residual,chi}.fits` | `PATH_ANCILLARY/` | Seamless full-field images (`farmer.rebuild_mosaic()`) |
| `B{id}_*.reg` | `PATH_ANCILLARY/` | DS9 region files |

Key catalog columns: `id`, `ra`, `dec`, `brick_id`, `group_id`, `{band}_flux`, `{band}_flux_ujy`, `{band}_mag`, `name` (model type), `reff`, `ba`, `pa`, `total_chisq`, `total_rchisq`, `fit_status` (0 = fitted).

The plain flux and chi-squared columns are the forced photometry. The fit that *chose* each model — free morphology, `MODEL_BANDS` only — keeps its own `model_*` columns (`model_ra`, `model_{band}_flux`, `model_total_rchisq`, and `model_ps_*` for the point-source fit it was preferred over), with the full solution in `B{id}_models.cat`.

---

## Documentation

Full documentation is at **[the-farmer.readthedocs.io](https://the-farmer.readthedocs.io/en/latest/)**: installation, configuration reference, pipeline description, API reference, and FAQ. The source is in `docs/`; build it locally with:

```bash
pip install sphinx sphinx-rtd-theme sphinx-copybutton
cd docs && make html
```

---

## Version history

- **v2.x (current, `main`)** — parallel group processing, lazy brick loading, variable PSF support, improved memory management
- **v1.x (`TheFarmer_v1`)** — code as described in Weaver et al. 2023; kept for reproducibility

---

## Citation

```bibtex
@ARTICLE{Weaver2023,
  author  = {{Weaver}, J.~R. and {Zalesky}, L. and {Kokorev}, V. and {McPartland}, C.~J.~R. and {Chartab}, N. and {Gould}, K.~M.~L. and {Shuntov}, M. and {Davidzon}, I. and {Faisst}, A. and {Stickley}, N. and {Capak}, P.~L. and {Toft}, S. and {Masters}, D. and {Mobasher}, B. and {Sanders}, D.~B. and {Kauffmann}, O.~B. and {McCracken}, H.~J. and {Ilbert}, O. and {Brammer}, G. and {Moneti}, A.},
  title   = "{The Farmer: A Reproducible Profile-fitting Photometry Package for Deep Galaxy Surveys}",
  journal = {\apjs},
  year    = 2023,
  month   = nov,
  volume  = {269},
  number  = {1},
  eid     = {20},
  pages   = {20},
  doi     = {10.3847/1538-4365/acf850},
  archivePrefix = {arXiv},
  eprint  = {2310.07757}
}
```

Also cite The Tractor:

```bibtex
@MISC{Lang2016,
  author = {{Lang}, Dustin},
  title  = "{Tractor: Probabilistic astronomical source detection and measurement}",
  year   = 2016,
  note   = {Astrophysics Source Code Library, record ascl:1604.008}
}
```

---

## Contact

Questions, bug reports, and feature requests are welcome at [john.weaver.astro@gmail.com](mailto:john.weaver.astro@gmail.com) or via [GitHub Issues](https://github.com/astroweaver/the_farmer/issues).

If you plan to use The Farmer for a new survey, reaching out first is strongly recommended — we are happy to walk you through the configuration for your specific data.
