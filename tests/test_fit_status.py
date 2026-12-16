"""A failed fit must not look like a good one, and a brick must survive re-detection.

Needs an installed Farmer (Tractor and astrometry.net included). Run from the repository
root, so that Farmer finds config/config.py: ``python -m pytest tests/test_fit_status.py``.
"""
import logging
from collections import OrderedDict
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import astropy.units as u
from astropy.table import Table

farmer = pytest.importorskip('farmer')
import config as conf
from farmer import utils
from farmer.image import BaseImage, FIT_OK, FIT_FAILED, same_detections
from tractor import Fluxes, PointSource, RaDecPos, EllipseESoft
from tractor.galaxy import ExpGalaxy

BAND = 'testband'
THETA = np.array([0.3, -0.5, 1.2])      # rad, SEP convention


def group(models_ok, photometry_ok=True):
    """Stand-in for a Group whose stages succeed or fail; it always holds a model."""
    return SimpleNamespace(group_id=1, source_ids=np.array([1]), rejected=False,
                           model_catalog={1: 'half finished'}, model_tracker={1: {}},
                           logger=logging.getLogger('test'),
                           determine_models=lambda: models_ok,
                           force_models=lambda: photometry_ok)


@pytest.mark.parametrize('mode, models_ok, photometry_ok, n_models', [
    ('model', True, True, 1), ('model', False, True, 0),
    ('photometry', True, True, 1), ('photometry', True, False, 0),
    ('all', True, True, 1), ('all', False, True, 0), ('all', True, False, 0),
    ('pass', False, False, 1)])
def test_failed_group_returns_no_models(mode, models_ok, photometry_ok, n_models):
    __, models, __ = utils._run_group_inline(group(models_ok, photometry_ok), mode=mode)
    assert len(models) == n_models


def exp_model(flux):
    def build(pos, value, shape):
        return ExpGalaxy(RaDecPos(*pos), Fluxes(**{BAND: value}), EllipseESoft(*shape))
    model = build((150., 2.), flux, (-1., 0.2, 0.1))
    model.variance = build((1e-12, 1e-12), 0.01, (1e-4, 1e-4, 1e-4))
    model.statistics = {}
    return model


@pytest.fixture
def image(monkeypatch):
    """Three detected sources: 1 was fitted, 2 failed but has an earlier model, 3 has none."""
    monkeypatch.setitem(conf.BANDS, BAND, {'zeropoint': 23.9})
    img = BaseImage()
    img.filename, img.catalog_band, img.catalog_imgtype = 'B1.h5', 'detection', 'science'
    img.phot_priors = conf.PHOT_PRIORS
    img._position_step_cards = lambda bands: {}
    img.catalogs = {'detection': {'science': Table({
        'id': [1, 2, 3], 'group_id': [1, 2, 3], 'x': [1., 2., 3.], 'y': [1., 2., 3.],
        'ra': [150.] * 3, 'dec': [2.] * 3, 'theta': THETA})}}
    img.model_catalog = OrderedDict([(1, exp_model(5.)), (2, exp_model(7.))])
    img.fit_status = {1: FIT_OK, 2: FIT_FAILED, 3: FIT_FAILED}
    return img


def read(tmp_path):
    return Table.read(tmp_path / 'B1.cat', format='fits')


def test_catalog_keeps_failures_and_detection_theta(image, tmp_path):
    image.write_catalog(directory=tmp_path)
    cat = read(tmp_path)
    assert list(cat['fit_status']) == [FIT_OK, FIT_FAILED, FIT_FAILED]
    flux = np.ma.filled(cat[f'{BAND}_flux'].astype(float), np.nan)
    assert flux[0] == 5. and np.isnan(flux[1:]).all()
    np.testing.assert_array_equal(cat['theta'], THETA)
    assert 'theta_err' not in cat.colnames
    assert cat['pa'][0] == pytest.approx(np.rad2deg(image.model_catalog[1].shape.theta) % 180)


def test_reloaded_model_keeps_its_status(image, tmp_path):
    image.write_catalog(directory=tmp_path)
    del image.model_catalog[1].statistics       # as after an HDF5 round trip
    image.fit_status = {str(k): v for k, v in image.fit_status.items()}
    image.write_catalog(directory=tmp_path, allow_update=True)
    cat = read(tmp_path)
    assert cat['fit_status'][0] == FIT_OK and cat[f'{BAND}_flux'][0] == 5.


def test_catalog_of_other_detections_is_replaced(image, tmp_path):
    image.write_catalog(directory=tmp_path)
    image.catalogs['detection']['science'] = Table({
        'id': [1], 'group_id': [1], 'x': [9.], 'y': [9.], 'ra': [150.], 'dec': [2.], 'theta': [0.]})
    image.write_catalog(directory=tmp_path, allow_update=True)
    assert len(read(tmp_path)) == 1


def test_same_detections():
    a = Table({'x': [1., 2.], 'y': [3., 4.]})
    assert same_detections(a, a.copy())
    assert not same_detections(a, a[:1])
    assert not same_detections(a, Table({'x': [1., 2.5], 'y': [3., 4.]}))
    assert not same_detections(None, a)


def test_hdf5_update_drops_old_ids_and_reshapes(tmp_path):
    def write(segmap, group_ids, status):
        with h5py.File(tmp_path / 'b.h5', 'a') as f:
            utils.recursively_save_dict_contents_to_group(
                f, {'data': {BAND: {'segmap': segmap}}, 'group_ids': group_ids, 'fit_status': status})
    write({1: np.zeros((2, 5)), 2: np.zeros((2, 3))}, np.arange(4), {1: 0, 2: 2})
    write({1: np.ones((2, 4))}, np.arange(2), {1: 0})
    with h5py.File(tmp_path / 'b.h5') as f:
        assert list(f[f'data/{BAND}/segmap']) == ['1']
        np.testing.assert_array_equal(f[f'data/{BAND}/segmap/1'], np.ones((2, 4)))
        assert f['group_ids'].shape == (2,)
        assert list(f['fit_status'].attrs) == ['1']


@pytest.mark.parametrize('ra, dec', [('ra', 'dec'), ('RA', 'DEC'), ('ra_deg', 'dec_deg')])
def test_psf_table_column_names(ra, dec, tmp_path, monkeypatch):
    path = str(tmp_path / 'psfs.fits')
    Table({ra: [1., 2.], dec: [0., 0.], 'filename': ['a.fits', 'b.fits']}).write(path)
    monkeypatch.setitem(conf.BANDS, BAND, {'psfmodel': path})
    (coords, files), kind = utils.validate_psfmodel(BAND, return_psftype=True)
    assert kind == 'variable' and len(coords) == 2 and coords.ra[1] == 2 * u.deg
