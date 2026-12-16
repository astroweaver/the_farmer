Validating Your Installation
============================

The repository includes a small simulated field with known positions, fluxes, and shapes. Running The Farmer on it shows whether your installation and configuration give the right answers, before you move to real images.

The field has 230 stars and galaxies in three bands (Y106, J129, H158), on the pixel scale and with the PSF widths of the OpenUniverse 2024 Roman coadds. It is rendered with `GalSim <https://github.com/GalSim-developers/GalSim>`_, so the test does not depend on The Tractor's own profiles.

Run it
------

After completing :doc:`installation`, from the root of the repository:

.. code-block:: bash

   pip install galsim
   cd examples/validation
   python make_test_data.py     # simulate the images, weights, PSFs, and truth table
   python run_farmer.py         # run The Farmer; 5-10 minutes
   python check_catalog.py      # compare the catalog with the truth
   python plot_results.py       # draw performance.pdf

What to expect
--------------

**Stars are the pass/fail test.** Bright stars should have unbiased fluxes: -0.1% with a scatter of 1.5% in the reference run. A bias above about 2% means that something is wrong in the installation or the configuration.

Galaxy fluxes are less accurate, for reasons that include the choice of model and the truncation of de Vaucouleurs profiles. The `example's README <https://github.com/astroweaver/the_farmer/blob/main/examples/validation/README.md>`_ lists the expected numbers for each type and explains them, and `expected_performance.pdf <https://github.com/astroweaver/the_farmer/blob/main/examples/validation/expected_performance.pdf>`_ shows the reference run, with example fits and residuals.

``check_catalog.py`` accepts any catalog with sky positions and total fluxes, so you can score another photometry code on the same images.

The simulation has white noise, a constant and exactly known PSF, no sky background, and smooth galaxies. Passing shows that the code works, not how well it will perform on real images.
