"""Run The Farmer on the simulated validation field.

Run from this directory, so that Farmer finds config/config.py here:

    python run_farmer.py

Outputs of earlier runs are deleted first: Farmer otherwise reuses the detections
stored in existing bricks, even if the configuration has changed.
"""
import os
import shutil
import time

import farmer
import config as conf      # importing farmer puts config/ on the path


def main():
    start = time.time()
    for path in (conf.PATH_BRICKS, conf.PATH_CATALOGS, conf.PATH_ANCILLARY):
        if os.path.isdir(path):
            shutil.rmtree(path)
    farmer.validate()
    bricks = farmer.build_bricks()
    farmer.detect_sources(brick_ids=bricks, write=True)
    farmer.generate_models(brick_ids=bricks)
    farmer.photometer(brick_ids=bricks)
    farmer.rebuild_mosaic()         # full-field model and residual images
    print(f'Finished bricks {list(map(int, bricks))} in {(time.time() - start) / 60:.1f} min')


if __name__ == '__main__':
    main()
