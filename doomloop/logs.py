"""Logging setup shared by the command-line scripts (run.py, pm.py, trade.py).

Library modules only call logging.getLogger(__name__); the scripts decide the level and format.
Reports meant to be read (PM sheet, blotter) are still printed to stdout; diagnostics
(progress, stale or failed sources, data checks) go through logging to stderr.
"""
from __future__ import annotations

import logging


def setup(verbose: bool = False, quiet: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.WARNING if quiet else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S", force=True)
    for noisy in ("urllib3", "matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
