"""Command-line entry point for the ``rfm`` package.

Run a Touchstone -> Vector Fit workflow::

    python -m rfm fit data/example_model.s2p
    python -m rfm example
"""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
