"""Command-line entry point for the ``po`` package.

Run a near-field to far-field demo::

    python -m po n2f scalar
    python -m po n2f vector
"""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
