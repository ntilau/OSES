"""Command-line interface for the ``rfm`` RFM package.

Usage::

    python -m rfm fit <touchstone.s2p> [options]
    python -m rfm example

The ``fit`` command reads a Touchstone file, applies Vector Fitting to a
selected S-parameter, checks passivity, and reports the result.  The
``example`` command runs the bundled ``rfm.example_usage`` walkthrough.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import rfm


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rfm",
        description="rfm — rational function models: Touchstone I/O, Vector Fitting, passivity",
        epilog="""
Commands:
  fit <file>   Read a Touchstone file, Vector-Fit S21, check passivity
  example      Run the bundled rfm.example_usage walkthrough

Examples:
  python -m rfm fit data/example_model.s2p
  python -m rfm fit measurement.s2p --max-poles 20 --no-passivity
  python -m rfm example
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_fit = sub.add_parser("fit", help="Touchstone -> Vector Fit -> passivity check")
    p_fit.add_argument(
        "touchstone",
        help="Path to a Touchstone (.sNp) file to fit",
    )
    p_fit.add_argument(
        "--port-in", type=int, default=0, help="input port index (default: 0)"
    )
    p_fit.add_argument(
        "--port-out", type=int, default=1, help="output port index (default: 1)"
    )
    p_fit.add_argument(
        "--max-poles", type=int, default=10, help="max poles for Vector Fitting (default: 10)"
    )
    p_fit.add_argument(
        "--subsample", type=int, default=1, help="use every N-th sample (default: 1)"
    )
    p_fit.add_argument(
        "--no-passivity", action="store_true", help="skip the passivity check"
    )

    p_example = sub.add_parser("example", help="run the bundled example walkthrough")

    return parser


def _fit(args: argparse.Namespace) -> None:
    """Read a Touchstone file, Vector-Fit, and check passivity."""
    path = Path(args.touchstone)
    if not path.exists():
        print(f"Touchstone file not found: {path}", file=sys.stderr)
        raise SystemExit(2)

    dum = rfm.read_touchstone(path)
    print(
        f"read {path}: {dum.Nports} ports, {len(dum.f)} frequency points "
        f"({dum.f[0] / 1e9:.2f} GHz to {dum.f[-1] / 1e9:.2f} GHz)"
    )

    s_data = dum.S[args.port_out, args.port_in, :]
    freq_fit = dum.f[:: args.subsample]
    s_fit = s_data[:: args.subsample]

    poles, residues, d_term = rfm.fitting.vector_fit(
        freq_fit, s_fit, max_poles=args.max_poles
    )
    response = rfm.rfm_response(freq_fit, poles, residues, d_term)
    relative_error = (
        np.sqrt(np.mean(np.abs(s_fit - response) ** 2))
        / np.sqrt(np.mean(np.abs(s_fit) ** 2))
    )
    print(
        f"Vector Fit: {len(poles)} poles, "
        f"relative RMS error on S{args.port_out + 1}{args.port_in + 1}: "
        f"{relative_error:.3%}"
    )

    if not args.no_passivity:
        model = rfm.Macromodel(representation="pole-residue")
        model.Nports = dum.Nports
        model.poles = poles
        model.residues = residues
        model.dc_gain = d_term
        is_passive, _ = rfm.validation.check_hamiltonian(model, freq_fit)
        print(f"passivity: {'passive' if is_passive else 'not passive'}")


def _example() -> None:
    """Run the bundled example walkthrough."""
    from rfm import example_usage

    example_usage.main()


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and run the requested command."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "fit":
        _fit(args)
    elif args.command == "example":
        _example()
    else:  # pragma: no cover - argparse enforces a subcommand
        parser.error(f"unknown command {args.command!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
