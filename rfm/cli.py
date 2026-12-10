"""Command-line interface for the ``rfm`` RFM package.

Usage::

    python -m rfm fit <touchstone.s2p> [options]
    python -m rfm convert <touchstone.s2p> [options]
    python -m rfm example

The ``fit`` command reads a Touchstone file, applies Vector Fitting to a
selected S-parameter, checks passivity, and reports the result.  The
``convert`` command reads a Touchstone file, vector-fits a selected
S-parameter into a rational-function macromodel, optionally checks/enforces
passivity, and persists the macromodel (and an optional fitted Touchstone).
The ``example`` command runs the bundled ``rfm.example_usage`` walkthrough.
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
  convert <file>
               Read a Touchstone file, Vector-Fit a selected S-parameter into
               a rational-function macromodel, optionally enforce passivity,
               and persist the model as JSON (and an optional fitted
               TouchStone).
  example      Run the bundled rfm.example_usage walkthrough

Examples:
  python -m rfm fit data/example_model.s2p
  python -m rfm fit measurement.s2p --max-poles 20 --no-passivity
  python -m rfm convert measurement.s2p --out model_rfm.json
  python -m rfm convert measurement.s2p --out model_rfm.json --touchstone-out fitted.s2p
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

    p_convert = sub.add_parser(
        "convert",
        help="Touchstone -> Vector Fit -> persisted RFM macromodel (JSON)",
    )
    p_convert.add_argument(
        "touchstone",
        help="Path to a Touchstone (.sNp) file to convert",
    )
    p_convert.add_argument(
        "--out",
        default=None,
        help="output macromodel JSON path (default: <input stem>_rfm.json "
        "next to the input)",
    )
    p_convert.add_argument(
        "--touchstone-out",
        default=None,
        help="also write the fitted response as a TouchStone (.sNp) file",
    )
    p_convert.add_argument(
        "--port-in", type=int, default=0, help="input port index (default: 0)"
    )
    p_convert.add_argument(
        "--port-out", type=int, default=1, help="output port index (default: 1)"
    )
    p_convert.add_argument(
        "--max-poles", type=int, default=20, help="max poles for Vector Fitting (default: 20)"
    )
    p_convert.add_argument(
        "--subsample", type=int, default=1, help="use every N-th sample (default: 1)"
    )
    p_convert.add_argument(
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


def _relative_rms(reference: np.ndarray, fitted: np.ndarray) -> float:
    return float(
        np.sqrt(np.mean(np.abs(reference - fitted) ** 2))
        / np.sqrt(np.mean(np.abs(reference) ** 2))
    )


def _convert(args: argparse.Namespace) -> None:
    """Read a Touchstone file, Vector-Fit, and persist an RFM macromodel."""
    path = Path(args.touchstone)
    if not path.exists():
        print(f"Touchstone file not found: {path}", file=sys.stderr)
        raise SystemExit(2)

    dum = rfm.read_touchstone(path)
    nports = int(dum.Nports)
    if not (0 <= args.port_in < nports) or not (0 <= args.port_out < nports):
        print(
            f"port indices out of range for {nports}-port file "
            f"({path}): --port-in {args.port_in}, --port-out {args.port_out}",
            file=sys.stderr,
        )
        raise SystemExit(2)

    print(
        f"read {path}: {nports} ports, {len(dum.f)} frequency points "
        f"({dum.f[0] / 1e9:.2f} GHz to {dum.f[-1] / 1e9:.2f} GHz)"
    )

    s_data = dum.S[args.port_out, args.port_in, :]
    freq_fit = dum.f[:: args.subsample]
    s_fit = s_data[:: args.subsample]

    poles, residues, d_term = rfm.vector_fit(
        freq_fit, s_fit, max_poles=args.max_poles
    )
    response = rfm.rfm_response(freq_fit, poles, residues, d_term)
    relative_error = _relative_rms(s_fit, response)
    print(
        f"Vector Fit: {len(poles)} poles, "
        f"relative RMS error on S{args.port_out + 1}{args.port_in + 1}: "
        f"{relative_error:.3%}"
    )

    model = rfm.Macromodel(representation="pole-residue")
    model.Nports = nports
    model.poles = poles
    model.residues = residues
    model.dc_gain = d_term

    passive = None
    if not args.no_passivity:
        passive, _ = rfm.validation.check_hamiltonian(model, freq_fit)
        print(f"passivity: {'passive' if passive else 'not passive'}")

    out = Path(args.out) if args.out else path.parent / (path.stem + "_rfm.json")
    rfm.export_rfm_model(
        model,
        out,
        metadata={
            "source": str(path),
            "s_parameter": f"S{args.port_out + 1}{args.port_in + 1}",
            "max_poles": args.max_poles,
            "relative_rms_error": relative_error,
            "passive": passive,
        },
    )
    print(f"wrote macromodel: {out}")

    if args.touchstone_out:
        rfm.export_rfm_touchstone(
            model, freq_fit, args.touchstone_out,
            s_param_index=(args.port_out + 1, args.port_in + 1),
        )
        print(f"wrote fitted TouchStone: {args.touchstone_out}")


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and run the requested command."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "fit":
        _fit(args)
    elif args.command == "convert":
        _convert(args)
    elif args.command == "example":
        _example()
    else:  # pragma: no cover - argparse enforces a subcommand
        parser.error(f"unknown command {args.command!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
