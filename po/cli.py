"""Command-line interface for the ``po`` near-field to far-field package.

Usage::

    python -m po n2f scalar [options]
    python -m po n2f vector [options]

The ``n2f`` command runs a built-in near-field to far-field transformation
demo using the package's own API (scalar Huygens/Kottler or vector Kottler).
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

import po


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="po",
        description="po — near-field to far-field transformation (Huygens/Kottler)",
        epilog="""
Commands:
  n2f scalar  Run a scalar near-field -> far-field demo (box around an array)
  n2f vector  Run a vector (Kottler) near-field -> far-field demo

Examples:
  python -m po n2f scalar
  python -m po n2f scalar --wl 0.3 --no-plot
  python -m po n2f vector --freq 1e9 --no-plot
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_n2f = sub.add_parser("n2f", help="near-field to far-field demo")
    n2f_sub = p_n2f.add_subparsers(dest="mode", required=True)

    p_scalar = n2f_sub.add_parser("scalar", help="scalar nf2ff demo")
    p_scalar.add_argument(
        "--wl", type=float, default=1.0, help="wavelength (default: 1.0)"
    )
    p_scalar.add_argument(
        "--no-plot", action="store_true", help="disable plotting"
    )

    p_vector = n2f_sub.add_parser("vector", help="vector nf2ff demo")
    p_vector.add_argument(
        "--freq", type=float, default=1e9, help="frequency in Hz (default: 1e9)"
    )
    p_vector.add_argument(
        "--no-plot", action="store_true", help="disable plotting"
    )

    return parser


def _n2f_scalar(args: argparse.Namespace) -> None:
    """Run the scalar near-field to far-field demo."""
    wl = args.wl
    array_pos = po.build_array(wl, 3, 0.5, 3, 0.5)

    # Closed sampling box around the array.
    dims = po.get_box_dim(wl, array_pos, 0.5, 0.25, 0.5)
    box_pos, box_n, dS, _ = po.build_box([1] * 6, *dims, 1, 0, 0)

    # Scalar near field on the box and its normal derivative.
    r_mag, n_dot_r = po.get_box_vectors(array_pos, box_pos, box_n)
    excitation = po.sf_excitations(wl, array_pos, 0, 0)
    psi, del_psi = po.sf_nf_solver(wl, excitation, r_mag, n_dot_r)

    # Far field (phi, theta) and power gain.
    theta = po.deg2rad(np.linspace(0, 90, 181))
    phi = po.deg2rad([0, 90])
    far = po.sf_nf2ff_solver(wl, theta, phi, box_pos, box_n, dS, psi, del_psi)
    gain = po.sf_compute_gain(far)

    print(
        f"po scalar n2f: wl={wl}, far-field shape={far.shape}, "
        f"gain shape={gain.shape}"
    )
    if not args.no_plot and po.plotting is not None:
        po.plotting.sf_plot_ff_cut_planes(far, theta, phi)


def _n2f_vector(args: argparse.Namespace) -> None:
    """Run the vector (Kottler) near-field to far-field demo."""
    freq = args.freq
    z0, k0, _ = po.utils.get_free_space_electrical_params(freq)
    array_pos = po.build_array(1.0, 3, 0.5, 3, 0.5)

    J, M = po.vf_excitations(k0, array_pos, 1.0, 0, 0, 0.0, 0, 0, 0, 0)

    theta = po.deg2rad(np.linspace(0, 90, 19))
    phi = po.deg2rad([0, 45, 90])
    theta_ff, phi_ff = np.meshgrid(theta, phi)

    et_ff, ep_ff = po.vf_direct_ff_solver(
        k0, z0, array_pos, J, M, theta_ff, phi_ff
    )
    gain_t, gain_p = po.vf_compute_gain(z0, et_ff, ep_ff, P=1.0)

    print(
        f"po vector n2f: freq={freq} Hz, et_ff shape={et_ff.shape}, "
        f"gain_t shape={gain_t.shape}"
    )
    if not args.no_plot and po.plotting is not None:
        po.plotting.vf_plot_ff_cut_planes(et_ff, ep_ff, theta, phi)


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and run the requested ``n2f`` demo."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "n2f":
        if args.mode == "scalar":
            _n2f_scalar(args)
        elif args.mode == "vector":
            _n2f_vector(args)
        else:  # pragma: no cover - argparse enforces a mode
            parser.error(f"unknown n2f mode {args.mode!r}")
    else:  # pragma: no cover - argparse enforces a command
        parser.error(f"unknown command {args.command!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
