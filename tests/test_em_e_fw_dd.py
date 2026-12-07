"""Tests for the ``em_e_fw_dd`` domain-decomposition solver policy."""

from __future__ import annotations

import numpy as np
import pytest

from fe.core.assemblers import assemble_em_e_fw, assemble_em_e_fw_dd
from fe.core.multigrid import SolverOptions

#: Oblique incidence (normal incidence gives a zero RHS through
#: ``einc_face_vector``, which would make the solve trivial).
INCIDENCE = dict(
    e_inc=(np.sqrt(3.0) / 2.0, 0.0, -0.5),
    k_inc=(0.5, 0.0, np.sqrt(3.0) / 2.0),
)


def test_incident_wave_multigrid_matches_direct(box_mesh):
    """GMRES-MG reproduces the direct incident-wave solve.

    With no waveports the DD path has nothing to partition, so it falls back
    to ``em_e_fw``'s full-system solve.  The p-levels span the global vector
    DOFs and ``solver_stats`` reports them.
    """
    direct = assemble_em_e_fw_dd(box_mesh, 10e9, 2, **INCIDENCE)
    options = SolverOptions(
        method="gmres", preconditioner="mg", tol=1e-10, min_dof=0
    )
    mg = assemble_em_e_fw_dd(box_mesh, 10e9, 2, solver=options, **INCIDENCE)

    assert direct.solver_stats["method"] == "direct"
    assert mg.solver_stats["method"] == "gmres"
    assert mg.solver_stats["preconditioner"] == "mg"
    assert mg.solver_stats["converged"]
    # Vector-only nested levels: order 2 then order 1.
    assert len(mg.solver_stats["levels"]) == 2
    assert mg.solver_stats["levels"][0] == direct.dofnum
    np.testing.assert_allclose(mg.Sol, direct.Sol, rtol=1e-8, atol=1e-12)


def test_incident_wave_fallback_matches_em_e_fw(box_mesh):
    """The DD fallback applies the same Dirichlet treatment as ``em_e_fw``.

    Before the solver-policy integration the incident fallback solved the raw
    matrix (singular on the Dirichlet rows) and then discarded the solution
    through ``_extract_solution_full``.
    """
    dd = assemble_em_e_fw_dd(box_mesh, 10e9, 2, **INCIDENCE)
    ref = assemble_em_e_fw(box_mesh, 10e9, 2, **INCIDENCE)
    assert np.any(dd.Sol != 0)
    np.testing.assert_allclose(dd.Sol, ref.Sol, rtol=1e-10, atol=1e-12)


@pytest.mark.tetgen
def test_wr90_reduced_fallback_matches_em_e_fw():
    """``n_dd == 1`` solves the same reduced system as ``em_e_fw``."""
    from pathlib import Path

    from fe.mesh.mesh3d import mesh3d_from_poly

    repo = Path(__file__).resolve().parents[1]
    mesh = mesh3d_from_poly(repo / "data" / "WR90.poly")
    mesh.build_topology()

    ref = assemble_em_e_fw(mesh, 1e10, 1)
    dd = assemble_em_e_fw_dd(mesh, 1e10, 1, n_dd=1)

    assert dd.solver_stats["method"] == "direct"
    np.testing.assert_allclose(dd.S, ref.S, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(dd.Sol, ref.Sol, rtol=1e-12, atol=1e-14)


@pytest.mark.tetgen
def test_wr90_dd_schur_matches_em_e_fw():
    """``n_dd > 1`` solves via Schur-complement DD and matches ``em_e_fw``."""
    from pathlib import Path

    from fe.mesh.mesh3d import mesh3d_from_poly

    repo = Path(__file__).resolve().parents[1]
    mesh = mesh3d_from_poly(repo / "data" / "WR90.poly")
    mesh.build_topology()

    ref = assemble_em_e_fw(mesh, 1e10, 1)
    dd = assemble_em_e_fw_dd(mesh, 1e10, 1, n_dd=2, preconditioner="direct")

    assert dd.solver_stats["method"] == "dd_schur"
    np.testing.assert_allclose(dd.S, ref.S, rtol=1e-12, atol=1e-14)
    # Schur-complement elimination changes floating-point roundoff vs the
    # monolithic direct solve; modal reconstruction amplifies it slightly.
    np.testing.assert_allclose(dd.Sol, ref.Sol, rtol=1e-10, atol=1e-12)


@pytest.mark.tetgen
def test_wr90_dd_gs_matches_em_e_fw():
    """``n_dd > 1`` with GS interface preconditioner matches ``em_e_fw``."""
    from pathlib import Path

    from fe.mesh.mesh3d import mesh3d_from_poly

    repo = Path(__file__).resolve().parents[1]
    mesh = mesh3d_from_poly(repo / "data" / "WR90.poly")
    mesh.build_topology()

    ref = assemble_em_e_fw(mesh, 1e10, 1)
    dd = assemble_em_e_fw_dd(mesh, 1e10, 1, n_dd=2, preconditioner="gs")

    assert dd.solver_stats["method"] == "dd_schur"
    np.testing.assert_allclose(dd.S, ref.S, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(dd.Sol, ref.Sol, rtol=1e-10, atol=1e-12)


@pytest.mark.tetgen
def test_wr90_dd_jacobi_matches_em_e_fw():
    """``n_dd > 1`` with Jacobi interface preconditioner matches ``em_e_fw``."""
    from pathlib import Path

    from fe.mesh.mesh3d import mesh3d_from_poly

    repo = Path(__file__).resolve().parents[1]
    mesh = mesh3d_from_poly(repo / "data" / "WR90.poly")
    mesh.build_topology()

    ref = assemble_em_e_fw(mesh, 1e10, 1)
    dd = assemble_em_e_fw_dd(mesh, 1e10, 1, n_dd=2, preconditioner="jacobi")

    assert dd.solver_stats["method"] == "dd_schur"
    np.testing.assert_allclose(dd.S, ref.S, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(dd.Sol, ref.Sol, rtol=1e-10, atol=1e-12)


@pytest.mark.tetgen
def test_wr90_p2_reduced_multigrid_levels():
    """The reduced system's levels match ``em_e_fw``'s and MG reproduces it."""
    from pathlib import Path

    from fe.mesh.mesh3d import mesh3d_from_poly

    repo = Path(__file__).resolve().parents[1]
    mesh = mesh3d_from_poly(repo / "data" / "WR90.poly")
    mesh.build_topology()

    ref = assemble_em_e_fw(mesh, 1e10, 2)
    options = SolverOptions(
        method="gmres", preconditioner="mg", tol=1e-9, min_dof=0
    )
    dd = assemble_em_e_fw_dd(mesh, 1e10, 2, n_dd=1, solver=options)

    assert dd.solver_stats["preconditioner"] == "mg"
    assert dd.solver_stats["converged"]
    assert dd.solver_stats["levels"] == [11608, 1938]
    np.testing.assert_allclose(dd.S, ref.S, atol=1e-7)


@pytest.mark.tetgen
def test_wr90_dd_krylov_matches_em_e_fw_and_gs_beats_jacobi():
    """Robin-preconditioned GMRES matches ``em_e_fw``; GS beats Jacobi.

    The solve runs on the exact reduced operator; only the block preconditioner
    carries the Robin-TC regularisation (``alpha = -j*k0``).  Block-Gauss-Seidel
    should need no more iterations than block-Jacobi.
    """
    from pathlib import Path

    from fe.mesh.mesh3d import mesh3d_from_poly

    repo = Path(__file__).resolve().parents[1]
    mesh = mesh3d_from_poly(repo / "data" / "WR90.poly")
    mesh.build_topology()

    ref = assemble_em_e_fw(mesh, 1e10, 1)
    opts = SolverOptions(method="gmres", tol=1e-8, min_dof=0)

    jacobi = assemble_em_e_fw_dd(
        mesh, 1e10, 1, n_dd=2, preconditioner="dd_jacobi", solver=opts
    )
    gs = assemble_em_e_fw_dd(
        mesh, 1e10, 1, n_dd=2, preconditioner="dd_gs", solver=opts
    )

    for dd in (jacobi, gs):
        assert dd.solver_stats["method"] == "dd_krylov"
        assert dd.solver_stats["converged"]
        assert not dd.solver_stats["used_direct"]
        np.testing.assert_allclose(dd.S, ref.S, rtol=1e-6, atol=1e-8)
        # Sol has many small components; compare with a small absolute floor.
        np.testing.assert_allclose(dd.Sol, ref.Sol, rtol=1e-4, atol=1e-6)

    assert gs.solver_stats["iterations"] <= jacobi.solver_stats["iterations"]


@pytest.mark.tetgen
def test_wr90_dd_krylov_default_tolerance_is_paper_epsilon():
    """With no explicit solver the Krylov path uses the default ``epsilon = 1e-3``."""
    from pathlib import Path

    from fe.mesh.mesh3d import mesh3d_from_poly

    repo = Path(__file__).resolve().parents[1]
    mesh = mesh3d_from_poly(repo / "data" / "WR90.poly")
    mesh.build_topology()

    dd = assemble_em_e_fw_dd(
        mesh, 1e10, 1, n_dd=2, preconditioner="dd_gs"
    )
    assert dd.solver_stats["tol"] == pytest.approx(1e-3)
    assert dd.solver_stats["converged"]
    assert not dd.solver_stats["used_direct"]


@pytest.mark.tetgen
@pytest.mark.slow
def test_wr90_p2_dd_krylov_default_is_bounded_and_matches():
    """Order-2 Robin-preconditioned GMRES converges quickly at the default tol.

    Guards the default block-GS preconditioner: block-Jacobi stagnates on some
    port excitations at order 2 and can exhaust the whole iteration budget.
    """
    from pathlib import Path

    from fe.mesh.mesh3d import mesh3d_from_poly

    repo = Path(__file__).resolve().parents[1]
    mesh = mesh3d_from_poly(repo / "data" / "WR90.poly")
    mesh.build_topology()

    ref = assemble_em_e_fw(mesh, 1e10, 2)
    dd = assemble_em_e_fw_dd(mesh, 1e10, 2, n_dd=2)

    stats = dd.solver_stats
    assert stats["method"] == "dd_krylov"
    assert stats["preconditioner"] == "dd_gs"
    assert stats["converged"]
    assert not stats["used_direct"]
    # Well under the default budget; a Jacobi regression costs thousands.
    assert stats["iterations"] < 600
    np.testing.assert_allclose(dd.S, ref.S, rtol=5e-3, atol=5e-3)


@pytest.mark.tetgen
def test_wr90_dd_mixed_precision_matches_double_precision():
    """``mxd`` factors in single precision and refines back to double.

    The Krylov path matches its double-precision counterpart to the GMRES
    tolerance; the direct Schur path matches to the iterative-refinement
    tolerance, which is far below the single-precision factorisation error.
    """
    from pathlib import Path

    from fe.mesh.mesh3d import mesh3d_from_poly

    repo = Path(__file__).resolve().parents[1]
    mesh = mesh3d_from_poly(repo / "data" / "WR90.poly")
    mesh.build_topology()

    opts = SolverOptions(method="gmres", tol=1e-8, min_dof=0)
    for pc, rtol, atol in (("dd_gs", 1e-6, 1e-8), ("gs", 1e-9, 1e-11)):
        dp = assemble_em_e_fw_dd(
            mesh, 1e10, 1, n_dd=2, preconditioner=pc, solver=opts
        )
        mx = assemble_em_e_fw_dd(
            mesh, 1e10, 1, n_dd=2, preconditioner=pc, solver=opts, mxd=True
        )
        assert dp.solver_stats["mxd"] is False
        assert mx.solver_stats["mxd"] is True
        np.testing.assert_allclose(mx.S, dp.S, rtol=rtol, atol=atol)
        np.testing.assert_allclose(mx.Sol, dp.Sol, rtol=1e-6, atol=1e-8)


@pytest.mark.tetgen
@pytest.mark.slow
def test_wr90_p2_dd_mixed_precision_matches_double_precision():
    """``+mxd`` also recovers double precision at order 2."""
    from pathlib import Path

    from fe.mesh.mesh3d import mesh3d_from_poly

    repo = Path(__file__).resolve().parents[1]
    mesh = mesh3d_from_poly(repo / "data" / "WR90.poly")
    mesh.build_topology()

    opts = SolverOptions(method="gmres", tol=1e-8, min_dof=0)
    for pc, rtol, atol in (("dd_gs", 1e-5, 1e-7), ("gs", 1e-8, 1e-10)):
        dp = assemble_em_e_fw_dd(
            mesh, 1e10, 2, n_dd=2, preconditioner=pc, solver=opts
        )
        mx = assemble_em_e_fw_dd(
            mesh, 1e10, 2, n_dd=2, preconditioner=pc, solver=opts, mxd=True
        )
        assert mx.solver_stats["mxd"] is True
        np.testing.assert_allclose(mx.S, dp.S, rtol=rtol, atol=atol)


@pytest.mark.tetgen
@pytest.mark.slow
def test_wr90_p2_dd_schur_matches_direct():
    """``n_dd > 1`` DD matches direct ``em_e_fw`` at order 2.

    The DD Schur solve uses direct subdomain factorisations and a direct
    Schur-system solve regardless of the passed ``solver`` option; results
    match the plain ``em_e_fw`` solve.
    """
    from pathlib import Path

    from fe.mesh.mesh3d import mesh3d_from_poly

    repo = Path(__file__).resolve().parents[1]
    mesh = mesh3d_from_poly(repo / "data" / "WR90.poly")
    mesh.build_topology()

    ref = assemble_em_e_fw(mesh, 1e10, 2)
    options = SolverOptions(
        method="gmres", preconditioner="mg", tol=1e-9, min_dof=0
    )
    dd = assemble_em_e_fw_dd(
        mesh, 1e10, 2, n_dd=2, preconditioner="direct", solver=options
    )

    assert dd.solver_stats["method"] == "dd_schur"
    np.testing.assert_allclose(dd.S, ref.S, atol=1e-7)
    # Order 2 has many more DOFs, so Schur roundoff accumulates more than at
    # order 1; a looser relative tolerance accommodates it.
    np.testing.assert_allclose(dd.Sol, ref.Sol, rtol=1e-8, atol=1e-11)
