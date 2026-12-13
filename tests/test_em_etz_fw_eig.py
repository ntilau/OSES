"""Tests for the 2D cross-section eigenmode assembler.

These pin the bookkeeping -- DOF counts, the shift, the free sets, the guards --
and the parity with the ``em_e_fw`` waveport formulation: the Zhu-Cangellaris
Schur complement, the ascending-cutoff selection, the B-orthonormalized mode
vectors and the sweep tracking.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.linalg

from fe.core.assemblers import assemble_em_etz_fw_eig
from fe.core.assemblers.em_etz_fw_eig import (
    _bc_type_map,
    _dirichlet_dofs,
    _dirichlet_node_dofs,
)
from fe.core.assemblers.port_pencil import (
    _port_reduced_pencil,
    postprocess_modes,
)
from fe.mesh.mesh2d import Mesh2D, mesh_from_poly
from fe.mesh.poly_header import Boundary

PY_DIR = Path(__file__).resolve().parents[1]
REPO = PY_DIR


def _square_mesh() -> Mesh2D:
    """A unit square split into two triangles, both vacuum."""
    nodes = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]
    )
    mesh = Mesh2D(
        nodes=nodes,
        faces=np.array([[0, 1, 2], [1, 2, 3]]),
        face_labels=np.ones(2, dtype=np.int64),
        edges=np.array([[0, 1], [1, 3], [2, 3], [0, 2]]),
        edge_labels=np.array([1, 1, 0, 0], dtype=np.uint64),
        n_boundary_edges=4,
    )
    mesh.normalize_order()
    mesh.build_2d_edge_connectivity()
    return mesh


def _reduced_pencil(system):
    """Rebuild the edge-only pencil ``(A_tt, B_schur)`` from a solved system."""
    fv, fs = system.free_edges, system.free_nodes
    numt, numz = fv.size, fs.size
    tmpA = np.zeros((numt + numz, numt + numz), dtype=complex)
    tmpB = np.zeros_like(tmpA)
    tmpA[:numt, :numt] = (
        system.St[fv][:, fv] - system.kk * system.Tt[fv][:, fv]
    ).toarray()
    tmpB[:numt, :numt] = system.Tt2[fv][:, fv].toarray()
    if numz:
        Gf = system.G[fv][:, fs].toarray()
        tmpB[:numt, numt:] = Gf
        tmpB[numt:, :numt] = Gf.T
        tmpB[numt:, numt:] = (
            system.Sz[fs][:, fs] - system.kk * system.Tz[fs][:, fs]
        ).toarray()
    return _port_reduced_pencil(tmpA, tmpB, numt, numz)


# ── bookkeeping ─────────────────────────────────────────────────────────────


@pytest.mark.triangle
def test_wr90_tl_dof_bookkeeping() -> None:
    mesh = mesh_from_poly(REPO / "data" / "WR90_TL.poly")
    system = assemble_em_etz_fw_eig(mesh, 10e9, 2, solve=False)
    # p=2 on this cross-section: 26 H(curl) DOFs, of which the PEC boundary
    # (6 mesh edges, 2 levels each) removes 12.  Scalar: 15 DOFs, of which the
    # PEC edges constrain both vertices and the edge-interior level (12).
    assert system.n_edge_dofs == 26
    assert system.free_edges.size == 14
    assert system.n_node_dofs == 15
    assert system.free_nodes.size == 3
    assert system.dirichlet_nodes.size == 12
    assert system.dof == 41
    # k0 = 2 pi f / c0 with the reference constants.
    assert system.k0 == pytest.approx(2 * np.pi * 10e9 / 299792458.0)
    assert system.k0 == pytest.approx(209.5845, rel=1e-6)
    # Vacuum and the waveport default shift: -k0^2 * epsr_max * mur_max.
    assert system.shift == pytest.approx(-system.k0**2)


def test_bc_type_map_last_label_wins() -> None:
    types = _bc_type_map(
        [
            Boundary("a", 1, "PerfectE"),
            Boundary("b", 2, "PerfectH"),
            Boundary("c", 1, "WavePort"),
        ]
    )
    assert types == {1: "WavePort", 2: "PerfectH"}


def test_dirichlet_dofs_use_the_reference_level_numbering() -> None:
    mesh = _square_mesh()
    # Edges 0 (0,1) and 1 (1,3) are PerfectE; ``order`` copies of each are
    # constrained at ``lev * nMeshEdges + edge``.
    assert set(_dirichlet_dofs(mesh, 1, {1: "PerfectE"}).tolist()) == {0, 1}
    assert set(_dirichlet_dofs(mesh, 2, {1: "PerfectE"}).tolist()) == {
        0,
        1,
        mesh.n_edges,
        mesh.n_edges + 1,
    }
    assert _dirichlet_dofs(mesh, 1, {2: "PerfectE"}).size == 0


def test_dirichlet_node_dofs_cover_vertices_and_edge_interiors() -> None:
    mesh = _square_mesh()
    # Order 1 consists of the vertex DOFs only.
    assert set(_dirichlet_node_dofs(mesh, 1, {1: "PerfectE"}).tolist()) == {
        0,
        1,
        3,
    }
    # Order 2 adds one edge-interior level: n_nodes + edge_id.
    assert set(_dirichlet_node_dofs(mesh, 2, {1: "PerfectE"}).tolist()) == {
        0,
        1,
        3,
        mesh.n_nodes,
        mesh.n_nodes + 1,
    }
    # Order 3 adds a second level, but never the face-interior DOFs.
    order3 = set(_dirichlet_node_dofs(mesh, 3, {1: "PerfectE"}).tolist())
    face_dofs = {
        mesh.n_nodes + 2 * mesh.n_edges + face_id
        for face_id in range(mesh.n_faces)
    }
    assert order3 == {
        0,
        1,
        3,
        mesh.n_nodes,
        mesh.n_nodes + 1,
        mesh.n_nodes + mesh.n_edges,
        mesh.n_nodes + mesh.n_edges + 1,
    }
    assert order3.isdisjoint(face_dofs)
    assert _dirichlet_node_dofs(mesh, 2, {2: "PerfectE"}).size == 0


# ── guards ──────────────────────────────────────────────────────────────────


def test_rejects_3d_meshes_with_the_reference_message() -> None:
    mesh = SimpleNamespace(n_tetras=4)
    with pytest.raises(RuntimeError) as caught:
        assemble_em_etz_fw_eig(mesh, 1e9)
    assert str(caught.value) == (
        "em_etz_fw_eig requires a 2D cross-section mesh "
        "(use +formula em_e_fw for 3D)"
    )


def test_rejects_waveport_models_with_the_reference_message() -> None:
    mesh = _square_mesh()
    mesh.boundaries = [Boundary("Port", 11, "WavePort", 5)]
    with pytest.raises(RuntimeError) as caught:
        assemble_em_etz_fw_eig(mesh, 1e9)
    assert str(caught.value) == (
        "em_etz_fw_eig does not support models with waveport boundaries; "
        "use +formula em_ez_fw for driven 2D waveport simulation"
    )


def test_order_four_assembles_with_the_shared_port_basis() -> None:
    # quad(5) reuses the 64-point Gauss rule, so p=4 is reachable; the port
    # eigenproblem shares the H(curl) face basis with the volume element.
    mesh = _square_mesh()
    system = assemble_em_etz_fw_eig(mesh, 1e9, 4, solve=False)
    assert system.St.shape == (44, 44)
    assert system.G.shape == (44, 25)
    assert system.Sz.shape == (25, 25)


def test_order_five_is_beyond_the_dof_ceiling() -> None:
    mesh = _square_mesh()
    with pytest.raises(ValueError, match="order 5 not yet implemented"):
        assemble_em_etz_fw_eig(mesh, 1e9, 5)


def test_solve_false_returns_the_unsolved_system() -> None:
    mesh = _square_mesh()
    system = assemble_em_etz_fw_eig(mesh, 1e9, 2, solve=False)
    assert system.n_modes == 0
    assert system.mode_beta.size == 0
    assert system.mode_vec.size == 0
    assert system.St.shape == (system.n_edge_dofs, system.n_edge_dofs)
    assert system.G.shape == (system.n_edge_dofs, system.n_node_dofs)
    assert system.S is None


# ── post-processing (shared with the waveport) ──────────────────────────────


def test_postprocess_keeps_physical_modes_in_ascending_cutoff_order() -> None:
    kk = 100.0
    # kc^2 = kk + lam: 50, 80, 140 are physical; -50 is not.
    lam = np.array([-50.0, -20.0, 40.0, -150.0], dtype=complex)
    vectors = np.eye(4, dtype=complex)
    beta, _, _ = postprocess_modes(
        kk, 10.0, lam, vectors, lambda x: x, nmodes=5
    )
    np.testing.assert_allclose(np.real(beta), [np.sqrt(50.0), np.sqrt(20.0), 0.0])
    assert beta[2] == pytest.approx(1j * np.sqrt(40.0))
    assert beta.size == 3


def test_postprocess_truncates_to_n_modes() -> None:
    kk = 100.0
    lam = np.array([-50.0, -20.0, 40.0], dtype=complex)
    beta, mode_vec, _ = postprocess_modes(
        kk, 10.0, lam, np.eye(3, dtype=complex), lambda x: x, nmodes=2
    )
    np.testing.assert_allclose(np.real(beta), [np.sqrt(50.0), np.sqrt(20.0)])
    assert mode_vec.shape == (3, 2)


def test_postprocess_b_orthonormalizes_and_pivots_signs() -> None:
    kk = 100.0
    lam = np.array([-50.0, -20.0], dtype=complex)
    B = np.diag([2.0, 3.0, 4.0]).astype(complex)
    # A non-trivial combination, so the Gram matrix is non-diagonal.
    vectors = np.array(
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=complex
    )
    beta, mode_vec, mode_vecf = postprocess_modes(
        kk, 10.0, lam, vectors, lambda x: B @ x, nmodes=2
    )
    np.testing.assert_allclose(
        mode_vec.T @ B @ mode_vec, np.eye(2), atol=1e-12
    )
    assert mode_vec.shape == mode_vecf.shape == (3, 2)
    for m in range(2):
        pivot = int(np.argmax(np.abs(mode_vec[:, m].real)))
        assert mode_vec[pivot, m].real >= 0.0
    assert beta.size == 2


def test_postprocess_tracks_previous_modes_by_nearest_beta() -> None:
    kk = 100.0
    lam = np.array([-50.0, -20.0, 40.0], dtype=complex)
    vectors = np.eye(3, dtype=complex)
    base, _, _ = postprocess_modes(kk, 10.0, lam, vectors, lambda x: x, nmodes=3)
    prev = base[[2, 0, 1]]
    tracked, _, _ = postprocess_modes(
        kk, 10.0, lam, vectors, lambda x: x, nmodes=3, prev_beta=prev
    )
    np.testing.assert_allclose(tracked, prev)


# ── parity with the waveport formulation ────────────────────────────────────


@pytest.mark.triangle
def test_mode_vectors_are_b_orthonormal() -> None:
    mesh = mesh_from_poly(REPO / "data" / "WR90_TL.poly")
    system = assemble_em_etz_fw_eig(mesh, 10e9, 2)
    _, B_schur = _reduced_pencil(system)
    np.testing.assert_allclose(
        system.mode_vec.T @ B_schur @ system.mode_vec,
        np.eye(system.n_modes),
        atol=1e-10,
    )


@pytest.mark.triangle
def test_schur_complement_matches_the_full_block_pencil() -> None:
    """The reduced pencil's spectrum equals the full pencil's finite part."""
    mesh = mesh_from_poly(REPO / "data" / "WR90_TL.poly")
    system = assemble_em_etz_fw_eig(mesh, 10e9, 2)
    fv, fs = system.free_edges, system.free_nodes
    numt, numz = fv.size, fs.size
    A_tt, B_schur = _reduced_pencil(system)
    Gf = system.G[fv][:, fs].toarray()
    D = (
        system.Sz[fs][:, fs] - system.kk * system.Tz[fs][:, fs]
    ).toarray()
    # [[A_tt, 0], [G^T, D]] x = lam [[Tt2, G], [0, 0]] x  ->  A_tt v = lam B_schur v
    left = np.block(
        [[A_tt, np.zeros((numt, numz), complex)], [Gf.T, D]]
    )
    right = np.block(
        [[B_schur + Gf @ np.linalg.solve(D, Gf.T), Gf],
         [np.zeros((numz, numt + numz), complex)]]
    )
    alpha, beta = scipy.linalg.eig(
        left, right, homogeneous_eigvals=True
    )[0]
    finite = alpha[np.abs(beta) > 1e-10 * np.max(np.abs(alpha))] / beta[
        np.abs(beta) > 1e-10 * np.max(np.abs(alpha))
    ]
    reduced = scipy.linalg.eigvals(A_tt, B_schur)
    # Every reduced eigenvalue is a finite eigenvalue of the full pencil.
    for value in reduced:
        assert np.min(np.abs(finite - value)) < 1e-6 * max(1.0, abs(value))


@pytest.mark.triangle
def test_modes_satisfy_the_propagation_relation() -> None:
    mesh = mesh_from_poly(REPO / "data" / "WR90_TL.poly")
    system = assemble_em_etz_fw_eig(mesh, 10e9, 2)
    np.testing.assert_allclose(
        system.kc**2,
        np.abs(system.k0**2 - system.mode_beta**2),
        rtol=1e-10,
    )
    kc2 = np.real(system.k0**2 + (-system.mode_beta**2))
    assert np.all(np.diff(kc2) >= -1e-9)


# ── solver paths ────────────────────────────────────────────────────────────


@pytest.mark.triangle
def test_arpack_path_matches_dense() -> None:
    """ARPACK (with dense fallback) and the dense generalized solve agree."""
    mesh = mesh_from_poly(REPO / "data" / "WR90_TL.poly")
    dense = assemble_em_etz_fw_eig(mesh, 10e9, 3, solver="dense")
    arpack = assemble_em_etz_fw_eig(mesh, 10e9, 3, solver="arpack")
    # WR90_TL is small (79 dofs at order 3, below the 3000 block-sparse
    # threshold): the dense path is exact QZ, the ARPACK path falls back to it
    # when shift-invert does not converge.  Either way the betas must agree.
    assert dense.solver == "dense"
    assert arpack.solver in ("arpack", "dense")
    np.testing.assert_allclose(
        arpack.mode_beta, dense.mode_beta, rtol=1e-8, atol=1e-8
    )


@pytest.mark.triangle
def test_arnoldi_is_a_deprecated_arpack_alias() -> None:
    mesh = mesh_from_poly(REPO / "data" / "WR90_TL.poly")
    arpack = assemble_em_etz_fw_eig(mesh, 10e9, 3, solver="arpack")
    arnoldi = assemble_em_etz_fw_eig(mesh, 10e9, 3, solver="arnoldi")
    # "arnoldi" is a deprecated alias for "arpack": both run shift-invert ARPACK
    # with the same dense fallback, so the modes agree (the solver label
    # depends on whether ARPACK converged on this small problem).
    assert arnoldi.solver in ("arpack", "dense")
    assert arpack.solver in ("arpack", "dense")
    np.testing.assert_allclose(
        arnoldi.mode_beta, arpack.mode_beta, rtol=1e-8, atol=1e-8
    )


# ── user-facing controls ────────────────────────────────────────────────────


@pytest.mark.triangle
def test_n_modes_overrides_the_default_count() -> None:
    mesh = mesh_from_poly(REPO / "data" / "WR90_TL.poly")
    default = assemble_em_etz_fw_eig(mesh, 10e9, 2)
    # At 10 GHz in vacuum-filled WR90 only TE10 propagates (kc^2 < kk), so the
    # default request for 5 modes is clamped to the single physical mode.
    assert default.n_modes == 1
    limited = assemble_em_etz_fw_eig(mesh, 10e9, 2, n_modes=2)
    assert limited.n_modes == 1  # clamped to the available physical modes
    # The limited result is the TE10-first prefix of the default selection.
    np.testing.assert_allclose(limited.mode_beta, default.mode_beta[:1])


@pytest.mark.triangle
def test_n_modes_is_clamped_to_valid_range() -> None:
    """``n_modes`` above the number of propagating modes is clamped; zero falls back to the default."""
    mesh = mesh_from_poly(REPO / "data" / "WR90_TL.poly")
    default = assemble_em_etz_fw_eig(mesh, 10e9, 2)
    numtot = default.free_edges.size + default.free_nodes.size
    fallback = assemble_em_etz_fw_eig(mesh, 10e9, 2, n_modes=0)
    assert fallback.n_modes == default.n_modes
    oversized = assemble_em_etz_fw_eig(mesh, 10e9, 2, n_modes=1000)
    # Clamped to every propagating mode the pencil has (kc^2 < kk, i.e. lambda
    # < 0), never more than numtot.
    A_tt, B_schur = _reduced_pencil(default)
    lam = scipy.linalg.eigvals(A_tt, B_schur)
    n_physical = int(np.count_nonzero(np.real(lam) < 0.0))
    assert default.n_modes == min(5, numtot, n_physical)
    assert oversized.n_modes == n_physical <= numtot


@pytest.mark.triangle
def test_custom_shift_overrides_the_cross_section_default() -> None:
    mesh = mesh_from_poly(REPO / "data" / "WR90_TL.poly")
    default = assemble_em_etz_fw_eig(mesh, 10e9, 2)
    # Cross-section default shift is -k0^2 (the TEM-like mode sits at
    # lambda = -kk = -k0^2).
    assert default.shift == pytest.approx(-default.k0**2)
    shifted = assemble_em_etz_fw_eig(mesh, 10e9, 2, shift=-50.0)
    assert shifted.shift == pytest.approx(-50.0)


def test_zero_shift_is_rejected() -> None:
    mesh = _square_mesh()
    with pytest.raises(ValueError, match="shift must be non-zero"):
        assemble_em_etz_fw_eig(mesh, 1e9, 2, shift=0.0)


@pytest.mark.triangle
def test_prev_beta_tracks_a_sweep() -> None:
    """``prev_beta`` preserves the previous frequency's mode order."""
    mesh = mesh_from_poly(REPO / "data" / "WR90_TL.poly")
    base = assemble_em_etz_fw_eig(mesh, 10e9, 2)
    # At 10 GHz only TE10 propagates; reverse whatever modes exist.
    permutation = np.arange(base.n_modes - 1, -1, -1)
    prev = base.mode_beta[permutation]
    tracked = assemble_em_etz_fw_eig(mesh, 10e9, 2, prev_beta=prev)
    np.testing.assert_allclose(tracked.mode_beta, prev, atol=1e-10)


@pytest.mark.triangle
def test_ortho_flag_is_a_no_op() -> None:
    mesh = mesh_from_poly(REPO / "data" / "WR90_TL.poly")
    ortho_on = assemble_em_etz_fw_eig(mesh, 10e9, 2, ortho=True)
    ortho_off = assemble_em_etz_fw_eig(mesh, 10e9, 2, ortho=False)
    np.testing.assert_array_equal(ortho_on.mode_beta, ortho_off.mode_beta)


def test_unknown_solver_raises() -> None:
    """An unknown ``solver`` value raises ``ValueError``."""
    mesh = _square_mesh()
    with pytest.raises(ValueError, match="unknown solver"):
        assemble_em_etz_fw_eig(mesh, 1e9, 2, solver="bogus")


# ── multilevel solver ───────────────────────────────────────────────────────


def test_multilevel_levels_are_nested_prefixes() -> None:
    """``nested_level_indices(kind="vector")`` returns finest-first position
    arrays that are nested prefixes of ``arange(numt)``."""
    from fe.core.multigrid import nested_level_indices

    mesh = _square_mesh()
    free_v = np.arange(mesh.n_edges, dtype=np.int64)
    positions = nested_level_indices(mesh, 2, free_v, kind="vector", port_count=0)
    assert len(positions) >= 2  # order 2 -> at least 2 levels
    # Finest first: the finest level is all free DOFs.
    assert np.array_equal(positions[0], np.arange(free_v.size))
    # Every level is a prefix ``arange(k)``; sizes strictly decrease coarsest-ward.
    sizes = [int(p.size) for p in positions]
    assert sizes == sorted(sizes, reverse=True)
    for pos in positions:
        assert np.array_equal(pos, np.arange(pos.size))
    # Nested: each coarser level is a subset of the finer level above it.
    for fine, coarse in zip(positions, positions[1:]):
        assert np.all(np.isin(coarse, fine))


@pytest.mark.triangle
def test_multilevel_order1_is_dense() -> None:
    """Order 1 has a single p-level, so multilevel is the dense solve exactly."""
    mesh = mesh_from_poly(REPO / "data" / "WR90_TL.poly")
    dense = assemble_em_etz_fw_eig(mesh, 10e9, 1, solver="dense")
    ml = assemble_em_etz_fw_eig(mesh, 10e9, 1, solver="multilevel")
    assert ml.solver == "multilevel"
    assert ml.n_levels == 1
    assert ml.level_sizes == [dense.free_edges.size]
    np.testing.assert_array_equal(ml.mode_beta, dense.mode_beta)
    np.testing.assert_array_equal(ml.mode_vec, dense.mode_vec)


@pytest.mark.triangle
@pytest.mark.parametrize("order", [2, 3])
def test_multilevel_matches_dense(order) -> None:
    """Multilevel betas agree with the dense generalized solve to round-off."""
    mesh = mesh_from_poly(REPO / "data" / "WR90_TL.poly")
    dense = assemble_em_etz_fw_eig(mesh, 10e9, order, solver="dense")
    ml = assemble_em_etz_fw_eig(mesh, 10e9, order, solver="multilevel")
    assert ml.solver == "multilevel"
    assert ml.n_levels >= 2
    # Finest level (last) equals all free DOFs; coarsest (first) is smaller.
    assert ml.level_sizes[-1] == dense.free_edges.size
    assert ml.level_sizes[0] < dense.free_edges.size
    # Residual check passed (or dense fallback triggered): match dense.
    np.testing.assert_allclose(
        ml.mode_beta, dense.mode_beta, rtol=1e-7, atol=1e-7
    )
    # n_modes override also matches: only TE10 propagates at 10 GHz, so a
    # request for 2 modes clamps to the single physical mode.
    ml_n = assemble_em_etz_fw_eig(mesh, 10e9, order, solver="multilevel", n_modes=2)
    dense_n = assemble_em_etz_fw_eig(mesh, 10e9, order, solver="dense", n_modes=2)
    assert ml_n.n_modes == dense_n.n_modes == 1
    np.testing.assert_allclose(
        ml_n.mode_beta, dense_n.mode_beta, rtol=1e-7, atol=1e-7
    )


@pytest.mark.triangle
def test_multilevel_vectors_are_b_orthonormal() -> None:
    mesh = mesh_from_poly(REPO / "data" / "WR90_TL.poly")
    ml = assemble_em_etz_fw_eig(mesh, 10e9, 2, solver="multilevel")
    _, B_schur = _reduced_pencil(ml)
    np.testing.assert_allclose(
        ml.mode_vec.T @ B_schur @ ml.mode_vec,
        np.eye(ml.n_modes),
        atol=1e-10,
    )


@pytest.mark.triangle
def test_multilevel_prev_beta_tracks_sweep() -> None:
    mesh = mesh_from_poly(REPO / "data" / "WR90_TL.poly")
    base = assemble_em_etz_fw_eig(mesh, 10e9, 2, solver="multilevel")
    # At 10 GHz only TE10 propagates; reverse whatever modes exist.
    permutation = np.arange(base.n_modes - 1, -1, -1)
    prev = base.mode_beta[permutation]
    tracked = assemble_em_etz_fw_eig(
        mesh, 10e9, 2, solver="multilevel", prev_beta=prev
    )
    np.testing.assert_allclose(tracked.mode_beta, prev, atol=1e-10)


@pytest.mark.triangle
def test_multilevel_stats_populated() -> None:
    mesh = mesh_from_poly(REPO / "data" / "WR90_TL.poly")
    ml = assemble_em_etz_fw_eig(mesh, 10e9, 2, solver="multilevel")
    assert ml.solver == "multilevel"
    assert ml.n_levels == len(ml.level_sizes)
    assert ml.n_levels >= 2
    stats = ml.solver_stats
    assert stats["solver"] == "multilevel"
    assert stats["method"] == "rayleigh_ritz"
    assert stats["prolongation"] == "injection P=I"
    assert stats["n_levels"] == ml.n_levels
    assert stats["level_sizes"] == ml.level_sizes
    assert isinstance(stats["final_residual"], float)
    assert isinstance(stats["fallback_to_dense"], bool)
    assert len(stats["per_level"]) == ml.n_levels
    # Level sizes increase coarsest->finest; finest equals all free DOFs.
    assert stats["level_sizes"][-1] == ml.free_edges.size
    assert stats["level_sizes"][0] < ml.free_edges.size
    assert all(
        stats["level_sizes"][i] < stats["level_sizes"][i + 1]
        for i in range(len(stats["level_sizes"]) - 1)
    )
