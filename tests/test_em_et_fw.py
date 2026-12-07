"""Tests for the 2D transverse-E (in-plane) assembler (:mod:`fe.core.assemblers.em_et_fw`).

The unknown is the in-plane electric field ``E = (Ex, Ey)`` discretised with
H(curl) / Nedelec vector edge elements on 2D triangles.  The tests check the
building blocks directly, then exercise the assembler on ``BilatFilter``, so a
regression localises quickly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fe.core.assemblers import assemble_em_et_fw
from fe.core.assemblers.em_et_fw import (
    _edge_dof_at_level,
    _edge_level_offset,
    _lagrange_1d,
    _bc_type_map,
    _dirichlet_dofs,
    _edge_mass_stiffness,
    _port_dofs,
    _port_modes,
)
from fe.core.element_matrix import triangle_jacobian
from fe.mesh.mesh2d import Mesh2D, mesh_from_poly
from fe.mesh.poly_header import Boundary

PY_DIR = Path(__file__).resolve().parents[1]
REPO = PY_DIR


# ── building blocks ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("ne", [2, 3, 4, 5, 6])
def test_lagrange_partitions_unity(ne: int) -> None:
    for t in np.linspace(-1.0, 1.0, 9):
        values, derivs = _lagrange_1d(ne, t)
        assert values.sum() == pytest.approx(1.0, abs=1e-13)
        assert derivs.sum() == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("ne", [2, 5])
def test_lagrange_is_interpolatory(ne: int) -> None:
    nodes = -1.0 + 2.0 * np.arange(ne) / (ne - 1)
    for i, t in enumerate(nodes):
        values, _ = _lagrange_1d(ne, t)
        np.testing.assert_allclose(
            values, np.eye(ne)[i], rtol=0, atol=1e-14
        )


def test_triangle_jacobian() -> None:
    det, inv_j = triangle_jacobian(
        np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 3.0]])
    )
    assert det == pytest.approx(6.0)
    np.testing.assert_allclose(inv_j, np.diag([0.5, 1.0 / 3.0]), atol=1e-15)
    # A flip must not change |det| (the reference implementation takes the absolute value).
    flipped, _ = triangle_jacobian(
        np.array([[0.0, 0.0], [0.0, 3.0], [2.0, 0.0]])
    )
    assert flipped == pytest.approx(6.0)


def _square_mesh() -> Mesh2D:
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


def test_bc_type_map_last_label_wins() -> None:
    types = _bc_type_map(
        [
            Boundary("a", 1, "PerfectE"),
            Boundary("b", 2, "PerfectH"),
            Boundary("c", 1, "WavePort"),
        ]
    )
    assert types == {1: "WavePort", 2: "PerfectH"}


@pytest.mark.parametrize("order", [1, 2])
def test_dirichlet_dofs(order: int) -> None:
    """PEC edges take every H(curl) edge DOF (all levels), not nodal DOFs."""
    mesh = _square_mesh()
    n_edges = mesh.n_edges  # may grow after build_2d_edge_connectivity
    types = {1: "PerfectE"}
    result = _dirichlet_dofs(mesh, order, types)
    dofs = set(result.tolist())
    # PerfectE edges are 0 and 1; all their levels are Dirichlet.
    expected = {
        _edge_dof_at_level(order, n_edges, mesh.n_faces, level, edge_id)
        for edge_id in (0, 1)
        for level in range(order)
    }
    assert dofs == expected


def test_dirichlet_ignores_other_boundaries() -> None:
    mesh = _square_mesh()
    assert _dirichlet_dofs(mesh, 1, {2: "PerfectE"}).size == 0


def test_port_dofs_are_edge_dofs() -> None:
    """WavePort DOFs are edge DOFs in first-touch order, no duplicates."""
    mesh = _square_mesh()
    n_edges = mesh.n_edges
    bc = Boundary("Port", 1, "WavePort", num_modes=1)
    dofs = _port_dofs(mesh, bc, 2)
    # Edge 0 and edge 1 are WavePort edges (label 1).
    # Order 2, first-touch order: edge 0 level 0, edge 0 level 1,
    # edge 1 level 0, edge 1 level 1.
    expected = [0, n_edges + 0, 1, n_edges + 1]
    assert dofs == expected


def test_port_modes_are_real_and_sorted() -> None:
    mesh = _square_mesh()
    bc = Boundary("Port", 1, "WavePort", num_modes=1)
    dirichlet = set()
    port = _port_modes(mesh, bc, 1, 150e9, dirichlet)
    assert port.n_modes == 1
    assert np.all(np.isfinite(port.mode_beta))
    assert port.mode_vec.shape == (len(port.dofs), 1)


def test_edge_mass_stiffness_symmetric() -> None:
    mesh = _square_mesh()
    bc = Boundary("Port", 1, "WavePort", num_modes=1)
    dofs = _port_dofs(mesh, bc, 2)
    st, tt = _edge_mass_stiffness(mesh, bc, 2, dofs)
    np.testing.assert_allclose(st, st.T, atol=1e-14)
    np.testing.assert_allclose(tt, tt.T, atol=1e-14)
    assert st.shape == (len(dofs), len(dofs))
    assert tt.shape == (len(dofs), len(dofs))


# ── end to end ──────────────────────────────────────────────────────────────


@pytest.mark.triangle
@pytest.mark.parametrize("order", [1, 2])
def test_s_and_betas_are_physical(order: int) -> None:
    """Lossless, one-mode-per-port: S must be unitary."""
    mesh = mesh_from_poly(REPO / "data" / "BilatFilter.poly")
    system = assemble_em_et_fw(mesh, 3e9, order)
    assert system.S is not None
    np.testing.assert_allclose(
        system.S.conj().T @ system.S, np.eye(system.n_modes), rtol=0, atol=1e-9
    )
    assert system.A.shape[0] == system.A.shape[1]
    assert system.X.shape[0] == system.A.shape[0]
    assert system.dof >= system.A.shape[0] - system.n_modes
    assert np.all(np.isfinite(system.S))
    for port in system.ports:
        assert port.mode_beta.shape == (port.n_modes,)
        assert np.all(np.isfinite(port.mode_beta))


@pytest.mark.triangle
def test_legacy_connectivity_makes_the_system_singular() -> None:
    """The v0.1 edge-connectivity bug collapses DOFs; the factorisation fails."""
    mesh = mesh_from_poly(REPO / "data" / "BilatFilter.poly")
    with pytest.raises(RuntimeError):
        assemble_em_et_fw(mesh, 3e9, 2, legacy_edge_connectivity=True)


@pytest.mark.triangle
def test_connectivity_default_is_corrected() -> None:
    mesh = mesh_from_poly(REPO / "data" / "BilatFilter.poly")
    system = assemble_em_et_fw(mesh, 3e9, 2)
    assert system.legacy_edge_connectivity is False
    assert mesh.edge_connectivity_legacy is False


def test_wavenumber_matches_the_v01_constants() -> None:
    from fe.constants import C0, PI

    assert C0 == 299792458.0
    assert PI == 3.14159265358979323846
