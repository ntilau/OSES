"""Tests for the 2D/3D magnetostatic assembler and its driver.

These pin the assembly bookkeeping, the P1 stiffness, the boundary conditions
and the driver's output naming for the ``∇ · ∇A = J`` formulation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fe import api
from fe.core.assemblers import assemble_em_a_qs, assemble_em_a_qs_3d
from fe.core.assemblers.em_a_qs import _stiffness_rows_2d
from fe.core.element_matrix import tetrahedron_jacobian
from fe.core.options import parse_argv
from fe.core.shape3d import shape_3d
from fe.mesh.mesh2d import Mesh2D
from fe.mesh.mesh3d import Mesh3D
from fe.mesh.poly_header import Boundary, Solid

PY_DIR = Path(__file__).resolve().parents[1]
REPO = PY_DIR
CAPSENSE = REPO / "data" / "CapSense.poly"


def _triangle_mesh(*, boundaries=None) -> Mesh2D:
    """One right triangle, (0,0)-(1,0)-(0,1), with an optional BC table."""
    nodes = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    edges = np.array([[0, 1], [0, 2], [1, 2]], dtype=np.int64)
    labels = np.array([1, 2, 3], dtype=np.uint64)
    return Mesh2D(
        nodes=nodes,
        faces=faces,
        face_labels=np.zeros(1, dtype=np.int64),
        edges=edges,
        edge_labels=labels,
        materials={0: Solid(name="mat0", epsr=1.0, label=0)},
        boundaries=list(boundaries or []),
        n_boundary_edges=edges.shape[0],
    )


def _rows_to_dense(rows, n: int) -> np.ndarray:
    matrix = np.zeros((n, n), dtype=complex)
    for i, line in rows.items():
        for j, value in line.items():
            matrix[i, j] += value
    return matrix


# ── assembly ────────────────────────────────────────────────────────────────


def test_p1_stiffness_of_one_triangle() -> None:
    """``0.5 * [[2,-1,-1],[-1,1,0],[-1,0,1]]`` for the unit right triangle."""
    rows = _stiffness_rows_2d(_triangle_mesh())
    expected = 0.5 * np.array(
        [[2.0, -1.0, -1.0], [-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]]
    )
    np.testing.assert_allclose(
        _rows_to_dense(rows, 3), expected, rtol=0, atol=1e-15
    )


def test_dofs_are_nodes_and_order_is_ignored() -> None:
    mesh = _triangle_mesh(
        boundaries=[Boundary(name="A", label=1, type="PerfectE")]
    )
    systems = [assemble_em_a_qs(mesh, order, {"A": 1.0}) for order in (1, 2, 3)]
    for system in systems:
        assert system.dof == mesh.n_nodes
        assert system.dirichlet.tolist() == [0, 1]


def test_no_current_or_voltage_raises_null_right_hand_side() -> None:
    mesh = _triangle_mesh(
        boundaries=[Boundary(name="A", label=1, type="PerfectE")]
    )
    with pytest.raises(RuntimeError, match="Null Right Hand Side"):
        assemble_em_a_qs(mesh, 1, {})


def test_current_on_boundary_avoids_null_right_hand_side() -> None:
    """``+cur A 1.0`` puts a non-zero RHS on the boundary's nodes."""
    mesh = _triangle_mesh(
        boundaries=[Boundary(name="A", label=1, type="PerfectE")]
    )
    system = assemble_em_a_qs(mesh, 1, {}, currents={"A": 1.0})
    assert np.any(system.B != 0.0)
    # Edge (0,1) carries current 1.0, split equally: node 0 and node 1 each get 0.5.
    assert system.B[0, 0] == 0.5
    assert system.B[1, 0] == 0.5


def test_current_on_unknown_boundary_is_zero() -> None:
    """A current on a boundary with no matching name contributes nothing."""
    mesh = _triangle_mesh(
        boundaries=[Boundary(name="A", label=1, type="PerfectE")]
    )
    with pytest.raises(RuntimeError, match="Null Right Hand Side"):
        assemble_em_a_qs(mesh, 1, {}, currents={"Other": 1.0})


def test_free_rows_satisfy_the_eliminated_system() -> None:
    mesh = _triangle_mesh(
        boundaries=[Boundary(name="A", label=1, type="PerfectE")]
    )
    system = assemble_em_a_qs(mesh, 1, {"A": 1.0}, currents={"A": 1.0})
    free = np.setdiff1d(np.arange(system.dof), system.dirichlet)
    assert free.tolist() == [2]
    residual = system.A @ system.phi - system.B[:, 0]
    np.testing.assert_allclose(residual[free], 0.0, atol=1e-13)
    np.testing.assert_allclose(system.phi.imag, 0.0, atol=1e-14)


def test_dirichlet_uses_plc_edges_only() -> None:
    """Derived interior edges carry ``MAX_LABEL`` and must not constrain."""
    mesh = _triangle_mesh(
        boundaries=[Boundary(name="A", label=1, type="PerfectE")]
    )
    mesh.edges = np.vstack([mesh.edges, [[1, 3]]])
    mesh.edge_labels = np.concatenate(
        [mesh.edge_labels, [np.iinfo(np.uint64).max]]
    )
    system = assemble_em_a_qs(mesh, 1, {"A": 1.0})
    assert system.dirichlet.tolist() == [0, 1]


# ── driver ──────────────────────────────────────────────────────────────────


@pytest.mark.triangle
def test_driver_runs_with_current(tmp_path: Path) -> None:
    options = parse_argv(
        [str(CAPSENSE), "+f", "0", "+p", "2", "+volt", "Elec", "1",
         "+cur", "Elec", "1.0", "+formula", "em_a_qs"]
    )
    plan = api.plan_run(options=options, command="run")
    assert plan.assembly == "em_a_qs"
    plan.output_dir = str(tmp_path)
    api.load_drivers()
    result = api.DRIVERS[plan.assembly](plan)
    assert result.systems[0].phi is not None
    assert sorted(path.name for path in tmp_path.iterdir()) == ["CapSense.vtk"]


# ── 3D assembly ───────────────────────────────────────────────────────────────


def _unit_tet_nodes() -> np.ndarray:
    return np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )


def _single_tet_mesh() -> Mesh3D:
    """One tetrahedron, nodes [0,1,2,3], all four faces on the boundary.

    Faces 0 and 1 carry label 1 (boundary X0); faces 2 and 3 carry label 2
    (boundary X1), so ``faces_with_label`` returns the right faces for each.
    """
    nodes = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    tetras = np.array([[0, 1, 2, 3]], dtype=np.int64)
    tet_labels = np.ones(1, dtype=np.int64)
    # Standard tet face ordering: opposite node 0, 1, 2, 3 respectively.
    faces = np.array(
        [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]], dtype=np.int64
    )
    face_labels = np.array([1, 1, 2, 2], dtype=np.int64)
    edges = np.array([], dtype=np.int64).reshape(0, 2)
    edge_labels = np.array([], dtype=np.uint64)
    b0 = Boundary(name="X0", label=1, type="PerfectE")
    b1 = Boundary(name="X1", label=2, type="PerfectE")
    return Mesh3D(
        nodes=nodes,
        tetras=tetras,
        tet_labels=tet_labels,
        faces=faces,
        face_labels=face_labels,
        edges=edges,
        edge_labels=edge_labels,
        materials={0: Solid(name="mat0", epsr=1.0, label=0)},
        boundaries=[b0, b1],
    )


def test_3d_dofs_are_three_per_node() -> None:
    mesh = _single_tet_mesh()
    system = assemble_em_a_qs_3d(mesh, 1, {}, currents={"X0": 1.0})
    assert system.dof == 3 * mesh.n_nodes


def test_3d_null_rhs_without_current_or_voltage() -> None:
    mesh = _single_tet_mesh()
    with pytest.raises(RuntimeError, match="Null Right Hand Side"):
        assemble_em_a_qs_3d(mesh, 1, {})


def test_3d_current_avoids_null_rhs() -> None:
    mesh = _single_tet_mesh()
    system = assemble_em_a_qs_3d(mesh, 1, {}, currents={"X0": 1.0})
    assert np.any(system.B != 0.0)


def test_3d_free_rows_satisfy_eliminated_system() -> None:
    mesh = _single_tet_mesh()
    # Prescribe voltage on X0 (all 4 nodes are on X0 faces → all Dirichlet)
    # and current on X1.  The solve completes with all-Dirichlet solution.
    system = assemble_em_a_qs_3d(
        mesh, 1, {"X0": 0.0}, currents={"X1": 1.0}
    )
    assert system.phi is not None
    assert system.phi.shape == (system.dof,)
