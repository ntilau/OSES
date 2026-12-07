"""Tests for the 2D electrostatic assembler and its driver.

These pin the assembly bookkeeping, the P1 stiffness, the boundary conditions
and the driver's output naming.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from fe import api
from fe.core.assemblers import assemble_em_v_qs, assemble_em_v_qs_3d
from fe.core.assemblers.em_v_qs import (
    _element_E_mag_by_label,
    _kerr_default,
    _stiffness_rows,
)
from fe.core.element_matrix import tetrahedron_jacobian
from fe.core.options import parse_argv
from fe.core.shape3d import shape_3d
from fe.mesh.mesh2d import Mesh2D, mesh_from_poly
from fe.mesh.mesh3d import Mesh3D
from fe.mesh.poly_header import Boundary, Solid

PY_DIR = Path(__file__).resolve().parents[1]
REPO = PY_DIR
CAPSENSE = REPO / "data" / "CapSense.poly"


def _triangle_mesh(*, epsr: float = 1.0, boundaries=None) -> Mesh2D:
    """One right triangle, (0,0)-(1,0)-(0,1), with an optional BC table.

    ``edges`` carries the three PLC segments and ``n_boundary_edges`` marks
    them all as such; ``mesh_from_poly`` would append derived interior edges
    after this prefix, which the assembler must ignore.
    """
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
        materials={0: Solid(name="mat0", epsr=epsr, label=0)},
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
    rows = _stiffness_rows(_triangle_mesh())
    expected = 0.5 * np.array(
        [[2.0, -1.0, -1.0], [-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]]
    )
    np.testing.assert_allclose(
        _rows_to_dense(rows, 3), expected, rtol=0, atol=1e-15
    )


def test_p1_stiffness_scales_with_epsr() -> None:
    scaled = _rows_to_dense(_stiffness_rows(_triangle_mesh(epsr=10.0)), 3)
    plain = _rows_to_dense(_stiffness_rows(_triangle_mesh()), 3)
    np.testing.assert_allclose(scaled, 10.0 * plain, rtol=1e-15, atol=1e-15)


def test_dofs_are_nodes_and_order_is_ignored() -> None:
    mesh = _triangle_mesh(
        boundaries=[Boundary(name="A", label=1, type="PerfectE")]
    )
    systems = [assemble_em_v_qs(mesh, order, {"A": 1.0}) for order in (1, 2, 3)]
    for system in systems:
        assert system.dof == mesh.n_nodes
        assert system.dirichlet.tolist() == [0, 1]


def test_no_voltage_raises_null_right_hand_side() -> None:
    mesh = _triangle_mesh(
        boundaries=[Boundary(name="A", label=1, type="PerfectE")]
    )
    with pytest.raises(RuntimeError, match="Null Right Hand Side"):
        assemble_em_v_qs(mesh, 1, {})


def test_voltage_on_an_unknown_boundary_is_zero() -> None:
    """``std::map::operator[]`` defaults to 0, so the RHS stays empty."""
    mesh = _triangle_mesh(
        boundaries=[Boundary(name="A", label=1, type="PerfectE")]
    )
    with pytest.raises(RuntimeError, match="Null Right Hand Side"):
        assemble_em_v_qs(mesh, 1, {"Other": 1.0})


def test_free_rows_satisfy_the_eliminated_system() -> None:
    mesh = _triangle_mesh(
        boundaries=[Boundary(name="A", label=1, type="PerfectE")]
    )
    system = assemble_em_v_qs(mesh, 1, {"A": 1.0})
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
    system = assemble_em_v_qs(mesh, 1, {"A": 1.0})
    assert system.dirichlet.tolist() == [0, 1]


def _with_materials(mesh: Mesh2D, materials: dict) -> Mesh2D:
    """The same mesh with a different ``#Solids`` table."""
    return Mesh2D(
        nodes=mesh.nodes,
        faces=mesh.faces,
        face_labels=mesh.face_labels,
        edges=mesh.edges,
        edge_labels=mesh.edge_labels,
        materials=materials,
        boundaries=mesh.boundaries,
        n_boundary_edges=mesh.n_boundary_edges,
    )


@pytest.mark.triangle
def test_material_comes_from_the_solids_line_index() -> None:
    """Region attribute 1 selects the second ``#Solids`` line."""
    mesh = mesh_from_poly(REPO / "data" / "CapSense2.poly")
    # mat0 (epsr 1) sits on attribute 0, mat1 (epsr 10) on attribute 1.
    epsr_by_face = [
        float(mesh.material_for_face(face).epsr) for face in range(mesh.n_faces)
    ]
    assert set(epsr_by_face) == {1.0, 10.0}

    rows = _rows_to_dense(_stiffness_rows(mesh), mesh.n_nodes)
    assert np.allclose(rows, rows.T)
    assert np.all(np.diag(rows).real > 0.0)

    # Vacuum is the default lookup: dropping the table changes the matrix.
    vacuum_rows = _rows_to_dense(
        _stiffness_rows(_with_materials(mesh, {})), mesh.n_nodes
    )
    assert not np.allclose(rows, vacuum_rows)

    # Scaling every solid's epsr scales the assembled stiffness exactly.
    scaled = _rows_to_dense(
        _stiffness_rows(
            _with_materials(
                mesh,
                {
                    key: Solid(
                        name=solid.name,
                        epsr=10.0 * solid.epsr,
                        label=solid.label,
                    )
                    for key, solid in mesh.materials.items()
                },
            )
        ),
        mesh.n_nodes,
    )
    np.testing.assert_allclose(scaled, 10.0 * rows, rtol=1e-14, atol=1e-13)


# ── tensor permittivity and two-pass runs ───────────────────────────────────


def test_tensor_stiffness_matches_scalar_for_epsr_times_I() -> None:
    """``epsr_tensor = epsr * I`` reduces exactly to the scalar stiffness."""
    mesh = _triangle_mesh(epsr=4.0)
    mesh.materials[0].epsr_tensor = 4.0 * np.eye(2)
    tensor_rows = _rows_to_dense(_stiffness_rows(mesh), mesh.n_nodes)

    plain = _triangle_mesh(epsr=4.0)
    scalar_rows = _rows_to_dense(_stiffness_rows(plain), plain.n_nodes)
    np.testing.assert_allclose(tensor_rows, scalar_rows, rtol=0, atol=1e-15)


def test_tensor_materials_override_solid_epsr() -> None:
    """``tensor_materials`` wins over both ``Solid.epsr`` and ``Solid.epsr_tensor``."""
    mesh = _triangle_mesh(epsr=3.0)
    mesh.materials[0].epsr_tensor = 9.0 * np.eye(2)
    rows = _rows_to_dense(
        _stiffness_rows(mesh, {0: 7.0 * np.eye(2)}), mesh.n_nodes
    )
    expected = _rows_to_dense(_stiffness_rows(_triangle_mesh(epsr=7.0)), 3)
    np.testing.assert_allclose(rows, expected, rtol=0, atol=1e-15)


def test_anisotropic_stiffness_is_symmetric_with_positive_diagonal() -> None:
    """A full (2,2) tensor gives a symmetric element stiffness assembled globally."""
    mesh = mesh_from_poly(REPO / "data" / "CapSense2.poly")
    eps = np.array([[4.0, 1.0], [1.0, 3.0]])
    tensor_materials = {label: eps for label in mesh.materials}
    rows = _rows_to_dense(
        _stiffness_rows(mesh, tensor_materials), mesh.n_nodes
    )
    np.testing.assert_allclose(rows, rows.T, atol=1e-12)
    assert np.all(np.diag(rows) > 0.0)


def test_element_efield_matches_analytic_gradient() -> None:
    """phi = x + 2y on the unit right triangle → E = (-1, -2), |E| = sqrt(5)."""
    mesh = _triangle_mesh(epsr=2.0)
    phi = np.array([0.0, 1.0, 2.0])
    e_mag = _element_E_mag_by_label(mesh, phi)
    assert e_mag == {0: np.sqrt(5.0)}


def test_material_update_called_per_region() -> None:
    """The callback is invoked once per material with its label and |E|."""
    mesh = mesh_from_poly(REPO / "data" / "CapSense.poly")
    calls: list = []

    def update(solid: Solid, e_mag: float) -> float:
        calls.append((int(solid.label), float(e_mag)))
        return solid.epsr

    system = assemble_em_v_qs(
        mesh, 1, {"GND": 0.0, "Elec": 1.0}, two_pass=True,
        material_update=update,
    )
    assert system.n_passes == 2
    assert system.phi_pass1 is not None
    assert {label for label, _ in calls} == set(mesh.materials)
    assert all(e_mag >= 0.0 for _, e_mag in calls)
    assert set(system.tensors) == set(mesh.materials)
    for tensor in system.tensors.values():
        np.testing.assert_allclose(tensor, tensor.T, atol=1e-15)


def test_null_rhs_still_raised_in_two_pass() -> None:
    mesh = _triangle_mesh(
        boundaries=[Boundary(name="A", label=1, type="PerfectE")]
    )
    with pytest.raises(RuntimeError, match="Null Right Hand Side"):
        assemble_em_v_qs(mesh, 1, {}, two_pass=True)


def test_kerr_chi_zero_leaves_phi_unchanged() -> None:
    """A null material update makes pass 2 reproduce pass 1 exactly."""
    mesh = mesh_from_poly(REPO / "data" / "CapSense.poly")
    system1 = assemble_em_v_qs(mesh, 1, {"GND": 0.0, "Elec": 1.0})
    system2 = assemble_em_v_qs(
        mesh, 1, {"GND": 0.0, "Elec": 1.0}, two_pass=True,
        material_update=lambda solid, e_mag: solid.epsr,
    )
    assert system2.n_passes == 2
    np.testing.assert_allclose(system2.phi, system1.phi, rtol=0, atol=1e-14)


def test_default_kerr_update_changes_tensors() -> None:
    """On CapSense the two regions share no free node, so a uniform per-region
    Kerr scaling leaves phi unchanged (discrete harmonic invariance) but still
    updates the permittivity tensors — that is the point of pass 2."""
    mesh = mesh_from_poly(REPO / "data" / "CapSense.poly")
    system1 = assemble_em_v_qs(mesh, 1, {"GND": 0.0, "Elec": 1.0})
    system2 = assemble_em_v_qs(mesh, 1, {"GND": 0.0, "Elec": 1.0}, two_pass=True)
    assert system2.n_passes == 2
    assert system2.solver_stats["n_passes"] == 2
    assert "pass1" in system2.solver_stats and "pass2" in system2.solver_stats
    before = {
        label: solid.epsr * np.eye(2) for label, solid in mesh.materials.items()
    }
    assert any(
        not np.allclose(system2.tensors[label], before[label], rtol=0, atol=1e-12)
        for label in system2.tensors
    )


def test_two_pass_with_per_region_scaling_changes_phi() -> None:
    """Two regions sharing a free node, scaled differently, move the potential."""
    nodes = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=float)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    face_labels = np.array([1, 2], dtype=np.int64)
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=np.int64)
    edge_labels = np.array([1, 2, 3, 4], dtype=np.uint64)
    materials = {
        1: Solid(name="r1", epsr=1.0, label=1),
        2: Solid(name="r2", epsr=10.0, label=2),
    }
    boundaries = [
        Boundary(name="GND", label=1, type="PerfectE"),
        Boundary(name="V", label=4, type="PerfectE"),
    ]
    mesh = Mesh2D(
        nodes=nodes, faces=faces, face_labels=face_labels, edges=edges,
        edge_labels=edge_labels, materials=materials, boundaries=boundaries,
        n_boundary_edges=4,
    )
    system1 = assemble_em_v_qs(mesh, 1, {"GND": 0.0, "V": 1.0})
    system2 = assemble_em_v_qs(
        mesh, 1, {"GND": 0.0, "V": 1.0}, two_pass=True,
        material_update=lambda solid, e_mag: solid.epsr
        * (100.0 if solid.label == 2 else 1.0),
    )
    free = np.setdiff1d(np.arange(mesh.n_nodes), system1.dirichlet)
    assert free.tolist() == [2]
    assert not np.allclose(
        system2.phi[free], system1.phi[free], rtol=1e-9, atol=1e-12
    )


def test_kerr_default_is_identity_at_zero_field() -> None:
    solid = Solid(name="mat", epsr=11.7, label=3)
    assert _kerr_default(solid, 0.0) == 11.7


# ── driver ──────────────────────────────────────────────────────────────────


@pytest.mark.triangle
def test_field_tag_is_not_forced_by_an_explicit_formula(tmp_path: Path) -> None:
    options = parse_argv(
        [str(CAPSENSE), "+f", "0", "+p", "2", "+volt", "Elec", "1",
         "+formula", "em_v_qs"]
    )
    plan = api.plan_run(options=options, command="run")
    assert plan.assembly == "em_v_qs"
    assert options.field is False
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


def _grid_mesh(*, epsr: float = 1.0) -> Mesh3D:
    """2x2x2 grid of unit cubes split into tets, Dirichlet faces at x=0 and x=1.

    Nodes sit at ``(ix/2, iy/2, iz/2)`` for ``ix, iy, iz`` in ``{0, 1, 2}``.
    With ``V=0`` at ``x=0`` and ``V=1`` at ``x=1`` the exact solution is
    ``phi = x``, so with linear basis functions every free node (``x=1/2``)
    equals ``0.5``.
    """
    nodes = np.array(
        [(ix / 2, iy / 2, iz / 2)
         for ix in range(3) for iy in range(3) for iz in range(3)],
        dtype=float,
    )

    def nid(ix: int, iy: int, iz: int) -> int:
        return ix * 9 + iy * 3 + iz

    local_xyz = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ], dtype=float)
    tets_local = np.array([
        [0, 1, 2, 6],
        [0, 2, 3, 6],
        [0, 4, 5, 6],
        [0, 4, 5, 7],
        [0, 3, 7, 6],
        [0, 1, 5, 6],
    ])

    tets = []
    tet_faces = []
    for cx in range(2):
        for cy in range(2):
            for cz in range(2):
                base = [nid(int(cx + d[0]), int(cy + d[1]), int(cz + d[2]))
                        for d in local_xyz]
                for lt in tets_local:
                    tets.append([base[int(i)] for i in lt])
                    geo_nodes = [base[int(i)] for i in lt]
                    for fl in [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]:
                        tet_faces.append((len(tets) - 1,
                                          tuple(geo_nodes[int(i)] for i in fl)))
    tets = np.array(tets, dtype=np.int64)
    tet_labels = np.ones(len(tets), dtype=np.int64)

    cnt = Counter(tuple(sorted(f)) for _, f in tet_faces)
    boundary_faces = [f for f, c in cnt.items() if c == 1]
    faces = np.array(boundary_faces, dtype=np.int64)
    face_labels = np.zeros(len(faces), dtype=np.int64)
    for i, f in enumerate(boundary_faces):
        xs = nodes[list(f), 0]
        if np.all(xs == 0.0):
            face_labels[i] = 10
        elif np.all(xs == 1.0):
            face_labels[i] = 11

    materials = {1: Solid(name="m", epsr=epsr, mur=1.0, sigma=0.0, tand=0.0,
                          material="m", label=1)}
    boundaries = [
        Boundary(name="GND", label=10, type="PerfectE", num_modes=0),
        Boundary(name="Elec", label=11, type="PerfectE", num_modes=0),
    ]
    mesh = Mesh3D(
        nodes=nodes, tetras=tets, tet_labels=tet_labels,
        edges=np.zeros((0, 2), dtype=np.int64), edge_labels=np.zeros(0, dtype=np.int64),
        faces=faces, face_labels=face_labels,
        materials=materials, boundaries=boundaries, name="grid2",
    )
    mesh.build_topology()
    return mesh


def test_3d_dirichlet_nodes_keep_prescribed_voltage() -> None:
    """Dirichlet DOFs must come out exactly at the applied voltage."""
    mesh = _grid_mesh()
    system = assemble_em_v_qs_3d(mesh, 1, {"GND": 0.0, "Elec": 1.0}, solve=True)
    x = mesh.nodes[:, 0]
    x0 = np.flatnonzero(x == 0.0)
    x1 = np.flatnonzero(x == 1.0)
    assert set(system.dirichlet.tolist()) == set(
        np.concatenate([x0, x1]).tolist())
    np.testing.assert_allclose(system.phi[x0], 0.0, atol=1e-12)
    np.testing.assert_allclose(system.phi[x1], 1.0, atol=1e-12)


def test_3d_free_nodes_match_dense_reference() -> None:
    """Free DOFs equal the symmetric-condensation dense solve (phi == 0.5)."""
    mesh = _grid_mesh()
    system = assemble_em_v_qs_3d(mesh, 1, {"GND": 0.0, "Elec": 1.0}, solve=True)
    n = mesh.n_nodes
    x = mesh.nodes[:, 0]
    dirichlet = {
        int(i): (0.0 if x[i] == 0.0 else 1.0)
        for i in range(n) if x[i] in (0.0, 1.0)
    }
    free = np.array([i for i in range(n) if i not in dirichlet])

    # Independent dense assembly + symmetric condensation.
    a_dense = np.zeros((n, n))
    centre = np.array([[0.25, 0.25, 0.25]])
    for t in range(mesh.n_tetras):
        geo = mesh.tet_geo(t)
        nodes_t = [int(v) for v in mesh.tetras[t]]
        det_j, inv_j = tetrahedron_jacobian(geo)
        vol = det_j / 6.0
        g = shape_3d(1, centre, inv_j).dNs[0]
        ke = vol * 1.0 * (g @ g.T)
        for i in range(4):
            for j in range(4):
                a_dense[nodes_t[i], nodes_t[j]] += ke[i, j]
    dlist = list(dirichlet)
    flist = free.tolist()
    aff = a_dense[np.ix_(flist, flist)]
    afd = a_dense[np.ix_(flist, dlist)]
    b_free = -afd @ np.array([dirichlet[d] for d in dlist])
    phi_free = np.linalg.solve(aff, b_free)
    np.testing.assert_allclose(system.phi[free], phi_free, atol=1e-12)
    np.testing.assert_allclose(system.phi[free], 0.5, atol=1e-9)


def test_3d_null_rhs_without_voltage() -> None:
    mesh = _grid_mesh()
    with pytest.raises(RuntimeError, match="Null Right Hand Side"):
        assemble_em_v_qs_3d(mesh, 1, {}, solve=True)


def test_3d_null_rhs_on_unknown_boundary() -> None:
    """``std::map::operator[]`` defaults to 0, so the RHS stays empty."""
    mesh = _grid_mesh()
    with pytest.raises(RuntimeError, match="Null Right Hand Side"):
        assemble_em_v_qs_3d(mesh, 1, {"NoSuchBoundary": 1.0}, solve=True)


def test_3d_eliminated_stiffness_is_symmetric_with_positive_diagonal() -> None:
    mesh = _grid_mesh()
    system = assemble_em_v_qs_3d(mesh, 1, {"Elec": 1.0}, solve=False)
    dense = system.A.toarray()
    np.testing.assert_allclose(dense, dense.T, atol=1e-12)
    x = mesh.nodes[:, 0]
    free = np.flatnonzero((x != 0.0) & (x != 1.0))
    assert np.all(np.diag(dense)[free] > 0.0)
    # Dirichlet rows are unit pivots with zeroed off-diagonal.
    x1 = np.flatnonzero(x == 1.0)
    sub = dense[x1][:, x1]
    np.testing.assert_allclose(sub, np.eye(len(x1)), atol=1e-12)
