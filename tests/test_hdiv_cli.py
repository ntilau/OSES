"""CLI and driver coverage for the mixed H(div) x H(grad) Poisson problem."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fe import api
from fe.cli import main as cli_main
from fe.core.assemblers.em_dv_qs import (
    assemble_mixed_poisson,
    uniform_flux_dofs,
)
from fe.core.dof import hdiv_dof_map
from fe.core.options import parse_argv
from fe.core.shape_hdiv import shape_hdiv_2d, shape_hdiv_3d
from fe.mesh.mesh2d import mesh_from_poly
from fe.mesh.mesh3d import Mesh3D

ROOT = Path(__file__).resolve().parents[1]

# Reference RT1 moments of a manufactured field (sorted-vertex convention).
from tests.test_hdiv_mixed import _rt1_dofs_3d  # noqa: E402


def _heat_mesh():
    return mesh_from_poly(ROOT / "data" / "ModelHeatEquation.poly")


def _cell_flux(system, cell: int) -> np.ndarray:
    mesh = system.mesh
    dim = 3 if getattr(mesh, "dim", 2) == 3 else 2
    nodes = np.asarray(mesh.nodes, dtype=float)
    if dim == 2:
        geo = nodes[np.asarray(mesh.faces[cell])][:, :2]
        basis = shape_hdiv_2d(system.order, np.array([[1 / 3, 1 / 3]]), geo)
    else:
        geo = nodes[np.asarray(mesh.tetras[cell])]
        basis = shape_hdiv_3d(system.order, np.array([[0.25, 0.25, 0.25]]), geo)
    dof = hdiv_dof_map(mesh, system.order, cell)
    coefficients = system.u[np.asarray(dof.ids)]
    if system.order == 1:
        local = coefficients * dof.signs
    else:
        local = dof.transform @ coefficients
    return basis.N[0].T @ local


def _run_hdiv(tmp_path: Path, argv):
    options = parse_argv(["ModelHeatEquation", *argv])
    plan = api.plan_run(options=options)
    plan.output_dir = str(tmp_path)
    return api.dispatch(plan)


def test_uniform_flux_dofs_reproduce_a_linear_pressure_on_the_square():
    mesh = _heat_mesh()
    # The model's Right boundary carries label 3 and Left label 2.
    flux = uniform_flux_dofs(mesh, {3: (1.0, 0.0), 2: (1.0, 0.0)})
    assert flux.shape == (mesh.n_edges,)
    assert flux[0] == 0.0 and flux[2] == 0.0

    system = assemble_mixed_poisson(mesh, source=0.0, flux=flux, order=1)
    for cell in range(mesh.n_faces):
        assert np.allclose(_cell_flux(system, cell), (1.0, 0.0), atol=1e-12)

    # P0 pressure: the pinned cell is zero and the other equals x's cell mean.
    assert np.allclose(system.p, (0.0, 2.0 / 3.0), atol=1e-12)


def test_uniform_flux_dofs_3d_on_the_box(box_mesh):
    flux = uniform_flux_dofs(box_mesh, {1: (0.0, 0.0, 1.0), 2: (0.0, 0.0, 1.0)})
    assert flux.shape == (box_mesh.n_faces,)
    system = assemble_mixed_poisson(box_mesh, source=0.0, flux=flux, order=1)
    for cell in range(box_mesh.n_tetras):
        assert np.allclose(_cell_flux(system, cell), (0.0, 0.0, 1.0), atol=1e-10)


def test_uniform_flux_dofs_rejects_missing_labels_and_wrong_dimension():
    mesh = _heat_mesh()
    with pytest.raises(ValueError, match="no boundary entity"):
        uniform_flux_dofs(mesh, {99: (1.0, 0.0)})
    with pytest.raises(ValueError, match="needs a 2-component flux vector"):
        uniform_flux_dofs(mesh, {3: (1.0, 0.0, 0.0)})


def test_unknown_flux_boundary_name_is_rejected(tmp_path):
    options = parse_argv(
        ["ModelHeatEquation", "+formula", "em_dv_qs", "+flux", "Nope", "1", "0"]
    )
    plan = api.plan_run(options=options)
    plan.output_dir = str(tmp_path)
    with pytest.raises(ValueError, match="unknown boundary"):
        api.dispatch(plan)


@pytest.mark.triangle
def test_driver_writes_the_linear_flux_field(tmp_path):
    result = _run_hdiv(
        tmp_path,
        [
            "+formula",
            "em_dv_qs",
            "+flux",
            "Right",
            "1",
            "0",
            "+flux",
            "Left",
            "1",
            "0",
            "+field",
        ],
    )
    system = result.systems[0]
    assert system.n_hdiv == 5
    assert system.n_pressure == 2
    assert system.boundary.size == 4
    assert np.allclose(system.p, (0.0, 2.0 / 3.0), atol=1e-12)
    for cell in range(system.mesh.n_faces):
        assert np.allclose(_cell_flux(system, cell), (1.0, 0.0), atol=1e-12)

    summary = str(result)
    assert "mixed Poisson (RT0 x P0)" in summary
    assert "5 H(div) DOF, 2 pressure DOF" in summary

    field = tmp_path / "ModelHeatEquation_5e+09_hdiv.vtk"
    assert field.exists()
    lines = field.read_text().splitlines()
    start = lines.index("VECTORS flux float")
    vectors = [line.split() for line in lines[start + 1 : start + 3]]
    assert np.allclose(np.asarray(vectors, dtype=float), [[1, 0, 0], [1, 0, 0]])


@pytest.mark.triangle
def test_driver_rt1_zero_flux(tmp_path):
    result = _run_hdiv(
        tmp_path, ["+formula", "em_dv_qs", "+p", "2", "+source", "0"]
    )
    system = result.systems[0]
    assert system.order == 2
    assert system.n_pressure == system.mesh.n_nodes
    assert np.allclose(system.u, 0.0)
    assert np.allclose(system.p, 0.0)


@pytest.mark.triangle
def test_driver_rt1_uniform_flux_reproduces_the_manufactured_solution(tmp_path):
    """RT1 boundary moments from ``+flux``: ``u = (1, 0)`` and ``p = x + 1``.

    Both boundary labels carry the same vector ``(1, 0)``; since the Left
    boundary's outward normal is ``(-1, 0)`` the net flux is zero, matching
    the zero source.
    """
    result = _run_hdiv(
        tmp_path,
        [
            "+formula",
            "em_dv_qs",
            "+p",
            "2",
            "+source",
            "0",
            "+flux",
            "Right",
            "1",
            "0",
            "+flux",
            "Left",
            "1",
            "0",
        ],
    )
    system = result.systems[0]
    assert system.order == 2
    for cell in range(system.mesh.n_faces):
        assert np.allclose(_cell_flux(system, cell), (1.0, 0.0), atol=1e-10)
    nodes = np.asarray(system.mesh.nodes, dtype=float)[:, :2]
    assert np.allclose(system.p, nodes[:, 0] - nodes[0, 0], atol=1e-10)


@pytest.mark.triangle
def test_cli_out_switch_and_dry_run(tmp_path):
    code = cli_main(
        [
            "run",
            "ModelHeatEquation",
            "+formula",
            "em_dv_qs",
            "+flux",
            "Right",
            "1",
            "0",
            "+flux",
            "Left",
            "1",
            "0",
            "+field",
            "--out",
            str(tmp_path),
        ]
    )
    assert code == 0
    assert (tmp_path / "ModelHeatEquation_5e+09_hdiv.vtk").exists()

    plan = api.plan_run(
        argv=[
            "ModelHeatEquation",
            "+formula",
            "em_dv_qs",
            "+source",
            "3",
            "+flux",
            "Left",
            "0",
            "1",
        ]
    )
    assert plan.assembly == "em_dv_qs"
    assert plan.options.source == 3.0
    assert plan.options.flux_bnd == {"Left": [0.0, 1.0]}


def test_uniform_flux_dofs_reproduce_constant_flux_3d_rt1():
    """RT1 moments on a valid two-tet mesh: ``u`` constant, ``p = u . x``.

    The shared face (0, 1, 2) is interior (label 0); the other six faces
    carry label 7.  Face outward normals do not all agree with the sorted
    vertex normal, so this exercises the moment orientation signs.
    """
    nodes = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ]
    )
    tetras = np.array([[0, 1, 2, 3], [0, 1, 2, 4]], dtype=np.int64)
    edges = np.array(
        [
            [0, 1],
            [0, 2],
            [0, 3],
            [0, 4],
            [1, 2],
            [1, 3],
            [1, 4],
            [2, 3],
            [2, 4],
        ],
        dtype=np.int64,
    )
    faces = np.array(
        [
            [0, 1, 2],  # interior face, label 0
            [0, 1, 3],
            [0, 1, 4],
            [0, 2, 3],
            [0, 2, 4],
            [1, 2, 3],
            [1, 2, 4],
        ],
        dtype=np.int64,
    )
    face_labels = np.array([0, 7, 7, 7, 7, 7, 7], dtype=np.uint64)
    mesh = Mesh3D(
        nodes=nodes,
        tetras=tetras,
        tet_labels=np.ones(2, dtype=np.int64),
        edges=edges,
        edge_labels=np.zeros(edges.shape[0], dtype=np.uint64),
        faces=faces,
        face_labels=face_labels,
        name="tet pair",
    )
    mesh.normalize_order()
    mesh.build_tet_connectivity()

    u = np.array([0.3, -0.5, 0.8])
    flux = uniform_flux_dofs(mesh, {7: u.tolist()}, order=2)
    system = assemble_mixed_poisson(mesh, source=0.0, flux=flux, order=2)
    assert np.allclose(system.u, _rt1_dofs_3d(mesh, lambda at: u), atol=1e-12)
    assert np.allclose(system.p, nodes @ u, atol=1e-12)
    for cell in range(mesh.n_tetras):
        assert np.allclose(_cell_flux(system, cell), u, atol=1e-10)
