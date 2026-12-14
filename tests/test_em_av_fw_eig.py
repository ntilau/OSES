"""Tests for the 3D A-V domain eigenmode assembler (em_av_fw_eig).

These pin the [V, A] block assembly, the PerfectE Dirichlet collection on both
the scalar (V) and vector (A) blocks, the Schur-complement reduction, the
static-mode filter and the resonant-frequency computation on the same small
hand-built two-tetrahedron mesh used by test_em_e_fw_eig.
"""

from __future__ import annotations

import numpy as np
import pytest

from fe.core.assemblers import assemble_em_av_fw_eig
from fe.mesh.mesh3d import Mesh3D
from fe.mesh.poly_header import Boundary, Solid


def _two_tet_mesh() -> Mesh3D:
    """Two tetrahedra sharing face (1,2,3).

    Nodes: 0=(0,0,0), 1=(1,0,0), 2=(0,1,0), 3=(0,0,1), 4=(1,1,1).
    Tet 0 = (0,1,2,3), tet 1 = (1,2,3,4).  The three faces meeting at node 0
    are PEC (label 10); the three opposite outer faces are PerfectH (label 11).

    Boundary faces (belong to exactly one tet):
      (0,1,2) PEC, (0,1,3) PEC, (0,2,3) PEC,
      (1,2,4) open, (1,3,4) open, (2,3,4) open

    PEC edges: (0,1),(0,2),(0,3),(1,2),(1,3),(2,3)  -> 6 constrained
    All edges: the six above plus (1,4),(2,4),(3,4)  -> 9 total
    Free edges at order 1: (1,4),(2,4),(3,4)         -> 3 free vector DoFs

    Scalar (order-1, one per node): PEC-edge vertices {0,1,2,3} constrained;
    node 4 free -> 1 free scalar DoF.
    """
    nodes = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=float,
    )
    tetras = np.array([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=np.int64)
    tet_labels = np.ones(2, dtype=np.int64)

    faces = np.array(
        [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 4], [1, 3, 4], [2, 3, 4]],
        dtype=np.int64,
    )
    face_labels = np.array([10, 10, 10, 11, 11, 11], dtype=np.int64)

    edges = np.array(
        [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3], [1, 4], [2, 4], [3, 4]],
        dtype=np.int64,
    )
    edge_labels = np.zeros(9, dtype=np.int64)

    materials = {1: Solid(name="air", epsr=1.0, mur=1.0, sigma=0.0, tand=0.0,
                          material="air", label=1)}
    boundaries = [
        Boundary(name="PEC", label=10, type="PerfectE", num_modes=0),
        Boundary(name="OPEN", label=11, type="PerfectH", num_modes=0),
    ]
    mesh = Mesh3D(
        nodes=nodes, tetras=tetras, tet_labels=tet_labels,
        edges=edges, edge_labels=edge_labels,
        faces=faces, face_labels=face_labels,
        materials=materials, boundaries=boundaries, name="two_tet",
    )
    mesh.build_topology()
    return mesh


# ── assembly / bookkeeping ───────────────────────────────────────────────────


def test_free_dof_counts() -> None:
    """Three free vector DoFs, one free scalar DoF, at order 1."""
    mesh = _two_tet_mesh()
    system = assemble_em_av_fw_eig(mesh, 1.0, solve=False)
    assert system.dofnum_v == 9
    assert system.dofnum_s == 5
    assert system.dofnum == 14
    assert system.free_v.tolist() == [6, 7, 8]
    assert system.free_s.tolist() == [4]


def test_dirichlet_collects_pec_on_both_blocks() -> None:
    """PEC edges constrain vector edge DoFs and their endpoint scalar DoFs."""
    mesh = _two_tet_mesh()
    system = assemble_em_av_fw_eig(mesh, 1.0, solve=False)
    # Vector DoFs: edge index == edge id at order 1; the six PEC edges are
    # edge ids 0..5.
    assert system.dirichlet_v.tolist() == [0, 1, 2, 3, 4, 5]
    # Scalar DoFs: node id == node id at order 1; PEC-edge vertices are 0..3.
    assert system.dirichlet_s.tolist() == [0, 1, 2, 3]


def test_solve_false_returns_bookkeeping() -> None:
    """solve=False leaves eigenpairs empty but fills matrices and DOF sets."""
    mesh = _two_tet_mesh()
    system = assemble_em_av_fw_eig(mesh, 1.0, solve=False)
    assert system.eigenvalues.size == 0
    assert system.resonant_frequencies.size == 0
    assert system.eigenvectors is None
    assert system.n_modes == 0
    assert system.S_AA.shape == (9, 9)
    assert system.TT_VV.shape == (5, 5)
    assert system.TT_VA.shape == (5, 9)
    assert system.TT_AA.shape == (9, 9)


# ── eigen-solve ──────────────────────────────────────────────────────────────


def test_eigenvalues_are_real_and_nonnegative() -> None:
    mesh = _two_tet_mesh()
    system = assemble_em_av_fw_eig(mesh, 1e9, solve=True)
    assert system.solver == "dense"
    assert 0 < system.eigenvalues.size <= system.free_v.size
    np.testing.assert_allclose(system.eigenvalues.imag, 0.0, atol=1e-9)
    assert np.all(system.eigenvalues.real >= 0.0)


def test_static_modes_are_filtered() -> None:
    """No eigenvalue is (numerically) zero after the static filter."""
    mesh = _two_tet_mesh()
    system = assemble_em_av_fw_eig(mesh, 1e9, solve=True)
    scale = np.max(np.abs(system.eigenvalues.real)) if system.eigenvalues.size else 1.0
    assert np.all(system.eigenvalues.real > 1e-9 * max(scale, 1.0))


def test_resonant_frequencies_are_ordered() -> None:
    mesh = _two_tet_mesh()
    system = assemble_em_av_fw_eig(mesh, 1e9, solve=True)
    rf = system.resonant_frequencies
    assert np.all(np.diff(rf) >= 0.0)
    kc = system.cutoff_wavenumbers
    np.testing.assert_allclose(kc, np.sqrt(system.eigenvalues.real), atol=1e-9)
    np.testing.assert_allclose(rf, 299792458.0 * kc / (2.0 * np.pi), atol=1e-6)


def test_eigenvectors_have_zero_dirichlet_rows() -> None:
    mesh = _two_tet_mesh()
    system = assemble_em_av_fw_eig(mesh, 1e9, solve=True)
    assert system.eigenvectors is not None
    assert system.eigenvectors.shape[0] == system.dofnum_v
    np.testing.assert_allclose(
        system.eigenvectors[system.dirichlet_v, :], 0.0, atol=1e-12
    )


def test_n_modes_truncation() -> None:
    mesh = _two_tet_mesh()
    system = assemble_em_av_fw_eig(mesh, 1e9, n_modes=1, solve=True)
    assert system.n_modes <= 1
    assert system.eigenvalues.size <= 1
    assert system.resonant_frequencies.size <= 1


def test_solver_and_shift_accepted() -> None:
    mesh = _two_tet_mesh()
    for solver in ("dense", "arpack", "auto"):
        system = assemble_em_av_fw_eig(
            mesh, 1e9, solver=solver, shift=-1e-4, solve=True,
        )
        assert system.solver in ("dense", "arpack", "port")
        assert system.eigenvalues.size <= system.free_v.size


# ── guards ───────────────────────────────────────────────────────────────────


def test_2d_mesh_raises() -> None:
    """em_av_fw_eig is 3D only: a 2D triangular mesh raises ValueError."""
    from fe.mesh.mesh2d import Mesh2D

    nodes = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=float,
    )
    mesh = Mesh2D(
        nodes=nodes,
        faces=np.array([[0, 1, 2]], dtype=np.int64),
        face_labels=np.ones(1, dtype=np.int64),
        edges=np.array([[0, 1], [1, 2], [2, 0]], dtype=np.int64),
        edge_labels=np.zeros(3, dtype=np.uint64),
        n_boundary_edges=3,
    )
    mesh.normalize_order()
    mesh.build_2d_edge_connectivity()
    with pytest.raises(ValueError, match="3D tetrahedral mesh"):
        assemble_em_av_fw_eig(mesh, 1e9, solve=True)


def test_3d_without_waveports_not_available_via_atv() -> None:
    """em_atv_fw_eig on a 3D mesh with no waveports raises (domain now in em_av_fw_eig)."""
    from fe.core.assemblers import assemble_em_atv_fw_eig

    mesh = _two_tet_mesh()
    with pytest.raises(ValueError, match="WavePort/LumpedPort"):
        assemble_em_atv_fw_eig(mesh, 1e9, solve=False)
