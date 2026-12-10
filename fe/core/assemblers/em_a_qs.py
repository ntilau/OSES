"""2D/3D magnetostatics (``em_a_qs``) with nodal P1 elements.

Port of ``cpp/src/assemble_em_a_qs.cpp`` solving the vector-potential Poisson
equation ``∇ · ∇A = J`` (div grad A = J).

1. Number one DOF per mesh node in 2D (out-of-plane Az), three DOFs per node
   in 3D (Ax, Ay, Az).  The polynomial order is *not* used: the reference C++
   always assembles linear nodal elements, so ``+p`` changes nothing here.
2. Accumulate ``area * grad(N_i) . grad(N_j)`` per triangle (or
   ``volume * grad(N_i) . grad(N_j)`` per tetrahedron) into a triplet map.
3. Collect the endpoints of every ``PerfectE`` PLC segment as Dirichlet DOFs
   and set their prescribed A from ``+volt <name> <V>`` (default 0).
4. Assemble the boundary-current source: ``+cur <bnd> <I>`` distributes the
   entering current I across the nodes of each boundary edge/face.
5. Eliminate the Dirichlet rows and columns sequentially, in ascending DOF
   order, exactly as the reference C++ does -- the order is observable because
   each eliminated column updates the whole right-hand side.
6. Solve the complex system; ``splu`` stands in for MUMPS.

The reference C++ throws ``Null Right Hand Side`` when no boundary carries a
current or voltage; the port raises :class:`~.errors.NullRightHandSideError`
with the same message.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg

from ..element_matrix import tetrahedron_jacobian
from ..multigrid import LinearSolver, SolverOptions, nested_level_indices
from ...mesh.poly_header import Solid
from .errors import NullRightHandSideError
from ..shape3d import shape_3d

__all__ = [
    "EMASystem",
    "assemble_em_a_qs",
    "assemble_em_a_qs_3d",
]


@dataclass
class EMASystem:
    """Everything the magnetostatic assembler produced."""

    mesh: object
    freq: float
    order: int
    dof: int
    A: sp.csr_matrix
    B: np.ndarray
    dirichlet: np.ndarray
    #: The solved vector potential, ``(dof,)``; ``None`` when ``solve=False``.
    phi: Optional[np.ndarray] = None
    #: ``+volt`` values keyed by boundary name.
    voltages: Dict[str, float] = field(default_factory=dict)
    #: Magnetostatics have no ports; kept so :class:`SolverResult` can report.
    n_modes: int = 0
    S: Optional[np.ndarray] = None
    #: Solver diagnostics (method, iterations, residual, ...).
    solver_stats: Dict[str, object] = field(default_factory=dict)


def _bc_maps(boundaries) -> tuple:
    """``std::map`` semantics: a later boundary with the same label wins."""
    types: Dict[int, str] = {}
    names: Dict[int, str] = {}
    for bc in boundaries:
        types[int(bc.label)] = bc.type
        names[int(bc.label)] = bc.name
    return types, names


def _add_entry(rows: Dict[int, Dict[int, complex]], i: int, j: int, value) -> None:
    row = rows.setdefault(i, {})
    row[j] = row.get(j, 0.0) + value


def _face_gradient_matrix(mesh, face_id: int):
    """Return ``(area, G)`` for a 2D triangular face.

    ``G`` is the 3x2 physical-gradient matrix whose row ``i`` is
    ``(dN_i/dx, dN_i/dy)``.  The gradient is constant over a P1 triangle.
    """
    nodes = mesh.faces[face_id]
    x0, y0 = float(mesh.nodes[nodes[0], 0]), float(mesh.nodes[nodes[0], 1])
    x1, y1 = float(mesh.nodes[nodes[1], 0]), float(mesh.nodes[nodes[1], 1])
    x2, y2 = float(mesh.nodes[nodes[2], 0]), float(mesh.nodes[nodes[2], 1])

    j11, j12 = x1 - x0, y1 - y0
    j21, j22 = x2 - x0, y2 - y0
    det_j = j11 * j22 - j12 * j21
    area = 0.5 * abs(det_j)
    if area < 1e-30:
        return 0.0, np.zeros((3, 2), dtype=float)

    inv_j00 = j22 / det_j
    inv_j01 = -j12 / det_j
    inv_j10 = -j21 / det_j
    inv_j11 = j11 / det_j
    G = np.array(
        [
            [inv_j00 * (-1) + inv_j01 * (-1), inv_j10 * (-1) + inv_j11 * (-1)],
            [inv_j00 * 1 + inv_j01 * 0, inv_j10 * 1 + inv_j11 * 0],
            [inv_j00 * 0 + inv_j01 * 1, inv_j10 * 0 + inv_j11 * 1],
        ],
        dtype=float,
    )
    return area, G


def _stiffness_rows_2d(mesh) -> Dict[int, Dict[int, complex]]:
    """Accumulate per-triangle stiffness into a row→col→value map.

    ``area * grad(N_i)·grad(N_j)`` per P1 triangle.  The map is keyed
    ``[row][col]``, matching the oracle's
    ``std::map<pair<uword, uword>, complex>``.
    """
    rows: Dict[int, Dict[int, complex]] = {}
    for face_id in range(mesh.n_faces):
        nodes = mesh.faces[face_id]
        area, G = _face_gradient_matrix(mesh, face_id)
        if area < 1e-30:
            continue

        ke = area * (G @ G.T)
        local = [int(n) for n in nodes]
        for i in range(3):
            for j in range(3):
                _add_entry(rows, local[i], local[j], complex(ke[i, j]))
    return rows


def _apply_dirichlet(
    rows: Dict[int, Dict[int, complex]],
    cols: Dict[int, Dict[int, complex]],
    dirichlet: np.ndarray,
    rhs: Dict[int, complex],
    dof: int,
) -> np.ndarray:
    """Dirichlet elimination, sequential in ascending DOF order (oracle semantics).

    Zeroes each Dirichlet row/column, folds eliminated columns into the
    right-hand side, and places a unit pivot on the diagonal.  Mutates *rows*
    and *cols* in place and returns the condensed right-hand side.
    """
    brhs = np.zeros(dof, dtype=complex)
    for d in dirichlet:
        brhs[int(d)] = rhs.get(int(d), 0.0)

    dirichlet_set = set(int(d) for d in dirichlet)
    prescribed = {int(d): brhs[int(d)] for d in dirichlet}

    for d in dirichlet:
        d = int(d)
        # Zero the row (stored zeros stay in the structure, as in Armadillo).
        for col in rows.get(d, {}):
            rows[d][col] = 0.0
            if col in cols and d in cols[col]:
                cols[col][d] = 0.0
        # Eliminate the column.  Fold into free rows only, using the captured
        # prescribed value so no spurious coupling through Dirichlet nodes is
        # introduced.
        for row, value in list(cols.get(d, {}).items()):
            if row == d:
                continue
            rows.setdefault(row, {})[d] = 0.0
            cols[d][row] = 0.0
            if row in dirichlet_set:
                continue
            brhs[row] -= value * prescribed[d]
        # The Dirichlet row keeps its prescribed voltage: phi[d] == prescribed.
        brhs[d] = prescribed[d]
        rows.setdefault(d, {})[d] = 1.0
        cols.setdefault(d, {})[d] = 1.0
    return brhs


def assemble_em_a_qs(
    mesh,
    order: int = 1,
    voltages: Optional[Mapping[str, float]] = None,
    *,
    freq: float = 0.0,
    solve: bool = True,
    solver: Optional[SolverOptions] = None,
    currents: Optional[Mapping[str, float]] = None,
) -> EMASystem:
    """Assemble (and by default solve) the 2D magnetostatic system.

    Nodal P1 triangles: one DOF per node (out-of-plane Az), stiffness
    ``area * grad(N_i)·grad(N_j)`` per triangle.  Boundary current ``+cur
    <bnd> <I>`` distributes the entering current I across the nodes of each
    PerfectE boundary edge; ``+volt <bnd> <V>`` prescribes A as Dirichlet data.
    """
    voltages = dict(voltages or {})
    currents = dict(currents or {})
    dof = int(mesh.n_nodes)

    rows = _stiffness_rows_2d(mesh)

    cols: Dict[int, Dict[int, complex]] = {}
    for i, line in rows.items():
        for j, value in line.items():
            cols.setdefault(j, {})[i] = value

    bc_types, bc_names = _bc_maps(mesh.boundaries)
    dirichlet: List[int] = []
    rhs: Dict[int, complex] = {}

    # ── PerfectE voltages and boundary currents ─────────────────────────
    for edge_id in range(int(mesh.n_boundary_edges)):
        marker = int(mesh.edge_labels[edge_id])
        if bc_types.get(marker) != "PerfectE":
            continue
        value = float(voltages.get(bc_names[marker], 0.0))
        n0 = int(mesh.edges[edge_id, 0])
        n1 = int(mesh.edges[edge_id, 1])
        dirichlet.append(n0)
        dirichlet.append(n1)
        if value != 0.0:
            rhs[n0] = complex(value, 0.0)
            rhs[n1] = complex(value, 0.0)

    # ── Boundary current source: +cur <bnd> <I> ─────────────────────────
    # Collect every node touched by a current-carrying boundary, then
    # distribute I equally across the unique nodes of that boundary.
    boundary_nodes: Dict[str, List[int]] = {}
    for edge_id in range(int(mesh.n_boundary_edges)):
        marker = int(mesh.edge_labels[edge_id])
        if bc_types.get(marker) != "PerfectE":
            continue
        bname = bc_names[marker]
        current = float(currents.get(bname, 0.0))
        if current == 0.0:
            continue
        boundary_nodes.setdefault(bname, []).extend(
            [int(mesh.edges[edge_id, 0]), int(mesh.edges[edge_id, 1])]
        )

    for bname, nodes in boundary_nodes.items():
        current = float(currents[bname])
        unique_nodes = list(set(nodes))
        per_node = current / len(unique_nodes)
        for n in unique_nodes:
            rhs[n] = rhs.get(n, 0.0) + complex(per_node, 0.0)

    dirichlet = np.unique(np.asarray(dirichlet, dtype=np.int64))
    brhs = _apply_dirichlet(rows, cols, dirichlet, rhs, dof)

    # ── sparse assembly ─────────────────────────────────────────────────
    a_rows: List[int] = []
    a_cols: List[int] = []
    a_vals: List[complex] = []
    for i, line in rows.items():
        for j, value in line.items():
            a_rows.append(i)
            a_cols.append(j)
            a_vals.append(value)

    matrix = sp.csr_matrix(
        (np.asarray(a_vals, dtype=complex), (a_rows, a_cols)),
        shape=(dof, dof),
    )
    matrix.sum_duplicates()

    b = np.zeros((dof, 1), dtype=complex)
    for row, value in enumerate(brhs):
        if value != 0.0:
            b[row, 0] = value
    if not np.any(b != 0.0):
        raise NullRightHandSideError("Null Right Hand Side")

    phi = None
    stats: Dict[str, object] = {}
    if solve:
        levels = nested_level_indices(
            mesh, 1, np.arange(dof, dtype=np.int64), kind="scalar"
        )
        solution, stats = LinearSolver(
            matrix, opts=solver, levels=levels, is_spd=True
        ).solve_with_stats(b)
        phi = solution[:, 0]

    return EMASystem(
        mesh=mesh,
        freq=float(freq),
        order=int(order),
        dof=dof,
        A=matrix,
        B=b,
        dirichlet=dirichlet,
        phi=phi,
        voltages=voltages,
        solver_stats=stats,
    )


def assemble_em_a_qs_3d(
    mesh,
    order: int = 1,
    voltages: Optional[Mapping[str, float]] = None,
    *,
    freq: float = 0.0,
    solve: bool = True,
    solver: Optional[SolverOptions] = None,
    currents: Optional[Mapping[str, float]] = None,
) -> EMASystem:
    """Assemble (and by default solve) the 3D magnetostatic system.

    Nodal P1 tetrahedra: three DOFs per node (Ax, Ay, Az), block-diagonal
    stiffness ``volume * grad(N_i)·grad(N_j)`` per tetrahedron repeated for
    each component.  Boundary current ``+cur <bnd> <I>`` distributes the
    entering current I across the nodes of each PerfectE boundary face;
    ``+volt <bnd> <V>`` prescribes A as Dirichlet data on all three components.
    """
    voltages = dict(voltages or {})
    currents = dict(currents or {})
    dof = int(3 * mesh.n_nodes)
    mesh.build_topology()

    centre = np.array([[0.25, 0.25, 0.25]])
    rows: Dict[int, Dict[int, complex]] = {}
    for tet_id in range(mesh.n_tetras):
        geo = mesh.tet_geo(tet_id)
        det_j, inv_j = tetrahedron_jacobian(geo)
        volume = det_j / 6.0
        grad = shape_3d(1, centre, inv_j).dNs[0]  # (4, 3) physical gradients
        ke = volume * (grad @ grad.T)  # (4, 4) scalar stiffness
        nodes = [int(n) for n in mesh.tetras[tet_id]]
        for i in range(4):
            for j in range(4):
                val = complex(ke[i, j])
                for c in range(3):
                    _add_entry(rows, 3 * nodes[i] + c, 3 * nodes[j] + c, val)

    cols: Dict[int, Dict[int, complex]] = {}
    for i, line in rows.items():
        for j, value in line.items():
            cols.setdefault(j, {})[i] = value

    bc_types, bc_names = _bc_maps(mesh.boundaries)
    dirichlet: List[int] = []
    rhs: Dict[int, complex] = {}

    # ── PerfectE voltages on boundary faces ─────────────────────────────
    for boundary in mesh.boundaries:
        if bc_types.get(int(boundary.label)) != "PerfectE":
            continue
        value = float(voltages.get(boundary.name, 0.0))
        for face_id in mesh.faces_for_boundary(boundary):
            for node in mesh.faces[face_id]:
                n = int(node)
                dirichlet.extend([3 * n, 3 * n + 1, 3 * n + 2])
                if value != 0.0:
                    v = complex(value, 0.0)
                    rhs[3 * n] = v
                    rhs[3 * n + 1] = v
                    rhs[3 * n + 2] = v

    # ── Boundary current source: +cur <bnd> <I> ─────────────────────────
    boundary_nodes: Dict[str, List[int]] = {}
    for boundary in mesh.boundaries:
        if bc_types.get(int(boundary.label)) != "PerfectE":
            continue
        bname = boundary.name
        current = float(currents.get(bname, 0.0))
        if current == 0.0:
            continue
        for face_id in mesh.faces_for_boundary(boundary):
            for node in mesh.faces[face_id]:
                boundary_nodes.setdefault(bname, []).append(int(node))

    for bname, nodes in boundary_nodes.items():
        current = float(currents[bname])
        unique_nodes = list(set(nodes))
        per_node = current / len(unique_nodes)
        for n in unique_nodes:
            v = complex(per_node, 0.0)
            rhs[3 * n] = rhs.get(3 * n, 0.0) + v
            rhs[3 * n + 1] = rhs.get(3 * n + 1, 0.0) + v
            rhs[3 * n + 2] = rhs.get(3 * n + 2, 0.0) + v

    dirichlet = np.unique(np.asarray(dirichlet, dtype=np.int64))
    brhs = _apply_dirichlet(rows, cols, dirichlet, rhs, dof)

    # ── sparse assembly ─────────────────────────────────────────────────
    a_rows: List[int] = []
    a_cols: List[int] = []
    a_vals: List[complex] = []
    for i, line in rows.items():
        for j, value in line.items():
            a_rows.append(i)
            a_cols.append(j)
            a_vals.append(value)

    matrix = sp.csr_matrix(
        (np.asarray(a_vals, dtype=complex), (a_rows, a_cols)),
        shape=(dof, dof),
    )
    matrix.sum_duplicates()

    b = np.zeros((dof, 1), dtype=complex)
    for row, value in enumerate(brhs):
        if value != 0.0:
            b[row, 0] = value
    if not np.any(b != 0.0):
        raise NullRightHandSideError("Null Right Hand Side")

    phi = None
    stats: Dict[str, object] = {}
    if solve:
        # Nodal P1 in 3D carries three identical scalar blocks (Ax, Ay, Az)
        # numbered [x0, y0, z0, x1, y1, z1, ...], so each p-level keeps a node
        # prefix: level positions are ``arange(3 * n_kept_nodes)``.
        scalar_levels = nested_level_indices(
            mesh, 1, np.arange(mesh.n_nodes, dtype=np.int64), kind="scalar"
        )
        levels = [
            np.arange(3 * int(level.size), dtype=np.int64) for level in scalar_levels
        ]
        solution, stats = LinearSolver(
            matrix, opts=solver, levels=levels, is_spd=True
        ).solve_with_stats(b)
        phi = solution[:, 0]

    return EMASystem(
        mesh=mesh,
        freq=float(freq),
        order=int(order),
        dof=dof,
        A=matrix,
        B=b,
        dirichlet=dirichlet,
        phi=phi,
        voltages=voltages,
        solver_stats=stats,
    )
