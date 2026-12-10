"""2D electrostatics (``em_v_qs``) with nodal P1 triangles.

Line-by-line port of the ``msh->nTetras == 0`` branch of
``cpp/src/assemble_em_v_qs.cpp``:

1. Number one DOF per mesh node (``sys.set_dofnum(nNodes)``).  The polynomial
   order is *not* used: the reference C++ always assembles linear nodal elements in
   2D, so ``+p`` changes nothing here.
2. Accumulate ``area * epsr * grad(N_i) . grad(N_j)`` per triangle into a
   triplet map.  ``epsr`` comes from the material whose ``#Solids`` line index
   equals the triangle's region attribute (default 1.0).
3. Collect the endpoints of every ``PerfectE`` PLC segment as Dirichlet DOFs
   and set their prescribed voltage from ``+volt <name> <V>`` (default 0).
4. Eliminate the Dirichlet rows and columns sequentially, in ascending DOF
   order, exactly as the reference C++ does -- the order is observable because each
   eliminated column updates the whole right-hand side.
5. Solve the non-symmetric complex system; ``splu`` stands in for MUMPS.

The reference C++ throws ``Null Right Hand Side`` when no boundary carries a voltage;
the port raises :class:`~.errors.NullRightHandSideError` (a ``RuntimeError``)
with the same message.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Union

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg

from ..element_matrix import tetrahedron_jacobian
from ..multigrid import LinearSolver, SolverOptions, nested_level_indices
from ...mesh.poly_header import Solid
from .errors import NullRightHandSideError
from ..shape3d import shape_3d

__all__ = [
    "EMVSystem",
    "assemble_em_v_qs",
    "assemble_em_v_qs_3d",
]


@dataclass
class EMVSystem:
    """Everything the 2D electrostatic assembler produced."""

    mesh: object
    freq: float
    order: int
    dof: int
    A: sp.csr_matrix
    B: np.ndarray
    dirichlet: np.ndarray
    #: The solved nodal potential, ``(dof,)``; ``None`` when ``solve=False``.
    phi: Optional[np.ndarray] = None
    #: Potential from pass 1 of a two-pass run; ``None`` for single-pass.
    phi_pass1: Optional[np.ndarray] = None
    #: Final per-label (2,2) permittivity tensors used in the last pass.
    tensors: Optional[Dict[int, np.ndarray]] = None
    #: Number of passes performed (1 or 2).
    n_passes: int = 1
    #: ``+volt`` values keyed by boundary name.
    voltages: Dict[str, float] = field(default_factory=dict)
    #: Electrostatics have no ports; kept so :class:`SolverResult` can report.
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


def _resolve_tensors(
    mesh, tensor_materials: Optional[Dict[int, np.ndarray]]
) -> Dict[int, Optional[np.ndarray]]:
    """Map each face label -> (2,2) permittivity tensor or ``None`` (scalar).

    Precedence: ``tensor_materials`` override &gt; ``Solid.epsr_tensor`` &gt; scalar.
    Returns one entry per face; ``None`` means "use the scalar ``epsr * I`` path".
    """
    tensors: Dict[int, Optional[np.ndarray]] = {}
    for face_id in range(mesh.n_faces):
        label = int(mesh.face_labels[face_id])
        eps = None
        if tensor_materials is not None and label in tensor_materials:
            eps = np.asarray(tensor_materials[label], dtype=float).reshape(2, 2)
        else:
            solid = mesh.material_for_face(face_id)
            if solid is not None and solid.epsr_tensor is not None:
                eps = np.asarray(solid.epsr_tensor, dtype=float).reshape(2, 2)
        tensors[label] = eps
    return tensors


def _stiffness_rows(
    mesh, tensor_materials: Optional[Dict[int, np.ndarray]] = None
) -> Dict[int, Dict[int, complex]]:
    """Accumulate per-triangle stiffness into a row→col→value map.

    With no ``tensor_materials`` (or no tensor for a face), this is the
    existing scalar path ``area * epsr * grad(N_i)·grad(N_j)``.  When a
    (2,2) tensor ``eps`` applies to a face, the element matrix becomes
    ``area * G @ eps @ G.T``, i.e. ``grad(N_i)^T · eps · grad(N_j)``.
    ``eps = epsr * I`` reduces exactly to the scalar case.

    The map is keyed ``[row][col]``, matching the oracle's
    ``std::map<pair<uword, uword>, complex>``.  Stored zeros are kept: the
    Dirichlet sweep below relies on the same explicit-zero structure as
    Armadillo's ``SpMat``.
    """
    face_tensors = _resolve_tensors(mesh, tensor_materials)
    rows: Dict[int, Dict[int, complex]] = {}
    for face_id in range(mesh.n_faces):
        nodes = mesh.faces[face_id]
        area, G = _face_gradient_matrix(mesh, face_id)
        if area < 1e-30:
            continue

        solid = mesh.material_for_face(face_id)
        epsr = 1.0 if solid is None else float(solid.epsr)
        eps = face_tensors[int(mesh.face_labels[face_id])]
        if eps is not None:
            ke = area * (G @ eps @ G.T)
        else:
            scale = area * epsr
            ke = scale * (G @ G.T)

        local = [int(n) for n in nodes]
        for i in range(3):
            for j in range(3):
                _add_entry(rows, local[i], local[j], complex(ke[i, j]))
    return rows


def _element_E_mag_by_label(mesh, phi) -> Dict[int, float]:
    """Return ``|E| = |-grad(phi)|`` per triangle, aggregated by face label.

    For a P1 triangle the gradient is constant, so ``E = -(G.T @ phi_nodes)``
    is constant per element.  The per-label magnitude is the max over elements
    carrying that label, so the strongest field in a region drives its material
    update.
    """
    e_mag: Dict[int, float] = {}
    for face_id in range(mesh.n_faces):
        area, G = _face_gradient_matrix(mesh, face_id)
        if area < 1e-30:
            continue
        nodes = [int(n) for n in mesh.faces[face_id]]
        phi_nodes = np.asarray([phi[n] for n in nodes], dtype=complex)
        grad = G.T @ phi_nodes  # (dphi/dx, dphi/dy)
        e_mag_element = float(np.hypot(grad[0].real, grad[1].real))
        label = int(mesh.face_labels[face_id])
        prev = e_mag.get(label)
        if prev is None or e_mag_element > prev:
            e_mag[label] = e_mag_element
    return e_mag


def _kerr_default(solid: Solid, e_mag: float) -> float:
    """Default Kerr-like permittivity update: ``epsr * (1 + chi * |E|^2)``."""
    chi = 1e-4
    return float(solid.epsr) * (1.0 + chi * e_mag * e_mag)


def _update_tensors(
    mesh,
    e_mag_by_label: Dict[int, float],
    material_update: Callable[[Solid, float], float],
) -> Dict[int, np.ndarray]:
    """Build per-label (2,2) tensors from the material update callback.

    The callback returns a new scalar epsr per region; the tensor is
    ``new_epsr * I`` (isotropic update).  Regions without a Solid keep the
    scalar vacuum path and are left out of the result.
    """
    tensors: Dict[int, np.ndarray] = {}
    for label, solid in mesh.materials.items():
        e_mag = e_mag_by_label.get(int(label), 0.0)
        new_epsr = material_update(solid, e_mag)
        tensors[int(label)] = float(new_epsr) * np.eye(2)
    return tensors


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

    The prescribed value of each Dirichlet DOF is captured *before* the
    elimination loop.  Earlier eliminations must not corrupt it: folding a
    column using a already-modified ``brhs[d]`` would inject coupling *through*
    Dirichlet nodes into the free right-hand side, and leaving ``brhs[d]``
    modified would make the solved value at a Dirichlet node differ from its
    prescribed voltage.  Each Dirichlet row therefore keeps ``brhs[d] ==
    prescribed[d]`` so that ``phi[d]`` equals the applied voltage exactly.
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
        # introduced.  Dirichlet rows are not folded: their column entry is
        # zeroed here and their whole row is zeroed when their own turn comes.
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


def assemble_em_v_qs(
    mesh,
    order: int = 1,
    voltages: Optional[Mapping[str, float]] = None,
    *,
    freq: float = 0.0,
    solve: bool = True,
    solver: Optional[SolverOptions] = None,
    tensor_materials: Optional[Dict[int, np.ndarray]] = None,
    two_pass: bool = False,
    material_update: Optional[Callable[[Solid, float], float]] = None,
) -> EMVSystem:
    """Assemble (and by default solve) the 2D electrostatic system.

    Parameters
    ----------
    mesh : fe.mesh.mesh2d.Mesh2D
        Mesh from :func:`fe.mesh.mesh2d.mesh_from_poly`.
    order : int
        Accepted for signature symmetry with the other assemblers; the 2D
        branch of the oracle ignores it.
    voltages : mapping, optional
        ``+volt <boundary name> <V>`` values, keyed by boundary name.
    freq : float
        Frequency in Hz, stored on the result.  Electrostatics ignore it.
    solve : bool
        When ``False`` only the eliminated matrix and right-hand side are
        built (the oracle's ``Null Right Hand Side`` check still applies).
    tensor_materials : mapping, optional
        Per-region-label (2,2) permittivity tensors, overriding both the
        scalar ``epsr`` and ``Solid.epsr_tensor``.  Labels absent from the
        mapping keep their scalar ``epsr * I`` path.
    two_pass : bool
        When ``True``, run a second pass: solve pass 1, compute
        ``E = -grad(phi)`` per element, call ``material_update`` per region
        to obtain a new epsr, reassemble with the updated tensors and solve
        again.  The returned ``phi`` is the pass-2 potential.
    material_update : callable, optional
        ``material_update(solid, |E|) -> new_epsr``.  Defaults to a Kerr-like
        update ``epsr * (1 + chi * |E|^2)`` with ``chi = 1e-4``.

    The single-pass scalar path (``tensor_materials=None``,
    ``two_pass=False``) is unchanged from the reference port: stiffness
    ``area * epsr * grad(N_i)·grad(N_j)`` per triangle, sequential Dirichlet
    elimination in ascending DOF order, then a direct solve.
    """
    voltages = dict(voltages or {})
    dof = int(mesh.n_nodes)

    def _run_pass(current_tensors):
        # ── nodal P1 stiffness ──────────────────────────────────────────
        # ``std::map<std::pair<row, col>, value>``: rows[d][c] is the
        # accumulation, and ``cols`` mirrors it for the column sweep below.
        rows = _stiffness_rows(mesh, current_tensors)

        cols: Dict[int, Dict[int, complex]] = {}
        for i, line in rows.items():
            for j, value in line.items():
                cols.setdefault(j, {})[i] = value

        # ── PerfectE voltages ───────────────────────────────────────────
        bc_types, bc_names = _bc_maps(mesh.boundaries)
        dirichlet: List[int] = []
        rhs: Dict[int, complex] = {}
        # ``Savefield`` runs before assembly, so the oracle still sees only
        # the PLC segments here; ``mesh_from_poly`` has already appended
        # interior edges, and ``n_boundary_edges`` marks where the original
        # ones end.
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

        dirichlet = np.unique(np.asarray(dirichlet, dtype=np.int64))
        brhs = _apply_dirichlet(rows, cols, dirichlet, rhs, dof)

        # ── sparse assembly ─────────────────────────────────────────────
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
        return matrix, b, dirichlet, phi, stats

    # ── Pass 1 ──────────────────────────────────────────────────────────
    matrix1, b1, dirichlet1, phi1, stats1 = _run_pass(tensor_materials)

    if not two_pass:
        return EMVSystem(
            mesh=mesh,
            freq=float(freq),
            order=int(order),
            dof=dof,
            A=matrix1,
            B=b1,
            dirichlet=dirichlet1,
            phi=phi1,
            tensors=tensor_materials,
            n_passes=1,
            voltages=voltages,
            solver_stats=stats1,
        )

    # ── Pass 2: update permittivity from the pass-1 E field ─────────────
    update = material_update or _kerr_default
    e_mag_by_label = _element_E_mag_by_label(mesh, phi1)
    tensors2 = _update_tensors(mesh, e_mag_by_label, update)
    matrix2, b2, dirichlet2, phi2, stats2 = _run_pass(tensors2)

    return EMVSystem(
        mesh=mesh,
        freq=float(freq),
        order=int(order),
        dof=dof,
        A=matrix2,
        B=b2,
        dirichlet=dirichlet2,
        phi=phi2,
        phi_pass1=phi1,
        tensors=tensors2,
        n_passes=2,
        voltages=voltages,
        solver_stats={
            **stats2,
            "n_passes": 2,
            "pass1": stats1,
            "pass2": stats2,
        },
    )


def assemble_em_v_qs_3d(
    mesh,
    order: int = 1,
    voltages: Optional[Mapping[str, float]] = None,
    *,
    freq: float = 0.0,
    solve: bool = True,
    solver: Optional[SolverOptions] = None,
) -> EMVSystem:
    """Assemble (and by default solve) the 3D electrostatic system.

    Nodal P1 tetrahedra: one DOF per mesh node, stiffness
    ``∫ epsr grad(N_i) . grad(N_j) dV`` accumulated per tetrahedron.
    Dirichlet values come from ``PerfectE`` boundary faces via ``+volt``.

    The polynomial *order* is accepted for signature symmetry with the other
    assemblers; the reference C++ always assembles linear nodal elements in
    electrostatics, so ``+p`` changes nothing here.
    """
    voltages = dict(voltages or {})
    dof = int(mesh.n_nodes)
    mesh.build_topology()

    # ── nodal P1 stiffness, one tetrahedron at a time ───────────────────────
    # For linear shape functions the gradient is constant over a tet, so a
    # single quadrature point is exact: Ke = V * epsr * gradN @ gradN.T.
    rows: Dict[int, Dict[int, complex]] = {}
    centre = np.array([[0.25, 0.25, 0.25]])
    for tet_id in range(mesh.n_tetras):
        geo = mesh.tet_geo(tet_id)
        det_j, inv_j = tetrahedron_jacobian(geo)
        volume = det_j / 6.0
        solid = mesh.material_for_tet(tet_id)
        epsr = 1.0 if solid is None else float(solid.epsr)
        grad = shape_3d(1, centre, inv_j).dNs[0]  # (4, 3) physical gradients
        ke = volume * epsr * (grad @ grad.T)
        nodes = [int(n) for n in mesh.tetras[tet_id]]
        for i in range(4):
            for j in range(4):
                _add_entry(rows, nodes[i], nodes[j], complex(ke[i, j]))

    cols: Dict[int, Dict[int, complex]] = {}
    for i, line in rows.items():
        for j, value in line.items():
            cols.setdefault(j, {})[i] = value

    # ── PerfectE voltages on boundary faces ─────────────────────────────────
    bc_types, bc_names = _bc_maps(mesh.boundaries)
    dirichlet: List[int] = []
    rhs: Dict[int, complex] = {}
    for boundary in mesh.boundaries:
        if bc_types.get(int(boundary.label)) != "PerfectE":
            continue
        value = float(voltages.get(boundary.name, 0.0))
        for face_id in mesh.faces_for_boundary(boundary):
            for node in mesh.faces[face_id]:
                node = int(node)
                dirichlet.append(node)
                if value != 0.0:
                    rhs[node] = complex(value, 0.0)

    dirichlet = np.unique(np.asarray(dirichlet, dtype=np.int64))
    brhs = _apply_dirichlet(rows, cols, dirichlet, rhs, dof)

    # ── sparse assembly ─────────────────────────────────────────────────────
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
    solver_stats: Dict[str, object] = {}
    if solve:
        levels = nested_level_indices(
            mesh, 1, np.arange(dof, dtype=np.int64), kind="scalar"
        )
        solution, solver_stats = LinearSolver(
            matrix, opts=solver, levels=levels, is_spd=True
        ).solve_with_stats(b)
        phi = solution[:, 0]

    return EMVSystem(
        mesh=mesh,
        freq=float(freq),
        order=int(order),
        dof=dof,
        A=matrix,
        B=b,
        dirichlet=dirichlet,
        phi=phi,
        voltages=voltages,
        solver_stats=solver_stats,
    )
