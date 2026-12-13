"""2D transmission-line cross-section eigenmode analysis.

The formulation is the same as the ``em_e_fw`` wave-port mode computation
(``assembler::compute_waveport_modes``): the scalar (H1) block is eliminated
with the Zhu-Cangellaris Schur complement and the edge-only generalized
pencil is solved

.. math::

    A_{tt} v = \\lambda B_{schur} v, \\qquad
    A_{tt} = S_t - k_0^2 T_t, \\qquad
    B_{schur} = T_{t2} - G (S_z - k_0^2 T_z)^{-1} G^H.

The physical modes (``k_c^2 = k_0^2 + \\lambda > 0``) are ordered TE10-first by
ascending cutoff wavenumber and reported as

.. math::

    \\beta = \\operatorname{Re}\\sqrt{k_0^2 - k_c^2}, \\qquad
    \\alpha = \\operatorname{Im}\\sqrt{k_0^2 - k_c^2}, \\qquad
    k_c = \\sqrt{|k_0^2 - (\\beta + j\\alpha)^2|}.

``EMETZEigSystem.mode_beta`` stores ``beta + 1j*alpha`` (the waveport
convention: real part is propagation, imaginary part attenuation).  The mode
vectors are B-orthonormalized exactly as in the reference implementation

.. math::

    \\text{ModeVec} = V \\, (V^T B_{schur} V)^{-1/2},

and the modal coefficients use ``sqrt(j k_0 Z_0 / beta)``.

Dirichlet boundaries
--------------------

``PerfectE`` mesh edges constrain both the H(curl) edge DOFs and the H1 trace
DOFs on that edge (vertices and edge-interior levels at order >= 2).  As in
the 3D waveport path, face-interior scalar DOFs are not removed.

Solver
------

``"auto"`` and ``"arpack"`` try shift-invert ARPACK on
``A_tt/shift - B_schur`` with ``which="LM"`` and fall back to the dense
generalized solve when ARPACK does not converge or returns too few physical
modes.  ``"dense"`` forces the dense solve.  ``"arnoldi"`` is a deprecated
alias for ARPACK.  The default shift is ``-k0^2 * maxepsr * maxmur``.

The Schur complement is dense (``numt x numt``), exactly as in the waveport
formulation; very large cross-sections (e.g. ``Coaxial``) need correspondingly
large memory.

Compatibility
-------------

``ortho``, ``use_t_block`` and ``t_block`` are accepted but have no effect:
the Schur-complement formulation needs neither the Cangellaris ``OO``
projection nor the extended T-matrix variant.  ``prev_beta`` still reorders
the selected modes by nearest ``|mode_beta|`` across a frequency sweep.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg

from ...constants import C0, PI
from ..dof import face_dof_map, scalar_dof_count, vector_dof_count
from ..element_matrix import element_matrices_2d_mixed
from ..multigrid import nested_level_indices
from .port_pencil import (
    _DBL_MIN,
    _GAMMA_TOL,
    _port_reduced_pencil,
    _port_eigenpairs_arpack_block,
    postprocess_modes,
    solve_reduced_pencil,
)

__all__ = ["EMETZEigSystem", "assemble_em_etz_fw_eig"]


@dataclass
class EMETZEigSystem:
    """Everything the cross-section eigenproblem produced at one frequency."""

    mesh: object
    freq: float
    order: int
    k0: float
    kk: float
    dof: int
    n_edge_dofs: int
    n_node_dofs: int
    free_edges: np.ndarray
    dirichlet: np.ndarray
    shift: float
    #: ``beta + 1j*alpha`` per mode (waveport convention), TE10-first.
    mode_beta: np.ndarray = field(default_factory=lambda: np.zeros(0, complex))
    #: Actual solver path: ``"dense"``, ``"arpack"`` or ``"multilevel"``.
    solver: str = "dense"
    #: Solver diagnostics (method, levels, residual, fallback flag, ...).
    solver_stats: Dict[str, object] = field(default_factory=dict)
    #: DOF count per p-level, finest first.
    level_sizes: List[int] = field(default_factory=list)
    #: Number of p-levels used (single-level paths report 1).
    n_levels: int = 1
    #: Free scalar (H1) node DOFs after PerfectE elimination.
    free_nodes: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    #: Scalar DOFs constrained by PerfectE boundaries.
    dirichlet_nodes: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    #: B-orthonormalized mode vectors ``(numt, n_modes)``.
    mode_vec: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), complex))
    #: Modal coefficient vectors ``(numt, n_modes)``.
    mode_vecf: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), complex))
    #: Global edge DOF numbers matching ``mode_vec`` rows (``free_edges``).
    mode_vecdof: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    #: Sparse blocks, kept for inspection and for the parity fixtures.
    St: Optional[sp.csr_matrix] = None
    Tt: Optional[sp.csr_matrix] = None
    Tt2: Optional[sp.csr_matrix] = None
    Sz: Optional[sp.csr_matrix] = None
    Tz: Optional[sp.csr_matrix] = None
    G: Optional[sp.csr_matrix] = None

    @property
    def n_modes(self) -> int:
        return int(self.mode_beta.size)

    @property
    def beta(self) -> np.ndarray:
        return np.real(self.mode_beta)

    @property
    def alpha(self) -> np.ndarray:
        return np.imag(self.mode_beta)

    @property
    def kc(self) -> np.ndarray:
        return np.sqrt(np.abs(self.k0 * self.k0 - self.mode_beta**2))

    @property
    def propagating(self) -> np.ndarray:
        return (np.abs(self.alpha) < _GAMMA_TOL) & (self.beta > 0.0)

    @property
    def S(self) -> None:
        """The cross-section problem produces no S-parameters."""
        return None



def _bc_type_map(boundaries: Sequence) -> Dict[int, str]:
    """``std::map<label, type>``: a later boundary with the same label wins."""
    types: Dict[int, str] = {}
    for bc in boundaries:
        types[int(bc.label)] = bc.type
    return types


def _triplets(rows: np.ndarray, cols: np.ndarray, block: np.ndarray):
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    values = np.asarray(block, dtype=complex)
    return (
        np.repeat(rows, cols.size),
        np.tile(cols, rows.size),
        values.ravel(),
    )


def _add(pieces, shape) -> sp.csr_matrix:
    rows = np.concatenate([piece[0] for piece in pieces]) if pieces else np.zeros(0, np.int64)
    cols = np.concatenate([piece[1] for piece in pieces]) if pieces else np.zeros(0, np.int64)
    vals = np.concatenate([piece[2] for piece in pieces]) if pieces else np.zeros(0, complex)
    matrix = sp.coo_matrix((vals, (rows, cols)), shape=shape, dtype=complex)
    matrix.sum_duplicates()
    return matrix.tocsr()


def _vector_local_edge_indices(order: int) -> list:
    """For each H(curl) column of ``face_dof_map``, the local geometric edge
    index (0, 1, 2) it corresponds to, or ``None`` for face/interior DOFs.

    Mirrors the column layout of :func:`fe.core.dof.face_dof_map`:

    * order 1:  [e0, e1, e2]
    * order 2:  [e0, e1, e2] (level 0), [e0, e1, e2] (level 1), [face, face]
    * order 3:  levels 0-2 then face DOFs
    * order 4:  edge levels 0-3 contiguous, then face DOFs

    The three geometric edges of a face are ordered as in Shape.cpp's 2D edge
    functions: column 0 = edge (n1, n2), column 1 = edge (n0, n2),
    column 2 = edge (n0, n1).
    """
    if order == 1:
        return [0, 1, 2]
    if order == 2:
        return [0, 1, 2, 0, 1, 2, None, None]
    if order == 3:
        return [0, 1, 2, 0, 1, 2, None, None, 0, 1, 2, None, None, None, None]
    # order 4: edge levels 0-3 contiguous (cols 0-11), then face DOFs (cols 12-23)
    return [0, 1, 2, 0, 1, 2, None, None, 0, 1, 2, None, None, None, None,
            0, 1, 2, None, None, None, None, None, None]


def _orientation_signs(order: int, nodes: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Per-H(curl)-column orientation sign of one face.

    The mesh stores every edge sorted ascending (``min -> max``) and the faces
    are index-sorted, so the geometric direction of each local edge
    (``(n1, n2)``, ``(n0, n2)``, ``(n0, n1)`` as in Shape.cpp) is lost.  The C++
    oracle keeps directed edges, which makes adjacent triangles traverse shared
    edges in opposite directions and keeps the discrete gradient curl-free.

    Return ``sign[c] = +1`` when the local edge direction of column ``c``
    matches the sorted storage direction, ``-1`` otherwise.  Face/interior
    columns get ``+1``.  Applying ``sign_i * sign_j`` to ``St``/``Tt``/``Tt2``
    and ``sign_i`` to ``G`` at assembly restores a consistently oriented edge
    basis: ``St @ (C V) == 0`` (gradient fields are curl-free) and the discrete
    integration-by-parts identity ``G^H (C V) == +/- D V`` holds, which is what
    lets a TEM-like mode sit at ``kc^2 = kk + lambda ~= 0``.
    """
    n0, n1, n2 = (int(nodes[0]), int(nodes[1]), int(nodes[2]))
    # C++ local direction per geometric edge vs sorted (min -> max) storage.
    edge_signs = np.array(
        [1.0 if n1 < n2 else -1.0,   # col 0: edge (n1, n2), direction n1 -> n2
         1.0 if n0 < n2 else -1.0,   # col 1: edge (n0, n2), direction n0 -> n2
         1.0 if n0 < n1 else -1.0],  # col 2: edge (n0, n1), direction n0 -> n1
        dtype=float,
    )
    signs = np.ones(v.shape[0], dtype=float)
    for col, edge_idx in enumerate(_vector_local_edge_indices(order)):
        if edge_idx is not None:
            signs[col] = edge_signs[edge_idx]
    return signs


def _assemble_blocks(mesh, order: int):
    """Assemble the six global blocks with the oracle's material scaling."""
    n_edges = vector_dof_count(mesh, order)
    n_nodes = scalar_dof_count(mesh, order)

    st_parts = []
    tt_parts = []
    tt2_parts = []
    sz_parts = []
    tz_parts = []
    g_parts = []
    maxepsr = _DBL_MIN
    maxmur = _DBL_MIN

    for face_id in range(mesh.n_faces):
        epsr, mur = mesh.material_properties(face_id)
        maxepsr = max(maxepsr, epsr)
        maxmur = max(maxmur, mur)

        nodes = mesh.faces[face_id]
        geo = np.asarray(mesh.nodes[nodes, :2], dtype=float)
        element = element_matrices_2d_mixed(order, geo)
        cdof = face_dof_map(mesh, order, face_id)
        v, s = cdof.v, cdof.s

        # Restore the edge orientation lost when the mesh stores every edge
        # sorted ascending.  sign_i * sign_j keeps the operators symmetric.
        signs = _orientation_signs(order, nodes, v)
        sgn_vv = np.outer(signs, signs)

        st_parts.append(_triplets(v, v, (element.St * sgn_vv) / mur))
        tt_parts.append(_triplets(v, v, (element.Tt * sgn_vv) * epsr))
        tt2_parts.append(_triplets(v, v, (element.Tt * sgn_vv) / mur))
        sz_parts.append(_triplets(s, s, element.Sz / mur))
        tz_parts.append(_triplets(s, s, element.Tz * epsr))
        g_parts.append(_triplets(v, s, (element.G * signs[:, None]) / mur))

    return (
        _add(st_parts, (n_edges, n_edges)),
        _add(tt_parts, (n_edges, n_edges)),
        _add(tt2_parts, (n_edges, n_edges)),
        _add(sz_parts, (n_nodes, n_nodes)),
        _add(tz_parts, (n_nodes, n_nodes)),
        _add(g_parts, (n_edges, n_nodes)),
        maxepsr,
        maxmur,
    )


def _dirichlet_dofs(mesh, order: int, bc_types: Dict[int, str]) -> np.ndarray:
    """PEC edge DOFs, including the higher levels.

    Edge DOFs at level ``L`` (0-based) use the same numbering as
    ``face_dof_map``'s H(curl) block:

    * order <= 3 (interleaved):
      * level 0: ``edge_id``
      * level 1: ``n_edges + edge_id``
      * level 2: ``2*n_edges + 2*n_faces + edge_id``
      * level 3: ``3*n_edges + 6*n_faces + edge_id``
    * order 4 (contiguous edge levels, then faces):
      * level L: ``L*n_edges + edge_id``

    Order 4's contiguous layout matches the reordered p=4 vector basis in
    ``shape.py`` and ``face_dof_map``; orders 1-3 keep the historical
    interleaved layout.
    """
    n_mesh_edges = mesh.n_edges
    n_faces = mesh.n_faces
    dofs = set()
    for edge_id in range(n_mesh_edges):
        marker = int(mesh.edge_labels[edge_id])
        if bc_types.get(marker) != "PerfectE":
            continue
        for level in range(order):
            if order == 4:
                # Edge levels contiguous: L*n_edges + edge_id
                dofs.add(level * n_mesh_edges + edge_id)
            else:
                # Historical interleaved layout:
                # L*n_edges + L*(L-1)*n_faces + edge_id
                dofs.add(
                    level * n_mesh_edges + level * (level - 1) * n_faces + edge_id
                )
    return np.array(sorted(dofs), dtype=np.int64)


def _dirichlet_node_dofs(mesh, order: int, bc_types: Dict[int, str]) -> np.ndarray:
    """Scalar (H1) DOFs on PEC edges, mirroring the 3D waveport elimination.

    The scalar numbering (``fe/core/dof.py``) is

    * node vertex DOFs: ``0 .. n_nodes-1``
    * edge-interior level ``L`` (0-based): ``n_nodes + L*n_edges + edge_id``
    * face-interior DOFs: above the edge levels, never touched here.

    As in the waveport path, face-interior scalar DOFs are *not* removed: the
    Dirichlet condition only constrains the trace on the PEC edges.
    """
    n_nodes = mesh.n_nodes
    n_edges = mesh.n_edges
    dofs = set()
    for edge_id in range(n_edges):
        marker = int(mesh.edge_labels[edge_id])
        if bc_types.get(marker) != "PerfectE":
            continue
        a, b = mesh.edges[edge_id]
        dofs.add(int(a))
        dofs.add(int(b))
        for level in range(order - 1):
            dofs.add(n_nodes + level * n_edges + edge_id)
    return np.array(sorted(dofs), dtype=np.int64)


def _physical_subset(lam, vectors, kk, num_modes, physical_ok=None):
    """Keep the ``num_modes`` lowest-cutoff physical modes.

    Eigenpairs are sorted by ascending real ``kc^2 = kk + lam``; only modes for
    which *physical_ok* returns true are retained.  The default
    ``kc^2 > 0.0`` matches the waveport reference; the cross-section
    eigenproblem passes ``kc^2 < kk`` so TEM-like modes (``kc^2 < 0`` on
    dielectric lines) and propagating modes are retained.  Returns aligned
    ``(lam_sub, vec_sub)``.
    """
    if physical_ok is None:
        physical_ok = lambda kc2: np.real(kc2) > 0.0
    kc2 = np.real(kk + lam)
    physical = physical_ok(kc2)
    idx = np.argsort(kc2, kind="stable")
    keep = idx[physical[idx]][:num_modes]
    return lam[keep], vectors[:, keep]


def _max_residual(A_tt, B_schur, V, lam):
    """Max generalized residual ``||A v - lam B v|| / ||B v||`` over columns."""
    residuals = []
    for j in range(V.shape[1]):
        v = V[:, j]
        r = A_tt @ v - lam[j] * (B_schur @ v)
        denom = float(np.linalg.norm(B_schur @ v))
        residuals.append(float(np.linalg.norm(r) / (denom if denom > 0.0 else 1.0)))
    return max(residuals) if residuals else 0.0


#: Relative generalized residual tolerance used to weed out spurious Ritz
#: values.  Shift-invert ARPACK on the indefinite cross-section pencil can
#: converge clusters of Ritz values that are not true eigenpairs
#: (``||A v - lam B v|| / ||B v|| ~ 1e9 on a 1000-DoF cross-section), while the
#: TEM-like mode converges to round-off level (``~1e-6``).  The fifteen-order
#: gap makes a fixed threshold safe; anything above it is not an eigenpair.
RESIDUAL_TOL = 1e-4


def _converged_subset(A_tt, apply_B, lam, vectors, kk, num_modes):
    """Keep small-residual physical modes, ordered by ascending ``kc^2``.

    ARPACK Ritz values that are not true eigenpairs fail the generalized
    residual ``||A v - lam B v|| / ||B v||`` by orders of magnitude and are
    dropped here.  The surviving modes are sorted by ascending real
    ``kc^2 = kk + lam`` (lowest cutoff first -- TEM-like modes on dielectric
    lines sit at ``kc^2 < 0`` and come out first) and truncated to *num_modes*.
    """
    kept = []
    for j in range(lam.size):
        v = vectors[:, j]
        Bv = apply_B(v)
        r = A_tt @ v - lam[j] * Bv
        denom = float(np.linalg.norm(Bv))
        # For TEM-like modes the Schur complement annihilates the mode (Bv ~ 0),
        # so a purely relative residual ||r||/||Bv|| is meaningless.  Normalize by
        # the larger side of the eigen equation (or 1.0 as an absolute floor).
        scale = max(denom, float(np.linalg.norm(A_tt @ v)), 1.0)
        res = float(np.linalg.norm(r) / scale)
        if res < RESIDUAL_TOL:
            kept.append(j)
    if not kept:
        return lam[:0], vectors[:, :0]
    kept = np.asarray(kept, dtype=int)
    lam2 = lam[kept]
    vec2 = vectors[:, kept]
    kc2 = np.real(kk + lam2)
    take = min(int(num_modes), int(lam2.size))
    order = np.argsort(kc2, kind="stable")[:take]
    lam2 = lam2[order]
    vec2 = vec2[:, order]
    kc2 = kc2[order]
    # Drop near-duplicate Ritz values: when one eigenvalue sits very close to
    # the shift, ARPACK can return it repeatedly.  Keep only the first copy of
    # each distinct kc^2 (relative gap > 1e-6).
    keep_mask = np.ones(lam2.size, dtype=bool)
    for j in range(1, lam2.size):
        if abs(kc2[j] - kc2[j - 1]) <= 1e-6 * max(1.0, abs(kc2[j])):
            keep_mask[j] = False
    return lam2[keep_mask], vec2[:, keep_mask]


def _solve_multilevel(A_tt, B_schur, positions, num_modes, kk, numt,
                      physical_ok=None):
    """Coarse-to-fine Rayleigh-Ritz mode projection on nested p-levels.

    ``positions`` are finest-first position arrays from
    ``nested_level_indices(kind="vector", port_count=0)`` (positions into
    ``free_v``, i.e. prefixes ``arange(interior_L)``).  They are reversed to
    iterate coarsest-first.  Coarse operators are the leading principal
    submatrices ``A[I, I]`` / ``B[I, I]``; transfer is injection (P = I).

    Returns ``(lam, vectors, stats)`` with the finest-level eigenpairs.
    """
    level_positions = list(reversed(positions))  # coarsest first
    n_levels = len(level_positions)

    stats = {
        "solver": "multilevel",
        "method": "rayleigh_ritz",
        "prolongation": "injection P=I",
        "n_levels": n_levels,
        "level_sizes": [int(pos.size) for pos in level_positions],
        "fallback_to_dense": False,
        "final_residual": 0.0,
        "per_level": [],
    }

    # ---- Coarsest level: dense solve of the restricted pencil. ----
    pos_c = level_positions[0]
    A_c = A_tt[np.ix_(pos_c, pos_c)].toarray()
    B_c = B_schur[np.ix_(pos_c, pos_c)]
    lam, V_level = scipy.linalg.eig(A_c, B_c)
    lam, V_level = _physical_subset(lam, V_level, kk, num_modes, physical_ok)
    stats["per_level"].append(
        {
            "level": 0,
            "size": int(pos_c.size),
            "n_modes": int(lam.size),
            "betas": np.sqrt(np.maximum(kk - np.real(lam), 0.0)).tolist(),
        }
    )

    pos_prev = pos_c  # positions of the current subspace (arange(interior_prev))

    # ---- Finer levels: Rayleigh-Ritz refinement on the prolonged subspace. ----
    lam_l = lam
    for li in range(1, n_levels):
        pos_l = level_positions[li]  # arange(interior_l); pos_prev ⊂ pos_l
        interior_l = int(pos_l.size)
        A_l = A_tt[np.ix_(pos_l, pos_l)].toarray()
        B_l = B_schur[np.ix_(pos_l, pos_l)]

        # Prolongate the level-(li-1) subspace into level li (injection P = I).
        V_prol = np.zeros((interior_l, V_level.shape[1]), dtype=complex)
        V_prol[: pos_prev.size, :] = V_level

        # Project the level-li pencil onto the prolonged subspace.
        A_p = V_prol.conj().T @ A_l @ V_prol
        B_p = V_prol.conj().T @ B_l @ V_prol
        lam_p, ritz = scipy.linalg.eig(A_p, B_p)
        lam_p, ritz = _physical_subset(lam_p, ritz, kk, num_modes, physical_ok)

        # Map Ritz vectors back to level-li DOF space.
        V_level = V_prol @ ritz
        pos_prev = pos_l
        lam_l = lam_p

        stats["per_level"].append(
            {
                "level": li,
                "size": interior_l,
                "n_modes": int(lam_l.size),
                "betas": np.sqrt(np.maximum(kk - np.real(lam_l), 0.0)).tolist(),
            }
        )

    # V_level is now at the finest level (interior = numt).
    V = V_level

    # ---- Residual check at the finest level; fall back to full dense if needed. ----
    residual = _max_residual(A_tt, B_schur, V, lam_l)
    stats["final_residual"] = residual
    if residual > 1e-8:
        lam_dense, V_dense = scipy.linalg.eig(A_tt.toarray(), B_schur)
        lam_dense, V_dense = _physical_subset(lam_dense, V_dense, kk, num_modes)
        lam_l, V = lam_dense, V_dense
        stats["fallback_to_dense"] = True

    stats["per_level"] = stats["per_level"]
    return lam_l, V, stats


def assemble_em_etz_fw_eig(
    mesh,
    freq: float,
    order: int = 1,
    *,
    solve: bool = True,
    n_modes: Optional[int] = None,
    shift: Optional[float] = None,
    ortho: bool = True,
    eig_tol: float = 0.0,
    solver: str = "auto",
    prev_beta: Optional[np.ndarray] = None,
    use_t_block: Optional[bool] = None,
    t_block: Optional[bool] = None,
) -> EMETZEigSystem:
    """Assemble and (by default) solve the transmission-line eigenproblem.

    Parameters
    ----------
    mesh : fe.mesh.mesh2d.Mesh2D
        A 2D cross-section mesh.  Its edge connectivity is rebuilt with the
        corrected (sorted-endpoint) convention.
    freq : float
        Frequency in Hz; ``k0`` uses the oracle's ``c0``.
    order : int
        Polynomial order, 1-3 (``quad(order + 1)`` is the v0.1 ceiling).
    solve : bool
        Run the eigen-solve; when False the system is returned unsolved.
    n_modes : int | None
        Number of eigenmodes to compute (clamped to ``[1, numtot]``);
        ``None`` or 0 uses the default of 5.
    shift : float | None
        User-specified shift; defaults to ``-k0^2``.  The TEM-like mode sits
        at ``lambda = -kk = -k0^2`` (``kc^2 = 0``), the bottom of the spectrum
        for any cross-section, so shift-invert with ``sigma = -kk`` targets it
        directly.  The waveport-style ``-k0^2 * maxepsr * maxmur`` lands deep in
        the evanescent region for dielectric lines and misses the fundamental.
        Must be non-zero.
    ortho : bool
        Accepted for compatibility; the Schur-complement formulation needs no
        Cangellaris projection, so this has no effect.
    eig_tol : float
        ARPACK tolerance used when the ARPACK path is selected.
    solver : str
        ``"auto"`` (ARPACK with dense fallback), ``"dense"``, ``"arpack"`` or
        ``"arnoldi"`` (deprecated alias for ``"arpack"``).
    prev_beta : np.ndarray | None
        Modal betas from the previous frequency.  When given, the selected
        modes are reordered to the nearest ``|mode_beta|`` so mode indices do
        not swap between adjacent sweep points.
    use_t_block, t_block : bool | None
        Accepted for compatibility; the Schur complement does not use the
        extended T-matrix structure, so these have no effect.

    Raises
    ------
    RuntimeError
        For 3D meshes or for models with ``WavePort`` boundaries, with the
        oracle's messages.
    """
    if getattr(mesh, "n_tetras", 0) > 0:
        raise RuntimeError(
            "em_etz_fw_eig requires a 2D cross-section mesh "
            "(use +formula em_e_fw for 3D)"
        )
    for bc in mesh.boundaries:
        if bc.type == "WavePort":
            raise RuntimeError(
                "em_etz_fw_eig does not support models with waveport boundaries; "
                "use +formula em_ez_fw for driven 2D waveport simulation"
            )

    order = int(order)
    freq = float(freq)
    mesh.build_2d_edge_connectivity()

    k0 = 2.0 * PI * freq / C0
    kk = k0 * k0

    n_edges = vector_dof_count(mesh, order)
    n_nodes = scalar_dof_count(mesh, order)
    St, Tt, Tt2, Sz, Tz, G, maxepsr, maxmur = _assemble_blocks(mesh, order)

    bc_types = _bc_type_map(mesh.boundaries)
    dirichlet = _dirichlet_dofs(mesh, order, bc_types)
    dirichlet_set = {int(dof) for dof in dirichlet}
    free_v = np.array(
        [i for i in range(n_edges) if i not in dirichlet_set], dtype=np.int64
    )

    # Dirichlet parity with the waveport path: the scalar (H1) trace DOFs on
    # PerfectE edges are eliminated alongside the H(curl) edge DOFs.
    dirichlet_nodes = _dirichlet_node_dofs(mesh, order, bc_types)
    dirichlet_node_set = {int(dof) for dof in dirichlet_nodes}
    free_s = np.array(
        [i for i in range(n_nodes) if i not in dirichlet_node_set],
        dtype=np.int64,
    )

    numt = int(free_v.size)
    numz = int(free_s.size)
    numtot = numt + numz

    if shift is None:
        # The TEM-like mode sits at lambda = -kk = -k0^2 (kc^2 = 0), the bottom
        # of the spectrum for any cross-section -- dielectric loading only raises
        # the higher modes.  Shift-invert with sigma = -kk targets it directly;
        # the old waveport default -kk*maxepsr*maxmur lands deep in the
        # evanescent region for dielectric lines and misses the fundamental.
        # Nudge the shift slightly away from -kk: when a mode (typically TEM)
        # sits exactly at the shift, the block shift-invert matrix is exactly
        # singular and splu fails.  A relative nudge of 1e-9 is far below any
        # discretization error and does not bias the computed eigenvalues.
        shift = -kk * (1.0 + 1e-9)

    system = EMETZEigSystem(
        mesh=mesh,
        freq=freq,
        order=order,
        k0=k0,
        kk=kk,
        dof=n_edges + n_nodes,
        n_edge_dofs=n_edges,
        n_node_dofs=n_nodes,
        free_edges=free_v,
        dirichlet=dirichlet,
        shift=shift,
        free_nodes=free_s,
        dirichlet_nodes=dirichlet_nodes,
        St=St,
        Tt=Tt,
        Tt2=Tt2,
        Sz=Sz,
        Tz=Tz,
        G=G,
    )

    # The oracle prints a message and skips the solve in these two cases.
    if numt == 0 or numtot < 2 or not solve:
        return system

    # A zero shift causes division by zero in A / shift inside the
    # shift-invert operator; reject it with a clear error.
    if system.shift == 0:
        raise ValueError(
            "shift must be non-zero for the shift-invert eigen-solver; "
            f"got shift={system.shift}"
        )

    if n_modes is not None and n_modes > 0:
        num_modes = min(max(int(n_modes), 1), numtot)
    else:
        num_modes = min(5, numtot)

    if solver == "arnoldi":
        solver = "arpack"  # deprecated alias
    elif solver not in ("auto", "arpack", "dense", "multilevel"):
        raise ValueError(
            f"unknown solver {solver!r}; use 'auto', 'dense', 'arpack' or 'multilevel'"
        )

    # Threshold above which the dense Schur complement (numt×numt) is too large;
    # switch to block-sparse ARPACK that factors the sparse block system once
    # and applies the Schur complement implicitly (matches C++ eigen::op()).
    SPARSE_THRESHOLD = 3000

    # Build sparse free submatrices directly, avoiding the numtot×numtot dense
    # allocation that OOMs on large cross-sections (e.g. Coaxial).
    St_fv = St[free_v][:, free_v].tocsr()
    Tt_fv = Tt[free_v][:, free_v].tocsr()
    Tt2_fv = Tt2[free_v][:, free_v].tocsr()
    A_tt = St_fv - kk * Tt_fv  # sparse numt × numt

    splu_D = None
    Gf = None
    D = None
    if numz > 0:
        Sz_ss = Sz[free_s][:, free_s].tocsr()
        Tz_ss = Tz[free_s][:, free_s].tocsr()
        D = Sz_ss - kk * Tz_ss  # sparse numz × numz
        try:
            splu_D = scipy.sparse.linalg.splu(D.tocsc())
        except RuntimeError:
            splu_D = None
        Gf = G[free_v][:, free_s].tocsr()  # sparse numt × numz

    use_block_sparse = (
        solver in ("auto", "arpack")
        and numtot > SPARSE_THRESHOLD
        and splu_D is not None
    )
    result = None  # set only when the block-sparse ARPACK path runs

    if solver == "multilevel":
        # Multilevel path: form the dense Schur complement (numt×numt) once,
        # then run coarse-to-fine Rayleigh-Ritz on nested p-levels.
        if numz > 0 and splu_D is not None:
            D_dense = D.toarray()
            Gf_dense = Gf.toarray()
            B_schur = (
                Tt2_fv.toarray()
                - Gf_dense @ splu_D.solve(Gf_dense.conj().T)
            )
        else:
            B_schur = Tt2_fv.toarray()

        positions = nested_level_indices(
            mesh, order, free_v, kind="vector", port_count=0
        )
        lam, vectors, ml_stats = _solve_multilevel(
            A_tt, B_schur, positions, num_modes, kk, numt,
            physical_ok=lambda kc2: np.real(kc2) < kk,
        )

        def apply_B(x):
            return B_schur @ x

        label = "multilevel"
        system.solver_stats = ml_stats
        system.level_sizes = ml_stats["level_sizes"]
        system.n_levels = ml_stats["n_levels"]

    elif not use_block_sparse:
        # Dense path: form B_schur as numt×numt only (not numtot×numtot).
        # The cross-section eigenproblem uses ARPACK shift-invert because the
        # Schur complement B_schur is indefinite (the scalar block D = Sz - kk*Tz
        # is indefinite at frequencies above the lowest scalar resonance), which
        # makes the dense generalized QZ solve (scipy.linalg.eig) return
        # non-physical eigenvalues.  ARPACK shift-invert with the default shift
        # (-kk) reliably finds the propagating modes including TEM-like modes
        # (kc^2 ≈ 0).
        if numz > 0 and splu_D is not None:
            D_dense = D.toarray()
            Gf_dense = Gf.toarray()
            B_schur = (
                Tt2_fv.toarray()
                - Gf_dense @ splu_D.solve(Gf_dense.conj().T)
            )
        else:
            B_schur = Tt2_fv.toarray()

        try:
            lam, vectors, label = solve_reduced_pencil(
                A_tt.toarray(), B_schur, kk, shift, num_modes, eig_tol, solver,
                physical_ok=lambda kc2: np.real(kc2) < kk,
                require_nmodes=False,
            )
        except RuntimeError:
            # Shift-invert ARPACK failed to converge -- common on small
            # problems where the Krylov space degenerates (its start vector is
            # random).  Fall back to the dense generalized solve, which is
            # exact here (numt x numt only, B_schur already formed above).
            lam, vectors, label = solve_reduced_pencil(
                A_tt.toarray(), B_schur, kk, shift, num_modes, eig_tol, "dense",
                physical_ok=lambda kc2: np.real(kc2) < kk,
                require_nmodes=False,
            )

        def apply_B(x):
            return B_schur @ x

    else:
        # Block-sparse ARPACK path: factor the sparse block system once and
        # apply the Schur complement implicitly (no dense numt×numt matrix).
        def apply_B(x):
            return Tt2_fv @ x - Gf @ splu_D.solve(Gf.conj().T @ x)

        result = _port_eigenpairs_arpack_block(
            A_tt, Tt2_fv, D, Gf, shift, num_modes, eig_tol
        )
        if result is not None:
            cand_lam, cand_vec = result
            lam, vectors = _converged_subset(
                A_tt, apply_B, cand_lam, cand_vec, kk, num_modes
            )
            label = "arpack"
            if lam.size == 0:
                result = None  # no converged physical mode -> dense fallback

        if result is None:
            # Block-sparse ARPACK did not converge or returned too few physical
            # modes.  The dense fallback forms a numt x numt dense Schur
            # complement -- unaffordable for large cross-sections -- so only
            # fall back when numt is small enough.
            if numt > 4000:
                raise RuntimeError(
                    "block-sparse ARPACK did not converge for the cross-section "
                    f"pencil and the dense fallback is unaffordable at numt={numt}; "
                    "try a different shift (+shift) or solver='dense'"
                )
            if numz > 0 and splu_D is not None:
                D_dense = D.toarray()
                Gf_dense = Gf.toarray()
                B_schur = (
                    Tt2_fv.toarray()
                    - Gf_dense @ splu_D.solve(Gf_dense.conj().T)
                )
            else:
                B_schur = Tt2_fv.toarray()

            def apply_B(x):
                return B_schur @ x

            lam, vectors, label = solve_reduced_pencil(
                A_tt.toarray(),
                B_schur,
                kk,
                shift,
                num_modes,
                eig_tol,
                "dense",
                physical_ok=lambda kc2: np.real(kc2) < kk,
            )

    # ARPACK on the indefinite cross-section pencil can converge clusters of
    # spurious Ritz values that are not true eigenpairs; the generalized
    # residual weeds them out before post-processing.  (Dense and multilevel
    # results are exact / already residual-checked and need no filtering.)
    if label == "arpack":
        lam, vectors = _converged_subset(
            A_tt, apply_B, lam, vectors, kk, num_modes
        )
        if lam.size == 0:
            # ARPACK found no converged physical mode (e.g. small problems
            # where the Krylov space degenerates): fall back to the dense
            # generalized solve when it is affordable, matching the reference
            # behaviour of returning the full spectrum.
            if numt <= 4000:
                if numz > 0 and splu_D is not None:
                    D_dense = D.toarray()
                    Gf_dense = Gf.toarray()
                    B_schur = (
                        Tt2_fv.toarray()
                        - Gf_dense @ splu_D.solve(Gf_dense.conj().T)
                    )
                else:
                    B_schur = Tt2_fv.toarray()

                def apply_B(x):
                    return B_schur @ x

                lam, vectors, label = solve_reduced_pencil(
                    A_tt.toarray(),
                    B_schur,
                    kk,
                    shift,
                    num_modes,
                    eig_tol,
                    "dense",
                    physical_ok=lambda kc2: np.real(kc2) < kk,
                )
            else:
                raise RuntimeError(
                    "ARPACK shift-invert returned no mode with an acceptable "
                    "residual for the cross-section pencil and the dense "
                    "fallback is unaffordable at this size; "
                    "try a different shift"
                )

    beta, mode_vec, mode_vecf = postprocess_modes(
        kk,
        k0,
        lam,
        vectors,
        apply_B,
        num_modes,
        prev_beta=prev_beta,
        physical_ok=lambda kc2: np.real(kc2) < kk,
    )

    system.mode_beta = beta
    system.mode_vec = mode_vec
    system.mode_vecf = mode_vecf
    system.mode_vecdof = free_v
    system.solver = label
    return system
