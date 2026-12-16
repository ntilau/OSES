"""Domain eigenmodes using the A-V (H(curl) x H(grad)) formulation.

Solves the generalized eigenproblem obtained by eliminating the scalar
(H(grad)) potential from the A-V system::

    S_AA * a = lambda * M_schur * a,   lambda = k0^2 = (2*pi f / c0)^2

where ``S_AA`` is the curl-curl stiffness on the vector (A) DoFs and
``M_schur = TT_AA - TT_AV @ inv(TT_VV) @ TT_VA`` is the Schur complement of
the projector-weighted mass matrix on the combined [V, A] DoFs.  Physical
modes have ``lambda > 0`` (kc^2 > 0); ``lambda ~ 0`` modes are the
curl-free/gauge null space and are filtered out.  Resonant frequencies are
``f_res = c0 * sqrt(lambda) / (2*pi)``.

Works on 2D triangular meshes.  On 2D the element matrices come from
:func:`fe.core.element_matrix.element_matrices_2d_mixed` (St, Tt, Sz, G) and
PerfectE edges constrain both edge (A) and nodal (V) DoFs.  No waveport
analysis is performed on 2D.

The generalized eigensolve is dense (``scipy.linalg.eig``) for deterministic
results; ``solver="arpack"`` requests shift-invert ARPACK with a dense fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import scipy.linalg
import scipy.sparse as sp
import scipy.sparse.linalg

from ...constants import C0, PI
from ..dof import (
    face_dof_map,
    scalar_dof_count,
    scalar_dof_map,
    vector_dof_count,
    vector_dof_map,
)
from ..element_matrix import Material, element_matrices_2d_mixed, element_matrices_3d
from .em_av_fw import (
    _collect_pec,
    _discrete_gradient_local,
    _port_modes_av,
    _scalar_dof_count_3d,
    _vector_dof_count_3d,
)
from .em_e_fw import _dense_to_sparse
from .em_etz_fw_eig import (
    _add,
    _bc_type_map,
    _dirichlet_dofs,
    _dirichlet_node_dofs,
    _orientation_signs,
    _triplets,
)
from .errors import NullRightHandSideError

__all__ = ["EMATVEigSystem", "assemble_em_atv_fw_eig"]

#: Eigenvalues below this (relative to the largest) are treated as static
#: curl-free modes and discarded.
_STATIC_TOL = 1e-9

#: Local edge order of ``tetEdges`` (shared with mesh3d / em_av_fw).
_LOCAL_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


@dataclass
class EMATVEigSystem:
    """Everything the 3D A-V domain eigenmode assembler produced."""

    mesh: object
    freq: float
    order: int
    k0: float
    kk: float
    dofnum_s: int
    dofnum_v: int
    dofnum: int
    #: Curl-curl stiffness on A DoFs, (dofnum_v x dofnum_v).
    S_AA: sp.csr_matrix
    #: Projector-weighted mass block on V DoFs, (dofnum_s x dofnum_s).
    TT_VV: sp.csr_matrix
    #: Projector-weighted coupling block V x A, (dofnum_s x dofnum_v).
    TT_VA: sp.csr_matrix
    #: Projector-weighted mass block on A DoFs, (dofnum_v x dofnum_v).
    TT_AA: sp.csr_matrix
    #: Constrained scalar DoFs (PerfectE + waveport boundaries), ascending.
    dirichlet_s: np.ndarray
    #: Constrained vector DoFs (PerfectE + waveport boundaries), ascending.
    dirichlet_v: np.ndarray
    #: Free scalar DoFs, ascending.
    free_s: np.ndarray
    #: Free vector DoFs, ascending.
    free_v: np.ndarray
    #: Generalized eigenvalues ``lambda = k0^2``, ascending, physical only.
    eigenvalues: np.ndarray = field(default_factory=lambda: np.zeros(0, complex))
    #: Resonant frequencies ``c0 * sqrt(lambda) / (2*pi)``, ascending.
    resonant_frequencies: np.ndarray = field(default_factory=lambda: np.zeros(0, float))
    #: Cutoff wavenumbers ``sqrt(lambda)``, ascending.
    cutoff_wavenumbers: np.ndarray = field(default_factory=lambda: np.zeros(0, float))
    #: Eigenvectors in global A-DoF numbering, (dofnum_v, n_modes); zero rows on
    #: Dirichlet DoFs.  ``None`` when ``solve=False``.
    eigenvectors: Optional[np.ndarray] = None
    #: Actual solver path: ``"dense"`` or ``"arpack"``.
    solver: str = "dense"
    n_modes: int = 0
    #: Port modes computed for each WavePort/LumpedPort boundary (em_av_fw).
    ports: List[object] = field(default_factory=list)
    wave_ports_num: int = 0
    #: Constrained scalar DoFs from ConstE boundaries (Dirichlet for V).
    constE_dirdofs_s: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    #: Constrained vector DoFs from ConstE boundaries (Dirichlet for A).
    constE_dirdofs_v: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    @property
    def n_modes_computed(self) -> int:
        return int(self.eigenvalues.size)


def _material_for_tet(mesh, tet_id: int) -> Material:
    return Material.from_solid(mesh.material_for_tet(int(tet_id)))


def _dense_to_rect(parts, nrows: int, ncols: int) -> sp.csr_matrix:
    """Like ``_dense_to_sparse`` but for a rectangular matrix."""
    if not parts:
        return sp.csr_matrix((nrows, ncols), dtype=complex)
    rows = np.concatenate([p[0] for p in parts])
    cols = np.concatenate([p[1] for p in parts])
    vals = np.concatenate([p[2] for p in parts])
    matrix = sp.coo_matrix((vals, (rows, cols)), shape=(nrows, ncols), dtype=complex)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    return matrix.tocsr()


def _assemble_atv_blocks(mesh, order: int, dofnum_s: int, dofnum_v: int):
    """Assemble S_AA and the TT blocks on combined [V, A] DoFs.

    Returns ``(S_AA, TT_VV, TT_VA, TT_AA)`` where:

    * ``S_AA`` — (dofnum_v x dofnum_v) curl-curl stiffness on A DoFs.
    * ``TT_VV`` — (dofnum_s x dofnum_s) projector-weighted mass on V DoFs.
    * ``TT_VA`` — (dofnum_s x dofnum_v) projector-weighted coupling V x A.
    * ``TT_AA`` — (dofnum_v x dofnum_v) projector-weighted mass on A DoFs.

    All are frequency-independent; the eigenparameter ``lambda = k0^2`` enters
    only through the generalized eigenproblem ``S_AA a = lambda M_schur a``.
    """
    n_vector_local = _vector_dof_count_3d(order)
    G_local = _discrete_gradient_local(n_vector_local)
    n_scalar_nodal = _scalar_dof_count_3d(1)  # 4 nodal scalar DoFs per tet

    parts_s_aa: List[tuple] = []
    parts_tt_vv: List[tuple] = []
    parts_tt_va: List[tuple] = []
    parts_tt_aa: List[tuple] = []

    for tet_id in range(mesh.n_tetras):
        material = _material_for_tet(mesh, tet_id)
        lmat = element_matrices_3d(order, mesh.tet_geo(tet_id), material)
        s_block = lmat.S   # (n_vector_local, n_vector_local)
        t_block = lmat.T   # (n_vector_local, n_vector_local)

        s_dofs = scalar_dof_map(mesh, order, tet_id)     # (n_scalar_tet,)
        v_dofs = vector_dof_map(mesh, order, tet_id)     # (n_vector_tet,)
        n_scalar_tet = s_dofs.size
        n_vector_tet = v_dofs.size

        # Projector diagonal D = 1 for all A DoFs (no PEC marking here;
        # PEC DoFs are removed via the Dirichlet sets below).
        D = np.ones(n_vector_tet, dtype=float)

        # Projector P = [G, D]  (n_vector_tet x (n_scalar_tet + n_vector_tet))
        P = np.zeros((n_vector_tet, n_scalar_tet + n_vector_tet), dtype=complex)
        P[:, :n_scalar_nodal] = G_local[:n_vector_tet, :n_scalar_nodal]
        P[:, n_scalar_tet:] = np.diag(D)

        # TT = P^T * T * P on the combined [V, A] DoFs
        tt = P.conj().T @ (t_block @ P)

        # ---- S_AA: A x A block (upper triangle) ----
        a_rows, a_cols = np.nonzero(
            v_dofs[:, None] <= v_dofs[None, :]
        )
        parts_s_aa.append((
            v_dofs[a_rows], v_dofs[a_cols],
            s_block[a_rows, a_cols],
        ))

        # ---- TT_VV: V x V block (upper triangle) ----
        sv_rows, sv_cols = np.nonzero(
            s_dofs[:, None] <= s_dofs[None, :]
        )
        parts_tt_vv.append((
            s_dofs[sv_rows], s_dofs[sv_cols],
            tt[sv_rows, sv_cols],
        ))

        # ---- TT_VA: V x A block (all entries; not symmetric) ----
        va_block = tt[:n_scalar_tet, n_scalar_tet:]
        parts_tt_va.append((
            np.repeat(s_dofs, n_vector_tet),
            np.tile(v_dofs, n_scalar_tet),
            va_block.ravel(),
        ))

        # ---- TT_AA: A x A block (upper triangle) ----
        ta_rows, ta_cols = np.nonzero(
            v_dofs[:, None] <= v_dofs[None, :]
        )
        a_offset = np.arange(n_scalar_tet, n_scalar_tet + n_vector_tet)
        tt_rows = a_offset[ta_rows]
        tt_cols = a_offset[ta_cols]
        parts_tt_aa.append((
            v_dofs[ta_rows], v_dofs[ta_cols],
            tt[tt_rows, tt_cols],
        ))

    S_AA = _dense_to_sparse(parts_s_aa, dofnum_v)
    TT_VV = _dense_to_sparse(parts_tt_vv, dofnum_s)
    TT_VA = _dense_to_rect(parts_tt_va, dofnum_s, dofnum_v)
    TT_AA = _dense_to_sparse(parts_tt_aa, dofnum_v)
    return S_AA, TT_VV, TT_VA, TT_AA


def _assemble_atv_blocks_2d(mesh, order: int, dofnum_s: int, dofnum_v: int):
    """Assemble S_AA and the TT blocks on combined [V, A] DoFs for a 2D mesh.

    Uses :func:`fe.core.element_matrix.element_matrices_2d_mixed` which provides:

    * ``St`` — curl-curl on H(curl) edge DoFs      -> ``S_AA``
    * ``Tt`` — mass on H(curl) edge DoFs           -> ``TT_AA``
    * ``Sz`` — scalar stiffness on H1 DoFs         -> ``TT_VV``
    * ``G``  — gradient coupling (edge x node)     -> ``TT_VA``

    All blocks are scaled with ``1/mur`` as in the 3D path; edge orientation
    signs are applied to keep adjacent triangles consistently oriented.

    TT_VV = G_topᵀ Tt G_top where G_top is the *topological* gradient:
    endpoint differences for level-0 edges → nodes only.  Edge-bubble and
    face vector DoFs at orders >= 2 have zero gradient rows (they are not
    gradient fields), so G_top is left zero on them.  This keeps TT_VV = G_topᵀ
    Tt G_top PSD and M_schur = TT_AA - TT_VAᵀ inv(TT_VV) TT_VA well-defined,
    matching the ETZ formulation exactly.

    TT_VA = G_topᵀ Tt / mur (scalar x vector), mass-weighted.
    """
    parts_s_aa: List[tuple] = []
    parts_tt_vv: List[tuple] = []
    parts_tt_va: List[tuple] = []
    parts_tt_aa: List[tuple] = []

    for face_id in range(mesh.n_faces):
        _epsr, mur = mesh.material_properties(face_id)
        nodes = mesh.faces[face_id]
        geo = np.asarray(mesh.nodes[nodes, :2], dtype=float)
        element = element_matrices_2d_mixed(order, geo)
        cdof = face_dof_map(mesh, order, face_id)
        v, s = cdof.v, cdof.s

        signs = _orientation_signs(order, nodes, v)
        sgn_vv = np.outer(signs, signs)
        t_signed = element.Tt * sgn_vv  # (numv, numv)

        # Topological gradient: endpoint differences for level-0 edges only
        # (global DoF number < mesh.n_edges).  Edge-bubble and face vector
        # DoFs at orders >= 2 have zero gradient rows — they are not gradient
        # fields, so G_top stays zero on them.
        n_local = s.size
        g_local = np.zeros((v.size, n_local), dtype=float)
        for e in range(v.size):
            edge_id = int(v[e])
            if edge_id < mesh.n_edges:
                # Level-0 edge: endpoint difference (topological gradient)
                a, b = int(mesh.edges[edge_id][0]), int(mesh.edges[edge_id][1])
                ia = int(np.where(s == a)[0][0])
                ib = int(np.where(s == b)[0][0])
                lo, hi = (ia, ib) if a < b else (ib, ia)
                g_local[e, lo] = -1.0
                g_local[e, hi] = +1.0

        # S_AA: curl-curl on edge (St / mur)
        parts_s_aa.append(_triplets(v, v, (element.St * sgn_vv) / mur))

        # TT_VA: Gᵀ @ Tt / mur  (scalar x vector), mass-weighted
        tt_va = g_local.T @ t_signed  # (nums, numv)
        parts_tt_va.append(_triplets(s, v, tt_va / mur))

        # TT_VV: G_localᵀ Tt G_local / mur  (scalar x scalar)
        # Equals element.Sz at order 1 (where G_local is the topological
        # gradient).  Using G_localᵀ Tt G_local at all orders keeps the block
        # matrix [TT_VV TT_VA; TT_VAᵀ TT_AA] = [G_localᵀ; I] Tt [G_local, I]
        # PSD, so M_schur = TT_AA - TT_VAᵀ inv(TT_VV) TT_VA stays PSD.
        tt_vv = g_local.T @ t_signed @ g_local
        parts_tt_vv.append(_triplets(s, s, tt_vv / mur))

        # TT_AA: Tt / mur  (vector x vector)
        parts_tt_aa.append(_triplets(v, v, t_signed / mur))

    S_AA = _add(parts_s_aa, (dofnum_v, dofnum_v))
    TT_VV = _add(parts_tt_vv, (dofnum_s, dofnum_s))
    TT_VA = _add(parts_tt_va, (dofnum_s, dofnum_v))
    TT_AA = _add(parts_tt_aa, (dofnum_v, dofnum_v))
    return S_AA, TT_VV, TT_VA, TT_AA


def _collect_constE_2d(mesh, order: int, bc_types: dict) -> tuple:
    """Collect ConstE boundary information for a 2D mesh.

    For ``constE=0`` the electric field tangent to the boundary is zero, so both
    the scalar (V) and vector (A) DoFs on ConstE edges are Dirichlet with value 0
    and are simply removed from the free set.

    Returns ``(dirdofs_s, dirdofs_v)``:

    * ``dirdofs_s`` — scalar DoFs on ConstE edges (nodes + edge-interior levels)
    * ``dirdofs_v`` — vector DoFs on ConstE edges (all edge levels)
    """
    scalar_parts: List[np.ndarray] = []
    vector_parts: List[np.ndarray] = []

    n_mesh_edges = mesh.n_edges
    n_nodes = mesh.n_nodes

    for edge_id in range(n_mesh_edges):
        marker = int(mesh.edge_labels[edge_id])
        if bc_types.get(marker) != "ConstE":
            continue
        a, b = int(mesh.edges[edge_id][0]), int(mesh.edges[edge_id][1])

        # Scalar node DoFs on this edge.
        scalar_parts.append(np.array([a, b], dtype=np.int64))

        # Scalar edge-interior DoFs (levels 0 .. order-2).
        for level in range(order - 1):
            scalar_parts.append(np.array([n_nodes + level * n_mesh_edges + edge_id],
                                          dtype=np.int64))

        # Vector edge DoFs (all levels).
        for level in range(order):
            if order == 4:
                vector_parts.append(
                    np.array([level * n_mesh_edges + edge_id], dtype=np.int64)
                )
            else:
                # Historical interleaved layout:
                # L*n_edges + L*(L-1)*n_faces + edge_id
                vector_parts.append(
                    np.array(
                        [level * n_mesh_edges + level * (level - 1) * mesh.n_faces + edge_id],
                        dtype=np.int64,
                    )
                )

    if scalar_parts:
        dirdofs_s = np.unique(np.concatenate(scalar_parts))
    else:
        dirdofs_s = np.zeros(0, dtype=np.int64)
    if vector_parts:
        dirdofs_v = np.unique(np.concatenate(vector_parts))
    else:
        dirdofs_v = np.zeros(0, dtype=np.int64)
    return dirdofs_s, dirdofs_v


def _eig_arpack(S_free: np.ndarray, M_free: np.ndarray, nmodes: int,
                shift: float, eig_tol: float = 0.0):
    """Shift-invert ARPACK for the smallest eigenvalues of S x = l M x.

    Factorises ``S/shift - M`` once with SuperLU and asks ARPACK for the Ritz
    values of ``op = (S/shift - M)^{-1} (M/shift)`` nearest *shift* -- the
    lowest cutoff wavenumbers.  Returns ``(lam, vectors)`` or ``None`` when
    ARPACK does not converge.
    """
    n = S_free.shape[0]
    if n < 2:
        return None
    S_c = sp.csc_matrix(S_free)
    M_c = sp.csc_matrix(M_free)
    A_s = (S_c / shift - M_c).tocsc()
    try:
        lu = scipy.sparse.linalg.splu(A_s)
    except RuntimeError:
        return None

    def matvec(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=complex).reshape(n)
        y = np.asarray(M_c @ x, dtype=complex).reshape(n) / shift
        return lu.solve(y)

    operator = scipy.sparse.linalg.LinearOperator((n, n), matvec=matvec,
                                                  dtype=complex)
    rng = np.random.default_rng(0)
    v0 = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    v0 = v0 / np.linalg.norm(v0)
    k = min(max(nmodes * 6, 16), n - 1)
    if k < 1:
        return None
    ncv = min(2 * k + 1, n - 1)
    if ncv <= k:
        return None
    try:
        theta, vectors = scipy.sparse.linalg.eigs(
            operator, k=k, which="LM", ncv=ncv, tol=eig_tol, v0=v0,
            return_eigenvectors=True,
        )
    except scipy.sparse.linalg.ArpackNoConvergence:
        return None
    if vectors is None:
        return None
    theta = np.asarray(theta, dtype=complex)
    lam = shift + 1.0 / theta
    vectors = np.asarray(vectors, dtype=complex)
    return lam, vectors


def _assemble_em_atv_fw_eig_2d(
    mesh,
    freq: float,
    order: int = 1,
    *,
    n_modes: Optional[int] = None,
    shift: Optional[float] = None,
    solver: str = "auto",
    eig_tol: float = 0.0,
    solve: bool = True,
) -> EMATVEigSystem:
    """Assemble and solve the 2D A-V domain eigenproblem on a triangular mesh.

    Solves ``S_AA a = lambda M_schur a`` with ``M_schur = TT_AA - TT_AV @
    inv(TT_VV) @ TT_VA`` where the blocks come from ``element_matrices_2d_mixed``
    (St, Tt, Sz, G).  TT_VV = G_topᵀ Tt G_top uses the topological gradient
    (level-0 edge endpoint differences → nodes only) rather than ``element.Sz``
    or ``element.G``, keeping M_schur PSD and matching the ETZ formulation
    exactly at all polynomial orders.  PerfectE edges constrain both edge (A)
    and nodal (V) DoFs; at order >= 2 edge-interior (midpoint) scalar DoFs are
    also constrained since G_top has zero columns on them.  ConstE boundaries
    are treated as natural (free) DoFs, matching the ETZ formulation where
    ``_dirichlet_dofs`` / ``_dirichlet_node_dofs`` only constrain PerfectE
    edges.  No waveport analysis in 2D.

    The TEM mode has ``lambda = kc^2 = 0`` (``f_res = 0 Hz``) and is retained;
    unlike 3D cavities where lambda ~ 0 modes are gauge artifacts, on a
    transmission-line cross-section lambda = 0 is the physical TEM mode.
    """
    if getattr(mesh, "n_faces", 0) == 0:
        raise ValueError("em_atv_fw_eig requires a 2D triangular mesh")

    order = int(order)
    freq = float(freq)
    mesh.build_2d_edge_connectivity()

    k0 = 2.0 * PI * freq / C0
    kk = k0 * k0
    dofnum_s = scalar_dof_count(mesh, order)
    dofnum_v = vector_dof_count(mesh, order)
    dofnum = dofnum_s + dofnum_v

    # ── PerfectE Dirichlet DoFs on both V and A blocks ──
    bc_types = _bc_type_map(mesh.boundaries)
    dirdofs_v = _dirichlet_dofs(mesh, order, bc_types)
    dirdofs_s = _dirichlet_node_dofs(mesh, order, bc_types)

    # ── Edge-interior (midpoint) scalar DoFs ──
    # At order >= 2 the topological gradient has zero columns for edge-interior
    # scalar DoFs (they are not endpoints of any level-0 edge), so TT_VV_free
    # would be singular unless they are constrained as Dirichlet.
    if order >= 2:
        n_nodes = mesh.n_nodes
        n_mesh_edges = mesh.n_edges
        for level in range(order - 1):
            edge_interior = n_nodes + level * n_mesh_edges + np.arange(
                n_mesh_edges, dtype=np.int64
            )
            dirdofs_s = np.unique(np.concatenate([dirdofs_s, edge_interior]))

    # ── Free DoFs ──
    free_v = np.setdiff1d(np.arange(dofnum_v, dtype=np.int64), dirdofs_v)
    free_s = np.setdiff1d(np.arange(dofnum_s, dtype=np.int64), dirdofs_s)

    system = EMATVEigSystem(
        mesh=mesh,
        freq=freq,
        order=order,
        k0=k0,
        kk=kk,
        dofnum_s=dofnum_s,
        dofnum_v=dofnum_v,
        dofnum=dofnum,
        S_AA=sp.csr_matrix((dofnum_v, dofnum_v), dtype=complex),
        TT_VV=sp.csr_matrix((dofnum_s, dofnum_s), dtype=complex),
        TT_VA=sp.csr_matrix((dofnum_s, dofnum_v), dtype=complex),
        TT_AA=sp.csr_matrix((dofnum_v, dofnum_v), dtype=complex),
        dirichlet_s=dirdofs_s,
        dirichlet_v=dirdofs_v,
        free_s=free_s,
        free_v=free_v,
        n_modes=0,
        ports=[],
        wave_ports_num=0,
    )

    if not solve or free_v.size < 2:
        return system

    # ── Assemble frequency-independent blocks ──
    S_AA, TT_VV, TT_VA, TT_AA = _assemble_atv_blocks_2d(
        mesh, order, dofnum_s, dofnum_v
    )
    system.S_AA = S_AA
    system.TT_VV = TT_VV
    system.TT_VA = TT_VA
    system.TT_AA = TT_AA

    # ── Extract free submatrices ──
    S_free = S_AA[free_v][:, free_v].toarray()
    TT_VV_free = TT_VV[free_s][:, free_s]
    TT_VA_free = TT_VA[free_s][:, free_v].toarray()
    TT_AA_free = TT_AA[free_v][:, free_v].toarray()

    # ── Schur complement: M_schur = TT_AA - TT_AV @ inv(TT_VV) @ TT_VA ──
    try:
        lu = scipy.sparse.linalg.splu(TT_VV_free.tocsc())
    except RuntimeError:
        return system
    VV_inv_VA = lu.solve(TT_VA_free)
    M_schur = TT_AA_free - TT_VA_free.T @ VV_inv_VA

    # ── Generalized eigenproblem: S_free a = lambda M_schur a ──
    if solver == "arnoldi":
        solver = "arpack"
    if solver not in ("dense", "arpack", "auto"):
        raise ValueError(
            f"unknown solver {solver!r}; use 'dense', 'arpack' or 'auto'"
        )

    cand_lam = cand_vec = None
    if solver in ("arpack", "auto"):
        if shift is None:
            shift = -kk  # near the bottom: target lowest kc^2
        if shift == 0:
            raise ValueError(
                "shift must be non-zero for the shift-invert eigen-solver; "
                f"got shift={shift} (freq={freq} Hz gives kk={kk})"
            )
        result = _eig_arpack(S_free, M_schur, int(n_modes or free_v.size),
                             shift, eig_tol)
        if result is not None:
            cand_lam, cand_vec = result
            system.solver = "arpack"
        else:
            system.solver = "dense"
    else:
        system.solver = "dense"

    if cand_lam is None:
        lam, vectors = scipy.linalg.eig(S_free, M_schur)
        system.solver = "dense"
    else:
        lam, vectors = cand_lam, cand_vec

    lam = np.asarray(lam, dtype=complex)
    vectors = np.asarray(vectors, dtype=complex)

    # Discard non-finite eigenvalues.  On 2D transmission-line cross-sections
    # the TEM mode has lambda = kc^2 = 0 (f_res = 0 Hz) and must be kept, so we
    # do not apply the _STATIC_TOL relative filter -- that filter is for
    # 3D cavities where lambda ~ 0 modes are gauge/null-space artifacts.
    finite = np.isfinite(lam)
    lam = lam[finite]
    vectors = vectors[:, finite]
    if lam.size == 0:
        return system
    # Keep modes with non-negative kc^2.  The TEM mode sits at lambda = 0 but
    # may come back as a small negative value from numerical noise (the
    # Schur-complement pencil is singular on gradient fields); allow a small
    # tolerance.  Large negative spurious eigenvalues from the indefinite
    # Schur complement are rejected.
    real_lam = np.real(lam)
    tol = 1e-3  # absolute tolerance on kc^2; TEM noise is far below this
    physical = real_lam > -tol
    lam = lam[physical]
    vectors = vectors[:, physical]
    if lam.size == 0:
        return system

    # Order by ascending cutoff wavenumber (ascending resonant frequency).
    order_idx = np.argsort(np.real(lam), kind="stable")
    lam = lam[order_idx]
    vectors = vectors[:, order_idx]

    take = lam.size
    if n_modes is not None and int(n_modes) > 0:
        take = min(int(n_modes), take)
    lam = lam[:take]
    vectors = vectors[:, :take]

    # Clamp tiny negative kc^2 (numerical noise) to zero: TEM mode -> kc = 0.
    kc2 = np.maximum(np.real(lam), 0.0)
    kc = np.sqrt(kc2)
    f_res = C0 * kc / (2.0 * PI)

    # Map eigenvectors back to global A-DoF numbering (zero on Dirichlet DoFs).
    full = np.zeros((dofnum_v, take), dtype=complex)
    full[free_v, :] = vectors

    system.eigenvalues = lam
    system.cutoff_wavenumbers = kc
    system.resonant_frequencies = f_res
    system.eigenvectors = full
    system.n_modes = take
    return system


def assemble_em_atv_fw_eig(
    mesh,
    freq: float,
    order: int = 1,
    *,
    n_modes: Optional[int] = None,
    shift: Optional[float] = None,
    solver: str = "auto",
    eig_tol: float = 0.0,
    solve: bool = True,
) -> EMATVEigSystem:
    """Assemble and (by default) solve the A-V domain eigenproblem on a
    2D triangular or 3D tetrahedral mesh.

    Parameters
    ----------
    mesh : fe.mesh.mesh2d.Mesh2D | fe.mesh.mesh3d.Mesh3D
        A 2D triangular mesh or a 3D tetrahedral mesh (topology already built).
    freq : float
        Frequency in Hz; ``k0 = 2*pi*f/c0`` sets the default shift.
    order : int
        Polynomial order (1-4).  Order 1 assembles one scalar DoF per vertex
        and one vector DoF per edge.
    n_modes : int | None
        Number of eigenmodes to compute; ``None`` or 0 uses all physical modes.
    shift : float | None
        Shift for the ARPACK path; defaults to ``-kk`` (near the bottom of the
        spectrum, targeting the lowest cutoff wavenumbers).
    solver : str
        ``"dense"`` (full generalized eigensolve, default), ``"arpack"``
        (shift-invert with dense fallback), or ``"auto"`` (alias for arpack).
    eig_tol : float
        ARPACK tolerance.
    solve : bool
        When ``False`` only the matrices and DOF bookkeeping are returned.
    """
    is_2d = getattr(mesh, "n_tetras", 0) == 0 and getattr(mesh, "n_faces", 0) > 0
    if is_2d:
        return _assemble_em_atv_fw_eig_2d(
            mesh, freq, order,
            n_modes=n_modes, shift=shift, solver=solver,
            eig_tol=eig_tol, solve=solve,
        )
    if getattr(mesh, "n_tetras", 0) == 0:
        raise ValueError("em_atv_fw_eig requires a 2D triangular or 3D tetrahedral mesh")

    order = int(order)
    freq = float(freq)
    mesh.build_topology()

    k0 = 2.0 * PI * freq / C0
    kk = k0 * k0
    dofnum_s = scalar_dof_count(mesh, order)
    dofnum_v = vector_dof_count(mesh, order)
    dofnum = dofnum_s + dofnum_v

    # ── PerfectE Dirichlet DoFs on both V and A blocks ────────────────────
    dirdofs_s, dirdofs_v, _marked_edges = _collect_pec(mesh, order)

    # Order > 1: constrain non-nodal scalar DoFs (no gradient coupling,
    # otherwise TT_VV is singular on them).
    if order > 1:
        extra_s_parts: List[np.ndarray] = []
        for bc in mesh.boundaries:
            for fid in mesh.faces_for_boundary(bc):
                cdof = face_dof_map(mesh, order, int(fid))
                n_nodal = _scalar_dof_count_3d(1)
                non_nodal = cdof.s[n_nodal:]
                if non_nodal.size:
                    extra_s_parts.append(np.asarray(non_nodal, dtype=np.int64))
        if extra_s_parts:
            dirdofs_s = np.unique(
                np.concatenate([dirdofs_s] + extra_s_parts)
            )

    # ── WavePort / LumpedPort: compute modes via em_av_fw machinery, then
    #     constrain their A/V DoFs (ports are excluded from the domain eig) ──
    ports: List[object] = []
    waveport_s_parts: List[np.ndarray] = []
    waveport_v_parts: List[np.ndarray] = []
    for bc in mesh.boundaries:
        if bc.type not in ("WavePort", "LumpedPort"):
            continue
        try:
            port = _port_modes_av(
                mesh, bc, order, k0, kk, freq,
                dirdofs_s, dirdofs_v, dofnum_s, dofnum_v, dofnum,
                n_modes=n_modes, shift=shift, eig_tol=eig_tol,
            )
        except ValueError:
            # Port too small to support modes; skip it.
            continue
        ports.append(port)
        waveport_v_parts.append(np.asarray(port.edges, dtype=np.int64))
        if port.edges_s is not None and port.edges_s.size:
            waveport_s_parts.append(np.asarray(port.edges_s, dtype=np.int64))

    if waveport_v_parts:
        dirdofs_v = np.unique(
            np.concatenate([dirdofs_v] + waveport_v_parts)
        )
    if waveport_s_parts:
        dirdofs_s = np.unique(
            np.concatenate([dirdofs_s] + waveport_s_parts)
        )

    # ── Free DoFs ─────────────────────────────────────────────────────────
    free_v = np.setdiff1d(np.arange(dofnum_v, dtype=np.int64), dirdofs_v)
    free_s = np.setdiff1d(np.arange(dofnum_s, dtype=np.int64), dirdofs_s)

    system = EMATVEigSystem(
        mesh=mesh,
        freq=freq,
        order=order,
        k0=k0,
        kk=kk,
        dofnum_s=dofnum_s,
        dofnum_v=dofnum_v,
        dofnum=dofnum,
        S_AA=sp.csr_matrix((dofnum_v, dofnum_v), dtype=complex),
        TT_VV=sp.csr_matrix((dofnum_s, dofnum_s), dtype=complex),
        TT_VA=sp.csr_matrix((dofnum_s, dofnum_v), dtype=complex),
        TT_AA=sp.csr_matrix((dofnum_v, dofnum_v), dtype=complex),
        dirichlet_s=dirdofs_s,
        dirichlet_v=dirdofs_v,
        free_s=free_s,
        free_v=free_v,
        n_modes=0,
        ports=ports,
        wave_ports_num=sum(p.n_modes for p in ports),
    )

    # 3D: waveguide port cross-section analysis only.  The 3D domain cavity
    # eigenproblem now lives in em_av_fw_eig; em_atv_fw_eig on 3D computes port
    # modes and never assembles or solves the domain system.  A 3D model with
    # no WavePort/LumpedPort boundaries has nothing to do here.
    if not ports:
        raise ValueError(
            "em_atv_fw_eig on a 3D mesh requires WavePort/LumpedPort "
            "boundaries (cross-section port analysis); use "
            "em_av_fw_eig for 3D domain cavity eigenmodes"
        )
    system.solver = "port"
    return system
