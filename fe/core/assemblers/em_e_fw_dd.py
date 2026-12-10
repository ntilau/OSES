"""3D H(curl) curl-curl assembly with Schur-complement domain decomposition.

Partitions a 3D tetrahedral mesh into *n_dd* non-overlapping subdomains,
builds the curl-curl system via the same pipeline as
:mod:`fe.core.assemblers.em_e_fw`, and solves the TFE-reduced system by
eliminating each subdomain's interior DOFs through its local Schur
complement.  The coupled port+interface Schur system is solved directly
(with SuperLU) or iteratively (Jacobi / Gauss-Seidel with direct fallback),
and interior DOFs are back-substituted.

With ``n_dd == 1`` this reduces to a direct solve of the same reduced
system that :func:`assemble_em_e_fw` builds.

Two solve modes are available: non-overlapping Schur-complement
(substructuring) domain decomposition, which is exact and matches
:func:`assemble_em_e_fw` to solver tolerance; and a preconditioned-Krylov
path: GMRES on the exact reduced operator, preconditioned by block-Jacobi /
block-Gauss-Seidel sweeps over subdomain blocks regularised by first-order
Robin transmission conditions (``alpha = -j*k0``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg
import scipy.sparse.linalg as spla

from ..dof import face_dof_map, vector_dof_map
from ..multigrid import (
    LinearSolver,
    SolverOptions,
    mixed_precision_solve,
    nested_level_indices,
)
from .em_e_fw import (
    EMESystem,
    _full_symmetric,
    assemble_em_e_fw,
    ReducedSystemSolver,
)
from ..element_matrix import Material, element_matrices_3d, element_matrices_face

__all__ = ["EMESystem", "DomainDecomposition", "assemble_em_e_fw_dd"]

#: DD iteration is considered converged below this relative change.
_DD_TOL = 1e-8
#: Maximum DD sweeps.
_DD_MAX_ITER = 200


@dataclass
class _Subdomain:
    """One DD subdomain: its tets, its interior/interface DOF split."""

    tet_ids: np.ndarray
    """Global tet ids belonging to this subdomain."""

    interior_dofs: np.ndarray
    """Global vector DOF numbers interior to this subdomain (incl. Dirichlet)."""

    interface_dofs: np.ndarray
    """Global vector DOF numbers on this subdomain's interface."""

    lu: Optional[object] = None
    """LU factorisation of the free interior-interior block (built on first use)."""

    A_ii_dp: Optional[sp.csc_matrix] = None
    """Double-precision interior block, kept only for ``+mxd`` refinement."""


class DomainDecomposition:
    """Non-overlapping domain decomposition for the 3D curl-curl problem.

    Owns the mesh, polynomial order, subdomain count and the partitioned DOF
    layout, exposing the DD lifecycle as methods:

    * :meth:`partition` -- assign tets to subdomains by geometric slabs.
    * :meth:`classify` -- split global vector DOFs into interior/interface.
    * :meth:`build_subdomains` -- build per-subdomain :class:`_Subdomain` objects.
    * :meth:`schur_solve` -- direct Schur-complement substructuring solve.
    * :meth:`krylov_solve` -- Robin-TC preconditioned GMRES solve.

    The numerical work is delegated to the module-level helpers, which are
    kept unchanged so existing callers and tests keep working.
    """

    def __init__(
        self,
        mesh,
        order: int,
        n_dd: int,
        dofnum: int,
        k0: float = 0.0,
        kk: float = 0.0,
    ) -> None:
        self.mesh = mesh
        self.order = int(order)
        self.n_dd = int(n_dd)
        self.dofnum = int(dofnum)
        self.k0 = float(k0)
        self.kk = float(kk)
        self.tet_sub: Optional[np.ndarray] = None
        self.is_interface: Optional[np.ndarray] = None
        self.interior_per_sub: List[np.ndarray] = []
        self.interface_per_sub: List[np.ndarray] = []
        self.subdomains: List[_Subdomain] = []

    def partition(self) -> np.ndarray:
        """Assign each tet to one of *n_dd* subdomains by geometric slabs."""
        self.tet_sub = _partition_tets(self.mesh, self.n_dd)
        return self.tet_sub

    def classify(
        self,
    ) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray]]:
        """Classify global vector DOFs as interior/interface per subdomain."""
        if self.tet_sub is None:
            self.partition()
        (self.is_interface, self.interior_per_sub,
         self.interface_per_sub) = _classify_dofs(
            self.mesh, self.order, self.tet_sub, self.n_dd, self.dofnum
        )
        return self.is_interface, self.interior_per_sub, self.interface_per_sub

    def build_subdomains(self) -> List[_Subdomain]:
        """Build per-subdomain :class:`_Subdomain` objects.

        Interior LU factorizations are created lazily by the solve methods
        from the reduced matrix's interior blocks.
        """
        if self.tet_sub is None:
            self.partition()
        if not self.interior_per_sub:
            self.classify()
        self.subdomains = _build_subdomain_blocks(
            self.mesh, self.order, self.k0, self.kk, self.dofnum,
            self.tet_sub, self.n_dd,
            self.interior_per_sub, self.interface_per_sub,
        )
        return self.subdomains

    def schur_solve(
        self,
        result: EMESystem,
        top_idx: np.ndarray,
        interior_idx_per_sub: List[np.ndarray],
        preconditioner: str,
        mxd: bool = False,
    ) -> np.ndarray:
        """Solve the reduced system via Schur-complement substructuring.

        Eliminates each subdomain's free interior DOFs through its local
        Schur complement, solves the coupled port+interface system directly
        (or iteratively with Jacobi/Gauss-Seidel and direct fallback), and
        back-substitutes the interiors.  Returns the full reduced solution.
        """
        self.build_subdomains()
        return _dd_schur_solve(
            result, self.subdomains, top_idx, interior_idx_per_sub,
            preconditioner, mxd=mxd,
        )

    def krylov_solve(
        self,
        result: EMESystem,
        interior_idx_per_sub: List[np.ndarray],
        interface_dofs_all: np.ndarray,
        global_to_reduced: np.ndarray,
        tet_sub: np.ndarray,
        preconditioner: str,
        solver: Optional[SolverOptions],
        power: float,
        mxd: bool = False,
        robin_order: int = 1,
        robin_beta_scale: float = 1.0,
    ) -> EMESystem:
        """Solve the reduced system with DD-preconditioned GMRES.

        GMRES on the exact reduced operator, preconditioned by block-Jacobi
        or block-Gauss-Seidel sweeps over Robin-regularised subdomain blocks,
        with direct fallback on failure.
        """
        self.build_subdomains()
        return _solve_dd_krylov(
            result, self.subdomains, interior_idx_per_sub, interface_dofs_all,
            global_to_reduced, tet_sub, self.n_dd, preconditioner, solver,
            power, mxd=mxd, robin_order=robin_order,
            robin_beta_scale=robin_beta_scale,
        )


def _partition_tets(mesh, n_dd: int) -> np.ndarray:
    """Assign each tet to one of *n_dd* subdomains by geometric slabs.

    Splits along the longest axis of the node bounding box into slabs of
    (nearly) equal tet count.  Deterministic and simple.
    """
    n_tetras = mesh.n_tetras
    if n_dd <= 1 or n_tetras <= n_dd:
        return np.zeros(n_tetras, dtype=np.int64)

    nodes = mesh.nodes
    tet_centers = nodes[mesh.tetras].mean(axis=1)
    extent = nodes.max(axis=0) - nodes.min(axis=0)
    axis = int(np.argmax(extent))

    order = np.argsort(tet_centers[:, axis], kind="stable")
    sub_ids = np.empty(n_tetras, dtype=np.int64)
    slab_size = n_tetras // n_dd
    remainder = n_tetras % n_dd
    start = 0
    for sid in range(n_dd):
        size = slab_size + (1 if sid < remainder else 0)
        sub_ids[order[start:start + size]] = sid
        start += size
    return sub_ids


def _ensure_topology(mesh) -> None:
    if getattr(mesh, "tet_edges", None) is None:
        mesh.build_topology()


def _material_for_tet(mesh, tet_id: int) -> Material:
    return Material.from_solid(mesh.material_for_tet(int(tet_id)))


def _upper_triplets(v: np.ndarray, block: np.ndarray):
    rows, cols = np.nonzero(v[:, None] <= v[None, :])
    return v[rows], v[cols], block[rows, cols]


def _dense_to_sparse(parts, size: int) -> sp.csr_matrix:
    if not parts:
        return sp.csr_matrix((size, size), dtype=complex)
    rows = np.concatenate([p[0] for p in parts])
    cols = np.concatenate([p[1] for p in parts])
    vals = np.concatenate([p[2] for p in parts])
    matrix = sp.coo_matrix((vals, (rows, cols)), shape=(size, size), dtype=complex)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    return matrix.tocsr()


def _assemble_subdomain_matrix(mesh, tet_ids: np.ndarray, order: int, k0: float,
                                kk: float, dofnum: int) -> sp.csr_matrix:
    """Assemble ``S + k0*Z - kk*T`` for a subset of tets, upper triangle only."""
    parts = []
    for tet_id in tet_ids:
        material = _material_for_tet(mesh, int(tet_id))
        lmat = element_matrices_3d(order, mesh.tet_geo(int(tet_id)), material)
        block = lmat.S + k0 * lmat.Z - kk * lmat.T
        v = vector_dof_map(mesh, order, int(tet_id))
        parts.append(_upper_triplets(v, block))
    return _dense_to_sparse(parts, dofnum)


def _classify_dofs(mesh, order: int, tet_sub: np.ndarray, n_dd: int,
                   dofnum: int) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray]]:
    """Classify each vector DOF as interior or interface per subdomain.

    An edge DOF is *interface* when its edge is shared by tets from more
    than one subdomain.  A face DOF (order >= 2) is *interface* when its
    face is adjacent to tets from more than one subdomain.  Boundary faces
    (one adjacent tet) are interior to that tet's subdomain.

    Returns a boolean mask plus per-subdomain lists of interior and
    interface DOF numbers.
    """
    _ensure_topology(mesh)

    n_edges = mesh.n_edges
    n_faces = mesh.n_faces

    is_interface = np.zeros(dofnum, dtype=bool)

    # ── Edge DOFs ──────────────────────────────────────────────────
    # An edge DOF is interface when its edge is shared by tets from more
    # than one subdomain.
    edge_subs: Dict[int, set] = {}
    for tet_id in range(mesh.n_tetras):
        sid = int(tet_sub[tet_id])
        for edge_id in mesh.tet_edges[tet_id]:
            edge_subs.setdefault(int(edge_id), set()).add(sid)

    # Edge DOF offsets per layer, matching _vector_dof_map_tet's layout.
    if order == 1:
        edge_offsets = (0,)
    elif order == 2:
        edge_offsets = (0, n_edges)
    elif order == 3:
        edge_offsets = (0, n_edges, 2 * n_edges + 2 * n_faces)
    elif order == 4:
        edge_offsets = (0, n_edges, 2 * n_edges + 4 * n_faces,
                        3 * n_edges + 4 * n_faces)
    else:
        edge_offsets = tuple(layer * n_edges for layer in range(order))

    for edge_id, subs in edge_subs.items():
        iface = len(subs) > 1
        for offset in edge_offsets:
            dof = edge_id + offset
            if dof < dofnum:
                is_interface[dof] = iface

    # ── Face DOFs ──────────────────────────────────────────────────
    # A face DOF is interface when its face is adjacent to tets from more
    # than one subdomain.  Boundary faces (one adjacent tet) belong to a
    # single subdomain and are interior.
    if order >= 2 and mesh.face_adj_tet is not None:
        if order == 2:
            face_offsets = (2 * n_edges, 2 * n_edges + n_faces)
        elif order == 3:
            face_offsets = tuple(2 * n_edges + k * n_faces for k in range(6))
        elif order == 4:
            face_offsets = (tuple(2 * n_edges + k * n_faces for k in range(4)) +
                            tuple(4 * n_edges + (4 + k) * n_faces for k in range(8)))
        else:
            face_offsets = ()

        face_subs: Dict[int, set] = {}
        for face_id in range(mesh.n_faces):
            subs = {int(tet_sub[int(tid)]) for tid in mesh.face_adj_tet[face_id]}
            face_subs[int(face_id)] = subs

        for face_id, subs in face_subs.items():
            iface = len(subs) > 1
            for offset in face_offsets:
                dof = offset + face_id
                if dof < dofnum:
                    is_interface[dof] = iface

    # ── Per-subdomain splits ───────────────────────────────────────
    interior_per_sub: List[np.ndarray] = []
    interface_per_sub: List[np.ndarray] = []
    for sid in range(n_dd):
        tet_mask = tet_sub == sid
        tet_ids = np.flatnonzero(tet_mask)

        parts: List[np.ndarray] = []

        # Edge DOFs from this subdomain's tets.
        edge_ids = np.unique(mesh.tet_edges[tet_mask].ravel())
        for offset in edge_offsets:
            parts.append(edge_ids + offset)

        # Face DOFs from faces adjacent to this subdomain's tets.
        if order >= 2 and mesh.tet_faces is not None:
            face_ids_sub: set = set()
            for tet_id in tet_ids:
                for face_id in mesh.tet_faces[tet_id]:
                    face_ids_sub.add(int(face_id))
            if face_ids_sub:
                face_ids_arr = np.array(sorted(face_ids_sub), dtype=np.int64)
                if order == 2:
                    fo = (2 * n_edges, 2 * n_edges + n_faces)
                elif order == 3:
                    fo = tuple(2 * n_edges + k * n_faces for k in range(6))
                elif order == 4:
                    fo = (tuple(2 * n_edges + k * n_faces for k in range(4)) +
                          tuple(4 * n_edges + (4 + k) * n_faces for k in range(8)))
                else:
                    fo = ()
                for offset in fo:
                    parts.append(face_ids_arr + offset)

        # Tet-interior DOFs (order 3 and 4): each tet's interior DOFs
        # belong to exactly one subdomain, so they are always interior.
        if order == 3:
            base = 3 * n_edges + 6 * n_faces
            for k in range(3):
                parts.append(tet_ids + base + k * mesh.n_tetras)
        elif order == 4:
            base = 4 * n_edges + 12 * n_faces
            for k in range(12):
                parts.append(tet_ids + base + k * mesh.n_tetras)

        if parts:
            sub_dofs = np.unique(np.concatenate(parts))
            sub_dofs = sub_dofs[sub_dofs < dofnum]
        else:
            sub_dofs = np.empty(0, dtype=np.int64)

        interior_per_sub.append(sub_dofs[~is_interface[sub_dofs]])
        interface_per_sub.append(sub_dofs[is_interface[sub_dofs]])

    return is_interface, interior_per_sub, interface_per_sub


def _build_subdomain_blocks(mesh, order: int, k0: float, kk: float, dofnum: int,
                            tet_sub: np.ndarray, n_dd: int,
                            interior_per_sub: List[np.ndarray],
                            interface_per_sub: List[np.ndarray]) -> List[_Subdomain]:
    """Build per-subdomain :class:`_Subdomain` objects.

    The actual interior block ``A_ii`` is factorised lazily from the reduced
    matrix in :func:`_dd_schur_solve`; here we only record the DOF split.
    """
    subdomains = []
    for sid in range(n_dd):
        tet_ids = np.flatnonzero(tet_sub == sid)
        subdomains.append(_Subdomain(
            tet_ids=tet_ids,
            interior_dofs=interior_per_sub[sid],
            interface_dofs=interface_per_sub[sid],
        ))
    return subdomains


def _jacobi_schur_step(subdomains: List[_Subdomain],
                       interface_dofs_all: np.ndarray,
                       x_ifc: np.ndarray,
                       rhs_ifc: np.ndarray,
                       dofnum: int,
                       preconditioner: str) -> np.ndarray:
    """One Jacobi/Gauss-Seidel sweep on the interface Schur system.

    Kept for API compatibility; the active solve path is
    :func:`_dd_schur_solve`.
    """
    ifc_to_local = np.full(dofnum, -1, dtype=np.int64)
    ifc_to_local[interface_dofs_all] = np.arange(interface_dofs_all.size)

    new_x = x_ifc.copy()
    for sub in subdomains:
        if sub.interface_dofs.size == 0:
            continue

        local_ifc = sub.interface_dofs
        local_ifc_idx = ifc_to_local[local_ifc]
        x_local = x_ifc[local_ifc_idx]

        # Diagonal relaxation scaling (identity placeholder; the real Schur
        # diagonal is assembled in :func:`_dd_schur_solve`).
        new_x[local_ifc_idx] = x_local + (rhs_ifc[local_ifc_idx] - x_local)

    return new_x


# ── local solver helpers (mirror of em_e_fw's private reduce/solve/finish) ──


def _solve_incident(
    result: EMESystem, solver: Optional[SolverOptions]
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Solve the full incident-wave system with the shared solver policy.

    Mirrors :func:`em_e_fw._incident_solve`: the symmetric expansion of the
    assembled matrix is formed, the Dirichlet rows/columns are zeroed and
    replaced by an identity diagonal, and the p-levels span every global
    vector DOF.
    """
    full = _full_symmetric(result.A).tolil()
    dirdofv = np.asarray(result.dirichlet_v, dtype=np.int64)
    full[dirdofv, :] = 0.0
    full[:, dirdofv] = 0.0
    full[dirdofv, dirdofv] = 1.0
    full = full.tocsr()

    opts = solver
    if opts is not None and result.order < 2:
        opts = opts.direct()
    levels = nested_level_indices(
        result.mesh,
        result.order,
        np.arange(result.dofnum, dtype=np.int64),
        kind="vector",
    )
    return LinearSolver(full, opts=opts, levels=levels, is_spd=False).solve_with_stats(
        result.B
    )


def _solve_reduced(
    result: EMESystem, solver: Optional[SolverOptions]
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Solve the TFE-reduced waveport system with the shared solver policy.

    The reduced vector is ``[port modal amplitudes; nonwave DOFs]``; the
    p-levels keep every modal amplitude and the H(curl) unknowns below each
    coarse level's vector DOF count.
    """
    rsolver = ReducedSystemSolver(result, solver)
    levels = rsolver.reduced_levels(result.nonwave_ids, int(result.wave_ports_num))
    return rsolver.solve(_full_symmetric(result.A), result.B, levels)


def _finish_reduced(
    result: EMESystem, solution: np.ndarray, power: float
) -> EMESystem:
    """Store the reduced solution and derive ``Sp``/``Sol``/``S``."""
    return ReducedSystemSolver(result).finish_reduced(solution)


# ── Schur-complement domain decomposition ───────────────────────────────────


def _dd_schur_solve(
    result: EMESystem,
    subdomains: List[_Subdomain],
    top_idx: np.ndarray,
    interior_idx_per_sub: List[np.ndarray],
    preconditioner: str,
    mxd: bool = False,
) -> np.ndarray:
    """Solve the reduced system via Schur-complement domain decomposition.

    Eliminates every subdomain's free interior DOFs through its local Schur
    complement, solves the coupled port+interface Schur system directly
    (SuperLU) or iteratively (Jacobi / Gauss-Seidel with direct fallback),
    and back-substitutes the interiors.  Returns the full reduced solution
    vector of shape ``(dofreal, n_rhs)`` indexed by reduced row number.

    When *mxd* is set, each subdomain's interior block is factorised in
    single precision with SuperLU and double precision is recovered by
    iterative refinement (the ``+mxd`` mixed-precision direct solver).
    """
    A_full = _full_symmetric(result.A)
    B = result.B
    dofreal = int(result.dofreal)
    n_rhs = int(B.shape[1])
    n_top = int(top_idx.size)

    # Top block (ports + free interface) and its RHS, as dense arrays.  The
    # Schur complement is small (ports + interface only), so dense is cheaper
    # than sparse bookkeeping and avoids sparse/dense arithmetic pitfalls.
    A_tt = A_full[np.ix_(top_idx, top_idx)].toarray()
    b_top = B[top_idx, :]
    if sp.issparse(b_top):
        b_top = b_top.toarray()

    # Schur complement: S = A_tt - sum_i A_tI_i @ A_ii_i^{-1} @ A_It_i.
    S = A_tt.copy()
    g = b_top.copy()

    # Diagonal of S for the iterative preconditioner.
    diag_S: Optional[np.ndarray] = None
    if preconditioner in ("gs", "jacobi"):
        diag_S = np.diag(S).copy().astype(complex)

    for sub, int_idx in zip(subdomains, interior_idx_per_sub):
        if int_idx.size == 0:
            continue

        # Factor the free interior block A_ii = A_full[int, int].
        # A_full is already fully symmetric, so A_ii is symmetric as-is;
        # do NOT re-apply _full_symmetric (it would double off-diagonals).
        if sub.lu is None:
            A_ii = A_full[np.ix_(int_idx, int_idx)].tocsc()
            if mxd:
                sub.lu = spla.splu(A_ii.astype(np.complex64))
                sub.A_ii_dp = A_ii
            else:
                sub.lu = scipy.sparse.linalg.splu(A_ii)

        solve_ii = _block_solver(sub.lu, sub.A_ii_dp, mxd)

        A_tI = A_full[np.ix_(top_idx, int_idx)].toarray()     # (n_top, n_int)
        A_It = A_full[np.ix_(int_idx, top_idx)].toarray()     # (n_int, n_top)
        b_I = B[int_idx, :]
        if sp.issparse(b_I):
            b_I = b_I.toarray()

        # A_ii^{-1} @ A_It  and  A_ii^{-1} @ b_I.
        Z = solve_ii(A_It)                                   # (n_int, n_top)
        W = solve_ii(b_I)                                    # (n_int, n_rhs)

        # Accumulate the Schur complement and corrected RHS.
        S = S - A_tI @ Z
        g = g - A_tI @ W

        if diag_S is not None:
            diag_S -= np.einsum("ij,ji->i", A_tI, Z)

    # Solve the Schur system S x_top = g.
    x_top: Optional[np.ndarray] = None
    if preconditioner in ("gs", "jacobi") and n_top > 0:
        x_top = _schur_iterative(sp.csr_matrix(S), g, diag_S, preconditioner)
    if x_top is None:
        # Direct SuperLU solve of the Schur system (exact, matches em_e_fw).
        x_top = scipy.sparse.linalg.spsolve(sp.csc_matrix(S), g)

    # Back-substitute interiors: x_I = A_ii^{-1} (b_I - A_It @ x_top).
    x_full = np.zeros((dofreal, n_rhs), dtype=complex)
    x_full[top_idx, :] = x_top

    for sub, int_idx in zip(subdomains, interior_idx_per_sub):
        if int_idx.size == 0 or sub.lu is None:
            continue
        solve_ii = _block_solver(sub.lu, sub.A_ii_dp, mxd)
        A_It = A_full[np.ix_(int_idx, top_idx)].toarray()
        b_I = B[int_idx, :]
        if sp.issparse(b_I):
            b_I = b_I.toarray()
        rhs = b_I - A_It @ x_top
        x_full[int_idx, :] = solve_ii(rhs)

    return x_full


def _schur_iterative(S: sp.csr_matrix, g: np.ndarray,
                     diag_S: Optional[np.ndarray], preconditioner: str
                     ) -> Optional[np.ndarray]:
    """Iteratively solve ``S x = g`` by Jacobi or Gauss-Seidel relaxation.

    Returns the converged solution, or ``None`` if the iteration did not
    converge within :data:`_DD_MAX_ITER` sweeps (caller falls back to direct).
    """
    n_top = int(S.shape[0])
    n_rhs = int(g.shape[1])
    x = np.zeros((n_top, n_rhs), dtype=complex)
    S_csc = S.tocsc()

    if diag_S is not None:
        inv_d = 1.0 / np.where(np.abs(diag_S) > 1e-14, diag_S, 1.0 + 0j)
    else:
        inv_d = np.ones(n_top, dtype=complex)

    if preconditioner == "gs":
        S_lower = sp.tril(S_csc, k=0, format="csc")
        S_upper = sp.triu(S_csc, k=0, format="csc")

    for _ in range(_DD_MAX_ITER):
        r = g - S_csc @ x
        if float(np.linalg.norm(r)) < _DD_TOL:
            return x

        if preconditioner == "gs":
            # Symmetric Gauss-Seidel: forward sweep on (L+D), backward on U.
            dx = scipy.sparse.linalg.spsolve_triangular(S_lower, r, lower=True)
            x = x + dx
            r = g - S_csc @ x
            dx = scipy.sparse.linalg.spsolve_triangular(S_upper, r, lower=False)
            x = x + dx
        else:
            # Damped Jacobi.
            x = x + inv_d[:, None] * r

    if float(np.linalg.norm(g - S_csc @ x)) < _DD_TOL:
        return x
    return None


# ── Robin-regularised subdomain blocks ──────────────────────────────────────

#: Default stopping criterion for the preconditioned GMRES.
_DD_KRYLOV_TOL = 1e-3

#: Restart cycles for the default GMRES budget (30 inner iterations per cycle,
#: i.e. at most 900 inner iterations per right-hand side).  Bounds a stagnating
#: solve before the direct fallback; an explicit iterative ``solver`` overrides
#: it.
_DD_KRYLOV_MAX_CYCLES = 30

#: Mixed precision (``+mxd``): number of double-precision iterative-refinement
#: sweeps used to recover accuracy from a single-precision SuperLU factor.
def _block_solver(
    lu: Optional[object], block_dp: Optional[sp.csc_matrix], mxd: bool
) -> Optional[Callable[[np.ndarray], np.ndarray]]:
    """Return a callable solving ``block x = rhs`` for a subdomain block.

    When *mxd* is set, *lu* is a single-precision SuperLU factor of
    ``block_dp.astype(complex64)`` and the solve uses double-precision
    iterative refinement (:func:`fe.core.multigrid.mixed_precision_solve`).
    Otherwise *lu* is a plain double-precision SuperLU factor and *block_dp*
    is unused.
    """
    if lu is None:
        return None
    if mxd and block_dp is not None:
        def solve(rhs: np.ndarray) -> np.ndarray:
            return mixed_precision_solve(lu, block_dp, rhs)
    else:
        solve = lu.solve  # type: ignore[assignment]
    return solve



def _assemble_robin_term(
    mesh,
    tet_ids: np.ndarray,
    order: int,
    k0: float,
    dofnum: int,
    tet_sub: np.ndarray,
    robin_order: int = 1,
    robin_beta_scale: float = 1.0,
) -> sp.csr_matrix:
    """Build one subdomain's Robin interface term ``-T_ii`` (full symmetric).

    First order (Floch 2013 Eq. 7, ``alpha = -j*k0``):
        -T_ii = +j*k0 <pi_t, pi_t>_Gamma        (face mass matrix Tt)

    Second order (Rawat & Lee 2010, Floch 2013 ref [6]): adds the surface
    curl-curl (stiffness) term
        -T_ii = +j*k0 <pi_t, pi_t> + beta <curl_t pi_t, curl_t pi_t>_Gamma
    with ``beta = -j * robin_beta_scale / k0`` (default scale 1.0).  Order 1
    reproduces the current behaviour exactly; order 2 gives the second-order
    Robin-Robin transmission condition.

    The volume curl-curl/mass and ABC terms are already present in the exact
    diagonal block; only this interface term is added on top of it.
    """
    _ensure_topology(mesh)
    tet_set = {int(t) for t in tet_ids}
    alpha = -1j * k0
    # Second-order Robin coefficient: beta = -j * scale / k0  (= 1/(j*k0) at scale 1).
    robin_beta = (-1j * robin_beta_scale / k0) if k0 != 0 else 0.0 + 0.0j
    parts = []

    for fid in range(mesh.n_faces):
        adjacent = mesh.face_adj_tet[fid]
        if adjacent.size != 2:
            continue  # boundary face, not an interface
        if int(tet_sub[adjacent[0]]) == int(tet_sub[adjacent[1]]):
            continue  # same subdomain
        if int(adjacent[0]) not in tet_set and int(adjacent[1]) not in tet_set:
            continue
        lmat = element_matrices_face(order, mesh.fac_geo(fid), mesh.int_node(fid))
        cdof = face_dof_map(mesh, order, fid)
        face_mat = lmat.Tt * (-alpha)
        if robin_order >= 2:
            face_mat = face_mat + lmat.St * robin_beta
        parts.append(_upper_triplets(cdof.v, face_mat))

    matrix = _dense_to_sparse(parts, dofnum)
    return _full_symmetric(matrix)


# ── Preconditioned Krylov solver ────────────────────────────────────────────

def _solve_dd_krylov(
    result: EMESystem,
    subdomains: List[_Subdomain],
    interior_idx_per_sub: List[np.ndarray],
    interface_dofs_all: np.ndarray,
    global_to_reduced: np.ndarray,
    tet_sub: np.ndarray,
    n_dd: int,
    preconditioner: str,
    solver: Optional[SolverOptions],
    power: float,
    mxd: bool = False,
    robin_order: int = 1,
    robin_beta_scale: float = 1.0,
) -> EMESystem:
    """Solve the reduced system with DD-preconditioned GMRES.

    The operator solved is the *exact* conforming reduced system ``A`` (the same
    operator the direct Schur path and ``em_e_fw`` solve), so the result matches
    them.  The *preconditioner* is built from the Robin-regularised subdomain
    operators ``A_i``: each block is the exact diagonal block of the
    conforming system (volume curl-curl/mass + ABC) augmented with the Robin
    self term ``-T_ii = +j*k0 <pi_t, pi_t>`` on that subdomain's interface
    faces.  The reduced unknowns are partitioned into disjoint blocks: the
    small port block, then each subdomain's interiors plus the interface DOFs
    it owns.

    * ``dd_gs``     -- block-Gauss-Seidel (default): a forward sweep that
      updates the residual after each block with the exact off-diagonal
      coupling.
    * ``dd_jacobi`` -- block-Jacobi ``M_JA = diag(A_port, A_1, ..., A_N)``:
      every block is solved independently.

    GMRES uses the default stopping criterion ``epsilon = 1e-3`` and a bounded
    iteration budget unless an explicit iterative ``solver`` supplies its own
    tolerance and limits.  On failure the shared solver policy falls back to a
    direct SuperLU solve of ``A``.

    When *mxd* is set, every block factorisation is built in single precision
    with SuperLU and double precision is recovered by iterative refinement
    (the ``+mxd`` mixed-precision direct solver).
    """
    dofreal = int(result.dofreal)
    wpn = int(result.wave_ports_num)
    B = result.B
    nonwave_ids = result.nonwave_ids

    # Exact operator to solve: the same full symmetric reduced system as
    # ``em_e_fw``.  The Robin terms live only in the preconditioner, never in
    # the operator (otherwise the PDE would change and the answer would differ).
    A_op = _full_symmetric(result.A).tocsr()

    # ── Disjoint blocks: the port block, then each subdomain's interiors plus
    # the interface DOFs it owns (lowest subdomain wins).  The blocks form a
    # genuine partition of the reduced unknowns.
    ifc_owner: Dict[int, int] = {}
    for sid in range(n_dd):
        for gid in subdomains[sid].interface_dofs:
            gid = int(gid)
            if gid not in ifc_owner:
                ifc_owner[gid] = sid

    blocks: List[np.ndarray] = [np.arange(wpn, dtype=np.int64)]
    for sid in range(n_dd):
        owned = {int(r) for r in interior_idx_per_sub[sid]}
        for gid in subdomains[sid].interface_dofs:
            gid = int(gid)
            if ifc_owner.get(gid) != sid:
                continue
            rid = int(global_to_reduced[gid])
            if rid >= 0:
                owned.add(rid)
        blocks.append(np.array(sorted(owned), dtype=np.int64))

    # ── Factor each block: its exact diagonal block, plus the Robin interface
    # term -T_ii = +j*k0 <pi_t, pi_t> for the subdomain blocks.  The exact
    # diagonal block already carries the volume
    # curl-curl/mass and ABC terms, so only the interface term is added.
    block_solves: List[Optional[Callable[[np.ndarray], np.ndarray]]] = []
    for bi, idx in enumerate(blocks):
        if idx.size == 0:
            block_solves.append(None)
            continue
        block = A_op[np.ix_(idx, idx)].tocsc()
        if bi > 0:
            gidx = nonwave_ids[idx - wpn]
            robin = _assemble_robin_term(
                result.mesh, subdomains[bi - 1].tet_ids, result.order,
                result.k0, result.dofnum, tet_sub,
                robin_order=robin_order, robin_beta_scale=robin_beta_scale,
            )
            block = (block + robin[np.ix_(gidx, gidx)]).tocsc()
        try:
            if mxd:
                # Single-precision SuperLU factor; double precision recovered by
                # iterative refinement in _sp_refined_solve.
                lu_sp = spla.splu(block.astype(np.complex64))
                block_solves.append(_block_solver(lu_sp, block, mxd=True))
            else:
                block_solves.append(_block_solver(spla.splu(block), None, mxd=False))
        except Exception:
            block_solves.append(None)

    def dd_apply(x):
        x = np.asarray(x)
        was_1d = x.ndim == 1
        if was_1d:
            x = x[:, None]
        y = np.zeros_like(x)

        if preconditioner == "dd_jacobi":
            # Block-Jacobi (Eq. 23): solve every block independently.
            for idx, solve_block in zip(blocks, block_solves):
                if solve_block is None or idx.size == 0:
                    continue
                y[idx, :] = solve_block(x[idx, :])
        else:
            # Block-Gauss-Seidel (Eq. 24): forward sweep, updating the residual
            # after each block with the exact off-diagonal coupling.  The
            # update is a sparse matvec of the scattered block solution.
            r = x.copy()
            zfull = np.zeros_like(x)
            for idx, solve_block in zip(blocks, block_solves):
                if solve_block is None or idx.size == 0:
                    continue
                z = solve_block(r[idx, :])
                y[idx, :] = z
                zfull[idx, :] = z
                r -= A_op @ zfull
                zfull[idx, :] = 0.0
        return y[:, 0] if was_1d else y

    M = spla.LinearOperator((dofreal, dofreal), matvec=dd_apply, dtype=complex)

    # ── GMRES with the DD preconditioner ──
    if solver is not None and solver.method != "direct":
        tol = float(solver.tol)
        max_cycles = int(solver.maxiter) if int(solver.maxiter) > 0 else 0
        restart = int(solver.restart) if int(solver.restart) > 0 else 0
    else:
        tol = _DD_KRYLOV_TOL
        # ``maxiter`` is SciPy's restart-cycle count: cap the default budget so
        # a stagnating block-Jacobi solve cannot spin for tens of thousands of
        # inner iterations before the direct fallback.
        max_cycles = _DD_KRYLOV_MAX_CYCLES
        restart = 0
    opts = SolverOptions(
        method="gmres", tol=tol, preconditioner=preconditioner,
        maxiter=max_cycles, restart=restart, min_dof=0, direct_fallback=True,
    )
    solution, stats = LinearSolver(
        A_op, opts=opts, levels=[], is_spd=False, preconditioner=M
    ).solve_with_stats(B)

    free_ifc = int(np.count_nonzero(global_to_reduced[interface_dofs_all] >= 0))
    result.solver_stats = {
        "method": "dd_krylov",
        "preconditioner": preconditioner,
        "n_dd": int(n_dd),
        "n_interface": free_ifc,
        "n_interior": int(nonwave_ids.size - free_ifc),
        "tol": tol,
        "used_direct": bool(stats.get("used_direct", False)),
        "converged": bool(stats.get("converged", False)),
        "iterations": int(stats.get("iterations", 0)),
        "residual": float(stats.get("residual", 0.0)),
        "fallback_reason": stats.get("fallback_reason"),
        "sizes": [dofreal],
        "mxd": mxd,
    }

    return _finish_reduced(result, solution, power)


# ── driver ──────────────────────────────────────────────────────────────────


def assemble_em_e_fw_dd(
    mesh,
    freq: float,
    order: int = 2,
    *,
    power: float = 1.0,
    solve: bool = True,
    e_inc: Optional[Sequence[float]] = None,
    k_inc: Optional[Sequence[float]] = None,
    n_dd: int = 1,
    preconditioner: str = "dd_gs",
    solver: Optional[SolverOptions] = None,
    mxd: bool = False,
    robin_order: int = 1,
    robin_beta_scale: float = 1.0,
) -> EMESystem:
    """Assemble and solve the 3D curl-curl system via domain decomposition.

    Builds the reduced system exactly as :func:`assemble_em_e_fw` does
    (same bulk, radiation, Dirichlet and port assemblies), then solves it by
    partitioning the nonwave DOFs into *n_dd* subdomains and eliminating each
    subdomain's interior DOFs through its local Schur complement.  The coupled
    port+interface Schur system is solved directly (SuperLU) or iteratively
    (Jacobi / Gauss-Seidel via *preconditioner*, with direct fallback), and
    interior DOFs are back-substituted.

    With ``n_dd == 1`` this reduces to a solve of the same reduced system,
    matching :func:`assemble_em_e_fw` numerically.

    Parameters
    ----------
    preconditioner:
        Selects the DD solve strategy.  The default ``"dd_gs"`` and
        ``"dd_jacobi"`` use the Robin-TC preconditioned GMRES path: GMRES on
        the exact reduced operator, preconditioned by block-Gauss-Seidel or
        block-Jacobi sweeps over subdomain blocks regularised with the Robin
        term ``-T_ii = +j*k0 <pi_t, pi_t>`` (``alpha = -j*k0``).  ``"gs"`` /
        ``"jacobi"`` (and any other value) use the direct Schur-complement
        substructuring solve instead, with the named relaxation applied to the
        interface Schur system and a direct fallback.
    mxd:
        Use the mixed-precision direct solver (``+mxd``): factor each
        subdomain block in single precision with SuperLU and recover double
        precision by iterative refinement.  Faster and lower memory than the
        pure double-precision factorisation; accurate to the refinement
        tolerance.
    robin_order:
        Robin transmission-condition order.  ``1`` (default) is the first-order
        Robin TC ``alpha = -j*k0`` (Floch 2013 Eq. 7).  ``2`` adds the
        second-order surface curl-curl term ``beta <curl_t pi_t, curl_t pi_t>``
        with ``beta = -j * robin_beta_scale / k0`` (Rawat & Lee 2010).
    robin_beta_scale:
        Scale of the second-order Robin coefficient (only used when
        ``robin_order >= 2``).  Default 1.0 gives ``beta = -j/k0``.
    """
    # Build the reduced system using em_e_fw's assembly pipeline (no solve yet).
    result = assemble_em_e_fw(
        mesh, freq, order, power=power, solve=False,
        e_inc=e_inc, k_inc=k_inc,
    )

    if not solve:
        return result

    wpn = int(result.wave_ports_num)
    nnum = int(result.nonwave_ids.size)
    dofnum = result.dofnum

    # Incident-wave systems have no ports to reduce: solve the full global
    # system, applying the Dirichlet treatment that em_e_fw's incident path
    # uses.
    if wpn == 0:
        solution, result.solver_stats = _solve_incident(result, solver)
        result.Sol = solution
        return result

    # With a single subdomain, no interface problem remains: solve the same
    # reduced system that em_e_fw solves.
    if n_dd <= 1 or nnum == 0:
        solution, result.solver_stats = _solve_reduced(result, solver)
        return _finish_reduced(result, solution, power)

    _ensure_topology(mesh)

    # Partition tets into subdomains and classify the DOFs via the DD object.
    dd = DomainDecomposition(mesh, order, n_dd, dofnum,
                             k0=result.k0, kk=result.kk)
    tet_sub = dd.partition()
    is_interface, interior_per_sub, interface_per_sub = dd.classify()
    interface_dofs_all = np.flatnonzero(is_interface)
    subdomains = dd.build_subdomains()

    # Map global nonwave DOF -> reduced row index.
    nonwave_global = result.nonwave_ids
    global_to_reduced = np.full(dofnum, -1, dtype=np.int64)
    global_to_reduced[nonwave_global] = np.arange(wpn, wpn + nnum)

    # Free interface DOFs (interface AND nonwave => free unknowns).
    free_ifc = interface_dofs_all[
        np.isin(interface_dofs_all, nonwave_global)
    ]
    free_ifc_reduced = global_to_reduced[free_ifc]

    # Top block unknowns: ports (reduced rows 0..wpn-1) + free interface.
    top_idx = np.concatenate(
        [np.arange(wpn, dtype=np.int64), free_ifc_reduced]
    )

    # Free interior DOFs per subdomain (reduced row indices).
    interior_idx_per_sub: List[np.ndarray] = []
    for sid in range(n_dd):
        int_dofs = interior_per_sub[sid]
        free_int = int_dofs[np.isin(int_dofs, nonwave_global)]
        interior_idx_per_sub.append(global_to_reduced[free_int])

    # Preconditioned-Krylov path (block-Jacobi / block-Gauss-Seidel on
    # Robin-regularised subdomain blocks, solved with GMRES).
    if preconditioner in ("dd_jacobi", "dd_gs"):
        return dd.krylov_solve(
            result, interior_idx_per_sub, interface_dofs_all,
            global_to_reduced, tet_sub, preconditioner, solver, power,
            mxd=mxd, robin_order=robin_order,
            robin_beta_scale=robin_beta_scale,
        )

    # Default: direct Schur-complement substructuring (exact).
    solution = dd.schur_solve(
        result, top_idx, interior_idx_per_sub, preconditioner, mxd=mxd,
    )

    result.solver_stats = {
        "method": "dd_schur",
        "preconditioner": preconditioner,
        "n_dd": int(n_dd),
        "n_interface": int(free_ifc.size),
        "n_interior": int(nnum - free_ifc.size),
        "used_direct": True,
        "converged": True,
        "iterations": 0,
        "residual": 0.0,
        "fallback_reason": None,
        "sizes": [dofnum],
        "mxd": mxd,
    }

    return _finish_reduced(result, solution, power)
