"""p-multigrid preconditioner on the nested hierarchical finite-element bases.

ElectroSoft numbers the H(curl) and H1 bases hierarchically: the order ``p``
space contains every order ``p-1`` function, and the coarse functions keep the
leading global DOF numbers.  A coarse level is therefore just a *prefix* of the
fine unknown vector, its operator ``A_c = A[I, I]`` is the Galerkin coarse
operator of the injection transfer ``P = I``, and no mesh hierarchy or
prolongation matrix is needed.

Level orders
------------
* H(curl), ``kind="vector"``: ``[1]``, ``[2, 1]``, ``[3, 2, 1]``, ``[4, 3, 2, 1]``.
* H1, ``kind="scalar"``: ``[1]``, ``[2, 1]``, ``[3, 2, 1]``, ``[4]``.
* Mixed H(grad) x H(curl) (``em_av_fw``): the two chains are paired
  positionally, padding the shorter chain with its coarsest order, giving
  ``[(1, 1)]``, ``[(2, 2), (1, 1)]``, ``[(3, 3), (2, 2), (1, 1)]`` and
  ``[(4, 4), (4, 3), (4, 2), (4, 1)]``.

H(curl) order 4 is renumbered in this port so that order 3 nests as a prefix
of order 4 (columns 0-44 in 3D, 0-14 in 2D), enabling the full
``[4, 3, 2, 1]`` p-multigrid chain.  This differs from the reference C++
``Shape.cpp``, which renumbers order 4 independently and skips order 3;
C++ bitwise parity is therefore not preserved at order 4.  The scalar
order-4 basis is the cardinal Lagrange basis, not hierarchical, so it has no
p-levels at all and the solver degrades to Jacobi-preconditioned GMRES.

The V-cycle uses damped Jacobi smoothing and a direct sparse LU on the
coarsest level.  The Jacobi factor is capped per level at the reciprocal of
the estimated spectral radius of ``D^-1 A``; this keeps the default factor
stable for the stiffer order-4 block.  Iterative solves are opt-in (``+mg``);
the direct SuperLU path remains the default and is also the fallback whenever
the iterative solve breaks down or fails to converge.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .dof import scalar_dof_count, vector_dof_count

__all__ = [
    "IterationResult",
    "LinearSolver",
    "PMultigridPreconditioner",
    "SolverOptions",
    "default_level_orders",
    "direct_solve",
    "jacobi_preconditioner",
    "mixed_level_indices",
    "mixed_level_orders",
    "nested_level_indices",
    "solve_cg",
    "solve_gmres",
    "solve_linear_system",
]


# ── level construction ──────────────────────────────────────────────────────


def default_level_orders(order: int, kind: str = "vector") -> List[int]:
    """Reference-order levels of the nested p-hierarchy, finest first.

    ``kind`` is ``"vector"`` (H(curl)) or ``"scalar"`` (H1).
    """
    order = int(order)
    if kind == "vector":
        table = {1: [1], 2: [2, 1], 3: [3, 2, 1], 4: [4, 3, 2, 1]}
    elif kind == "scalar":
        table = {1: [1], 2: [2, 1], 3: [3, 2, 1], 4: [4]}
    else:
        raise ValueError(f"kind must be 'vector' or 'scalar'; got {kind!r}")
    return list(table.get(order, [order]))


def mixed_level_orders(order: int) -> List[Tuple[int, int]]:
    """Paired ``(scalar, vector)`` level orders, finest first.

    The mixed A-V space carries both an H(grad) block and an H(curl) block,
    so a coarse level pairs one scalar order with one vector order.  Pairing is
    positional along the two reference chains; when one chain is shorter it is
    padded with its own coarsest order.  This keeps the scalar block at order 4
    (its cardinal basis has no p-levels) while the vector block descends
    ``4 -> 3 -> 2 -> 1``: ``[(4, 4), (4, 3), (4, 2), (4, 1)]``.
    """
    scalar = default_level_orders(order, "scalar")
    vector = default_level_orders(order, "vector")
    if len(scalar) < len(vector):
        scalar = scalar + [scalar[-1]] * (len(vector) - len(scalar))
    elif len(vector) < len(scalar):
        vector = vector + [vector[-1]] * (len(scalar) - len(vector))
    return list(zip(scalar, vector))


def _dof_count(mesh, order: int, kind: str) -> int:
    if kind == "vector":
        return int(vector_dof_count(mesh, order))
    return int(scalar_dof_count(mesh, order))


def nested_level_indices(
    mesh,
    order: int,
    system_indices: np.ndarray,
    *,
    kind: str = "vector",
    port_count: int = 0,
    level_orders: Optional[Sequence[int]] = None,
) -> List[np.ndarray]:
    """Positions of every p-level in the reduced/global unknown vector.

    The unknown vector is assumed to be ``[port modal DOFs; system_indices]``:
    the first *port_count* entries are the transfinite-element modal
    amplitudes (kept at every level), and the remaining entries are the global
    DOF ids in *system_indices*, which must be strictly increasing so that the
    coarse entity set is a prefix of the fine one.

    Returns one position array per level, finest first.  The finest array is
    ``arange(port_count + len(system_indices))``.
    """
    indices = np.asarray(system_indices, dtype=np.int64).ravel()
    if indices.size > 1 and not np.all(np.diff(indices) > 0):
        raise ValueError("system_indices must be strictly increasing")
    port_count = int(port_count)
    if port_count < 0:
        raise ValueError("port_count must be non-negative")

    orders = (
        default_level_orders(order, kind)
        if level_orders is None
        else [int(o) for o in level_orders]
    )
    if not orders:
        raise ValueError("at least one level order is required")

    counts: List[int] = []
    for level_order in orders:
        count = _dof_count(mesh, level_order, kind)
        if counts and count >= counts[-1]:
            # Coarse levels must strictly shrink; drop duplicate/empty levels.
            continue
        counts.append(count)

    modal = np.arange(port_count, dtype=np.int64)
    positions: List[np.ndarray] = []
    for count in counts:
        interior = int(np.searchsorted(indices, count, side="left"))
        positions.append(np.concatenate([modal, port_count + np.arange(interior)]))

    expected = port_count + indices.size
    if positions and positions[0].size != expected:
        raise ValueError(
            "the finest level does not cover every unknown: got "
            f"{positions[0].size}, expected {expected}"
        )
    return positions


def mixed_level_indices(
    mesh,
    order: int,
    system_indices: np.ndarray,
    *,
    scalar_offset: int,
    port_count: int = 0,
    level_orders: Optional[Sequence[Tuple[int, int]]] = None,
) -> List[np.ndarray]:
    """Positions of every paired scalar/vector p-level in the unknown vector.

    The combined A-V numbering is ``[scalar DOFs; vector DOFs]``: global ids
    below *scalar_offset* belong to the H(grad) block, the rest to the H(curl)
    block.  As in :func:`nested_level_indices`, the unknown vector is
    ``[port modal DOFs; system_indices]``, with *system_indices* strictly
    increasing so each block's coarse set is a prefix of its fine set.

    Each level pairs one scalar order with one vector order
    (:func:`mixed_level_orders`) and keeps the system indices below the two
    corresponding block DOF counts; the port modal amplitudes are kept at
    every level.  Returns one position array per level, finest first.  The
    finest array is ``arange(port_count + len(system_indices))``.
    """
    indices = np.asarray(system_indices, dtype=np.int64).ravel()
    if indices.size > 1 and not np.all(np.diff(indices) > 0):
        raise ValueError("system_indices must be strictly increasing")
    scalar_offset = int(scalar_offset)
    if scalar_offset <= 0:
        raise ValueError("scalar_offset must be positive")
    port_count = int(port_count)
    if port_count < 0:
        raise ValueError("port_count must be non-negative")

    split = int(np.searchsorted(indices, scalar_offset, side="left"))
    scalar_ids = indices[:split]
    vector_ids = indices[split:] - scalar_offset

    if level_orders is None:
        pairs = mixed_level_orders(order)
    else:
        pairs = [(int(p_s), int(p_v)) for p_s, p_v in level_orders]
    if not pairs:
        raise ValueError("at least one level order pair is required")

    modal = np.arange(port_count, dtype=np.int64)
    positions: List[np.ndarray] = []
    for scalar_order, vector_order in pairs:
        scalar_count = int(scalar_dof_count(mesh, scalar_order))
        vector_count = int(vector_dof_count(mesh, vector_order))
        n_scalar = int(np.searchsorted(scalar_ids, scalar_count, side="left"))
        n_vector = int(np.searchsorted(vector_ids, vector_count, side="left"))
        level = np.concatenate(
            [
                modal,
                port_count + np.arange(n_scalar, dtype=np.int64),
                port_count + split + np.arange(n_vector, dtype=np.int64),
            ]
        )
        if positions and level.size >= positions[-1].size:
            # Coarse levels must strictly shrink; drop duplicate/empty levels.
            continue
        positions.append(level)

    expected = port_count + indices.size
    if positions and positions[0].size != expected:
        raise ValueError(
            "the finest level does not cover every unknown: got "
            f"{positions[0].size}, expected {expected}"
        )
    return positions


# ── solver configuration ────────────────────────────────────────────────────


@dataclass
class SolverOptions:
    """Settings shared by the direct and iterative solve paths."""

    method: str = "direct"          # "direct" | "gmres" | "cg"
    tol: float = 1e-8
    restart: int = 0                # 0 -> 30 (bounded by the system size)
    maxiter: int = 0                # 0 -> solver-specific default
    preconditioner: str = "none"    # "none" | "jacobi" | "mg"
    smoother: str = "jacobi"
    damping: float = 0.4
    pre_sweeps: int = 2
    post_sweeps: int = 2
    min_dof: int = 5000
    direct_fallback: bool = True
    mxd: bool = False               # single-precision factor + iterative refinement

    @classmethod
    def from_options(cls, options, *, spd: bool = False) -> "SolverOptions":
        """Map :class:`fe.core.options.Options` (``+mg``/``+gmres``) to settings."""
        mg = bool(getattr(options, "mg", False))
        iterative = mg or getattr(options, "solver", "direct") == "gmres"
        tol = float(getattr(options, "toll", 0.0) or 0.0)
        if tol <= 0.0:
            tol = 1e-8
        sweeps = int(getattr(options, "mg_sweeps", 2) or 2)
        return cls(
            method="direct" if not iterative else ("cg" if spd else "gmres"),
            tol=tol,
            restart=int(getattr(options, "gmres_restart", 0) or 0),
            maxiter=int(getattr(options, "niter", 0) or 0),
            preconditioner="mg" if mg else ("jacobi" if iterative else "none"),
            smoother=str(getattr(options, "mg_smoother", "jacobi")),
            damping=float(getattr(options, "mg_damping", 0.4)),
            pre_sweeps=sweeps,
            post_sweeps=sweeps,
            min_dof=int(getattr(options, "mg_min_dof", 5000)),
            direct_fallback=True,
            mxd=bool(getattr(options, "mxd", False)),
        )

    def direct(self) -> "SolverOptions":
        """A copy of these settings that takes the direct SuperLU path."""
        return replace(self, method="direct")


# ── preconditioners ─────────────────────────────────────────────────────────


def _safe_inverse_diagonal(diagonal: np.ndarray) -> np.ndarray:
    diagonal = np.asarray(diagonal)
    inverse = np.zeros_like(diagonal)
    scale = float(np.max(np.abs(diagonal))) if diagonal.size else 0.0
    if scale > 0.0:
        mask = np.abs(diagonal) > 1e-14 * scale
        inverse[mask] = 1.0 / diagonal[mask]
    return inverse


def _estimate_jacobi_radius(
    operator, inverse_diagonal: np.ndarray, iterations: int = 15
) -> float:
    """Estimate ``rho(D^-1 A)`` by power iteration.

    Damped Jacobi is stable only for factors below ``2/rho``; the multigrid
    constructor uses this estimate to cap the requested damping per level.
    The start vector is deterministic so repeated factorisations behave
    identically.
    """
    size = operator.shape[0]
    if size == 0:
        return 0.0
    rng = np.random.default_rng(0)
    x = rng.standard_normal(size)
    if np.iscomplexobj(operator.data):
        x = x + 1j * rng.standard_normal(size)
    norm = float(np.linalg.norm(x))
    if norm == 0.0:
        return 0.0
    x = x / norm
    radius = 0.0
    for _ in range(max(1, int(iterations))):
        y = inverse_diagonal * (operator @ x)
        radius = float(np.linalg.norm(y))
        if radius == 0.0:
            return 0.0
        x = y / radius
    return radius


def _chebyshev_steps(radius: float, count: int, min_factor: float = 1.0 / 3.0):
    """Step lengths of the Chebyshev semi-iteration smoother.

    The smoothing polynomial is chosen for the eigenvalue interval
    ``[min_factor * radius, radius]`` of ``D^-1 A``.  Its first step is
    ``1 / d`` with ``d`` the interval midpoint; each later step uses the
    Chebyshev recurrence ``rho_k = 1 / (d - c**2 * rho_{k-1} / 4)``.
    """
    count = max(0, int(count))
    radius = float(radius)
    if count == 0:
        return np.zeros(0, dtype=np.float64)
    if not np.isfinite(radius) or radius <= 0.0:
        return np.zeros(count, dtype=np.float64)
    low = float(min_factor) * radius
    if low <= 0.0 or low >= radius:
        return np.full(count, 1.0 / radius, dtype=np.float64)
    midpoint = 0.5 * (radius + low)
    half_width = 0.5 * (radius - low)
    steps = np.empty(count, dtype=np.float64)
    steps[0] = 1.0 / midpoint
    for k in range(1, count):
        steps[k] = 1.0 / (midpoint - half_width * half_width * steps[k - 1] / 4.0)
    return steps


def jacobi_preconditioner(matrix) -> spla.LinearOperator:
    """``M^{-1} b = b / diag(A)`` with a safe reciprocal of the diagonal."""
    matrix = sp.csr_matrix(matrix)
    inverse = _safe_inverse_diagonal(matrix.diagonal())
    size = matrix.shape[0]

    def matvec(vector):
        return inverse * vector

    return spla.LinearOperator((size, size), matvec=matvec, matmat=matvec,
                               dtype=inverse.dtype)


class PMultigridPreconditioner:
    """Symmetric p-multigrid V-cycle using injection transfer.

    A level is a position array into the finest unknown ordering.  Coarse
    operators are recursive principal submatrices,
    ``A_l = A_{l-1}[child][:, child]``: exactly ``P^T A P`` for the injection
    ``P``.  Smoothing is damped Jacobi (``smoother="jacobi"``), a Chebyshev
    semi-iteration whose eigenvalue interval is estimated from the same power
    iteration (``smoother="chebyshev"``), or symmetric Gauss-Seidel
    (``smoother="sgs"``: forward sweeps before the coarse correction, backward
    sweeps after it, so the V-cycle stays symmetric); *pre_sweeps* pre- and
    *post_sweeps* post-smoothing sweeps are applied, and the coarsest operator
    is factorised with SuperLU.

    For Jacobi, damping is capped at ``1/rho(D^-1 A_l)`` per level when
    *adaptive_damping* is set: the requested factor is stable for the
    low-order levels (``rho`` about 5 on WR90) but not for the hierarchical
    order-4 block (``rho`` about 9).  The Chebyshev smoother uses the
    ``[rho/3, rho]`` interval, which is stable by construction and damps the
    upper part of the spectrum more aggressively than a fixed Jacobi factor.
    """

    def __init__(
        self,
        matrix,
        level_indices: Sequence[np.ndarray],
        *,
        is_spd: bool = False,
        smoother: str = "jacobi",
        damping: float = 0.4,
        pre_sweeps: int = 2,
        post_sweeps: int = 2,
        coarse_solver: str = "lu",
        adaptive_damping: bool = True,
    ) -> None:
        smoother = str(smoother)
        if smoother not in ("jacobi", "chebyshev", "sgs"):
            raise NotImplementedError(
                "unsupported smoother "
                f"{smoother!r}; use 'jacobi', 'chebyshev' or 'sgs'"
            )
        if coarse_solver != "lu":
            raise NotImplementedError("only the direct coarse LU is implemented")

        matrix = sp.csr_matrix(matrix)
        if matrix.shape[0] != matrix.shape[1]:
            raise ValueError("the multigrid preconditioner needs a square matrix")
        size = matrix.shape[0]

        levels = [np.asarray(level, dtype=np.int64) for level in level_indices]
        if len(levels) < 2:
            raise ValueError("p-multigrid needs at least two levels")
        if not np.array_equal(levels[0], np.arange(size, dtype=np.int64)):
            raise ValueError("the finest level must index every unknown in order")

        self.size = int(size)
        self.dtype = np.result_type(matrix.dtype, np.float64)
        self.is_spd = bool(is_spd)
        if self.is_spd:
            # Equal pre/post smoothing keeps the V-cycle symmetric (CG-safe).
            pre_sweeps = post_sweeps = min(pre_sweeps, post_sweeps)
        self.damping = float(damping)
        self.smoother = smoother
        self.pre_sweeps = max(0, int(pre_sweeps))
        self.post_sweeps = max(0, int(post_sweeps))
        self.max_sweeps = max(self.pre_sweeps, self.post_sweeps)

        self.matrices: List[sp.csr_matrix] = [matrix]
        self.children: List[np.ndarray] = []
        self.inv_diag: List[np.ndarray] = []
        parent = levels[0]
        self.inv_diags = self.inv_diag  # alias kept for introspection
        for level in levels[1:]:
            positions = np.searchsorted(parent, level)
            if (
                positions.size
                and np.any(positions >= parent.size)
                or not np.array_equal(parent[positions], level)
            ):
                raise ValueError("level indices must be nested subsequences")
            self.children.append(positions)
            coarse = self.matrices[-1][positions][:, positions].tocsr()
            self.matrices.append(coarse)
            parent = level

        for operator in self.matrices:
            diagonal = operator.diagonal().astype(self.dtype, copy=False)
            self.inv_diag.append(_safe_inverse_diagonal(diagonal))
        self.nlevels = len(self.matrices)
        self.level_damping: List[float] = []
        self.level_steps: List[np.ndarray] = []
        for operator, inverse in zip(self.matrices, self.inv_diag):
            radius = 0.0
            if self.smoother == "chebyshev" or (
                self.smoother == "jacobi" and adaptive_damping
            ):
                radius = _estimate_jacobi_radius(operator, inverse)
            factor = self.damping
            if adaptive_damping and radius > 0.0:
                factor = min(factor, 1.0 / radius)
            self.level_damping.append(float(factor))
            if self.smoother == "chebyshev" and radius > 0.0:
                steps = _chebyshev_steps(radius, self.max_sweeps)
            elif self.smoother == "jacobi":
                steps = np.full(self.max_sweeps, float(factor), dtype=np.float64)
            else:
                # Symmetric Gauss-Seidel solves triangular systems instead; the
                # array only keeps the introspection interface uniform.
                steps = np.ones(self.max_sweeps, dtype=np.float64)
            self.level_steps.append(steps)
        self.lower_systems: List[sp.csc_matrix] = []
        self.upper_systems: List[sp.csc_matrix] = []
        if self.smoother == "sgs":
            for operator in self.matrices:
                self.lower_systems.append(
                    sp.tril(operator, k=0, format="csc").tocsc()
                )
                self.upper_systems.append(
                    sp.triu(operator, k=0, format="csc").tocsc()
                )
        self.coarse_lu = spla.splu(self.matrices[-1].tocsc())

    # -- linear operator interface ------------------------------------------
    def apply(self, rhs, x0=None):
        """Apply one V-cycle to *rhs* (1-D or ``(n, k)``)."""
        rhs = np.asarray(rhs)
        was_1d = rhs.ndim == 1
        b = rhs[:, None] if was_1d else rhs
        if b.shape[0] != self.size:
            raise ValueError(f"expected {self.size} rows; got {b.shape[0]}")
        dtype = np.result_type(b.dtype, self.dtype)
        if x0 is None:
            x = np.zeros(b.shape, dtype=dtype)
        else:
            x = np.array(x0, dtype=dtype, copy=True)
            if x.ndim == 1 and b.ndim == 2:
                x = x[:, None]
        self._vcycle(0, b.astype(dtype, copy=False), x)
        return x[:, 0] if was_1d else x

    def aslinearoperator(self) -> spla.LinearOperator:
        return spla.LinearOperator(
            (self.size, self.size),
            matvec=self.apply,
            matmat=self.apply,
            dtype=self.dtype,
        )

    # -- cycle ---------------------------------------------------------------
    def _vcycle(self, level: int, b: np.ndarray, x: np.ndarray) -> None:
        operator = self.matrices[level]
        if level == self.nlevels - 1:
            x[...] += self.coarse_lu.solve(b)
            return

        if self.smoother == "sgs":
            lower = self.lower_systems[level]
            upper = self.upper_systems[level]
            for _ in range(self.pre_sweeps):
                residual = b - operator @ x
                x[...] += spla.spsolve_triangular(lower, residual, lower=True)
            residual = b - operator @ x
            children = self.children[level]
            error = np.zeros((children.size, b.shape[1]), dtype=x.dtype)
            self._vcycle(level + 1, residual[children, :], error)
            x[children, :] += error
            for _ in range(self.post_sweeps):
                residual = b - operator @ x
                x[...] += spla.spsolve_triangular(upper, residual, lower=False)
            return

        inverse = self.inv_diag[level][:, None]
        steps = self.level_steps[level]
        for factor in steps[: self.pre_sweeps]:
            x[...] += factor * inverse * (b - operator @ x)

        residual = b - operator @ x
        children = self.children[level]
        error = np.zeros((children.size, b.shape[1]), dtype=x.dtype)
        self._vcycle(level + 1, residual[children, :], error)
        x[children, :] += error

        for factor in steps[: self.post_sweeps]:
            x[...] += factor * inverse * (b - operator @ x)


# ── direct and Krylov solves ────────────────────────────────────────────────


#: Mixed precision (``+mxd``): number of iterative-refinement sweeps.
_MXD_REFINE = 5
#: Stop refining once the relative residual is below this tolerance.
_MXD_REFINE_TOL = 1e-10


def mixed_precision_solve(
    lu_sp,
    matrix: sp.spmatrix,
    rhs: np.ndarray,
    *,
    refine: int = _MXD_REFINE,
    tol: float = _MXD_REFINE_TOL,
) -> np.ndarray:
    """Solve ``matrix @ x = rhs`` with a single-precision LU plus refinement.

    *lu_sp* factors ``matrix.astype(complex64)``.  The first solve runs in
    single precision; each sweep computes the double-precision residual
    ``rhs - matrix @ x``, solves the correction in single precision with the
    cached LU, and accumulates in double precision.  *rhs* may hold one or
    several right-hand sides.
    """
    rhs = np.asarray(rhs, dtype=np.complex128)
    if rhs.ndim == 1:
        rhs = rhs[:, None]
        one_rhs = True
    else:
        one_rhs = False
    x = lu_sp.solve(np.asarray(rhs, dtype=np.complex64)).astype(np.complex128)
    scale = float(np.linalg.norm(rhs))
    for _ in range(refine):
        residual = rhs - matrix @ x
        if float(np.linalg.norm(residual)) <= tol * max(scale, 1e-300):
            break
        correction = lu_sp.solve(
            np.asarray(residual, dtype=np.complex64)
        ).astype(np.complex128)
        x = x + correction
    return x[:, 0] if one_rhs else x


def direct_solve(matrix, rhs, *, mxd: bool = False) -> np.ndarray:
    """SuperLU factorisation and solve (the default path)."""
    matrix = sp.csc_matrix(matrix)
    if mxd and np.issubdtype(matrix.dtype, np.complexfloating):
        lu = spla.splu(matrix.astype(np.complex64))
        return mixed_precision_solve(lu, matrix, rhs)
    lu = spla.splu(matrix)
    return lu.solve(np.asarray(rhs))


@dataclass
class IterationResult:
    """Outcome of a Krylov solve (one call per right-hand-side column)."""

    solution: np.ndarray
    method: str
    iterations: int
    residual: float
    converged: bool


def _as_preconditioner(preconditioner):
    if preconditioner is None:
        return None
    if isinstance(preconditioner, PMultigridPreconditioner):
        return preconditioner.aslinearoperator()
    return preconditioner


class _CountingOperator(spla.LinearOperator):
    """Wrap a linear operator, counting ``_matvec`` calls.

    SciPy >= 1.18 stalls GMRES/CG convergence when a ``callback`` is supplied
    alongside a preconditioner, so iterations are counted by wrapping the
    operator applied once per Krylov iteration instead.  For a right-preconditioned
    GMRES each iteration applies the preconditioner once; for an unpreconditioned
    solve it applies the matrix once, so the call count is the iteration count.
    """

    def __init__(self, op: spla.LinearOperator) -> None:
        self.op = op
        self.calls = 0
        super().__init__(op.dtype, op.shape)

    def _matvec(self, x):
        self.calls += 1
        return self.op @ x

    def _rmatvec(self, x):
        return self.op.rmatvec(x)


def _gmres_call(matrix, rhs, inverse, tol, restart, maxiter):
    kwargs = dict(atol=0.0, restart=restart, maxiter=maxiter, M=inverse)
    try:
        return spla.gmres(matrix, rhs, rtol=tol, **kwargs)
    except TypeError:  # older SciPy: no ``rtol``
        try:
            return spla.gmres(matrix, rhs, **kwargs)
        except TypeError:
            return spla.gmres(matrix, rhs, tol=tol, **kwargs)


def _cg_call(matrix, rhs, inverse, tol, maxiter):
    kwargs = dict(atol=0.0, maxiter=maxiter, M=inverse)
    try:
        return spla.cg(matrix, rhs, rtol=tol, **kwargs)
    except TypeError:
        return spla.cg(matrix, rhs, tol=tol, **kwargs)


def _solve_krylov(matrix, rhs, inverse, *, method, tol, restart, maxiter):
    rhs = np.asarray(rhs)
    was_1d = rhs.ndim == 1
    columns = rhs[:, None] if was_1d else rhs
    size, count = columns.shape
    solution = np.zeros(
        columns.shape,
        dtype=np.result_type(columns.dtype, matrix.dtype, np.float64),
    )
    iterations = 0
    residual = 0.0
    converged = True

    # Iteration counting is done by wrapping the operator applied once per
    # Krylov iteration (the preconditioner when present, else the matrix), since
    # SciPy's callback stalls convergence when a preconditioner is present.
    if inverse is not None:
        counter_op = _CountingOperator(inverse)
        solve_matrix, solve_inverse = matrix, counter_op
    else:
        counter_op = _CountingOperator(sp.csr_matrix(matrix))
        solve_matrix, solve_inverse = counter_op, None

    for column in range(count):
        b = columns[:, column]
        norm_b = float(np.linalg.norm(b))
        if norm_b == 0.0:
            continue
        if method == "gmres":
            cycles = int(restart)
            if cycles <= 0:
                cycles = min(30, size)
            cycles = max(1, min(cycles, size))
            limit = int(maxiter)
            if limit <= 0:
                limit = max(300, 20 * cycles)
            vector, info = _gmres_call(
                solve_matrix, b, solve_inverse, tol, cycles, limit
            )
        else:
            limit = int(maxiter)
            if limit <= 0:
                limit = max(1000, 2 * size)
            vector, info = _cg_call(solve_matrix, b, solve_inverse, tol, limit)

        iterations = max(iterations, counter_op.calls)
        if not np.all(np.isfinite(vector)):
            converged = False
            residual = float("inf")
            solution[:, column] = vector
            continue
        column_residual = float(np.linalg.norm(b - matrix @ vector) / norm_b)
        residual = max(residual, column_residual)
        if info != 0 or column_residual > max(10.0 * tol, 1e-12):
            converged = False
        solution[:, column] = vector

    if was_1d:
        solution = solution[:, 0]
    return IterationResult(solution, method, iterations, residual, converged)


def solve_gmres(
    matrix, rhs, preconditioner=None, *, tol: float = 1e-8,
    restart: int = 0, maxiter: int = 0,
) -> IterationResult:
    """Right-preconditioned GMRES, one SciPy call per right-hand side."""
    return _solve_krylov(
        matrix, rhs, _as_preconditioner(preconditioner),
        method="gmres", tol=float(tol), restart=int(restart), maxiter=int(maxiter),
    )


def solve_cg(
    matrix, rhs, preconditioner=None, *, tol: float = 1e-8, maxiter: int = 0,
) -> IterationResult:
    """Preconditioned CG, one SciPy call per right-hand side."""
    return _solve_krylov(
        matrix, rhs, _as_preconditioner(preconditioner),
        method="cg", tol=float(tol), restart=0, maxiter=int(maxiter),
    )


# ── orchestrator ────────────────────────────────────────────────────────────


def solve_linear_system(
    matrix,
    rhs,
    *,
    levels: Optional[Sequence[np.ndarray]] = None,
    is_spd: bool = False,
    opts: Optional[SolverOptions] = None,
    preconditioner: Optional[spla.LinearOperator] = None,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Solve ``matrix @ x = rhs`` with the configured direct/iterative policy.

    Returns the solution and a statistics dictionary.  The direct SuperLU path
    is used when *opts* is ``None``, when ``opts.method == "direct"``, below
    ``opts.min_dof``, and as a fallback when the iterative solve fails.

    When *preconditioner* is supplied it is used verbatim as the Krylov
    preconditioner (right-preconditioned), bypassing the built-in Jacobi /
    p-multigrid construction.  *levels* is then only reported in the statistics
    and *opts.preconditioner* names the method.
    """
    started = time.perf_counter()
    matrix = sp.csr_matrix(matrix)
    rhs = np.asarray(rhs)
    size = int(matrix.shape[0])

    def direct(reason: Optional[str] = None):
        mxd = bool(opts is not None and getattr(opts, "mxd", False))
        return direct_solve(matrix, rhs, mxd=mxd), {
            "method": "direct",
            "preconditioner": "none",
            "iterations": 0,
            "residual": 0.0,
            "converged": True,
            "used_direct": True,
            "fallback_reason": reason,
            "seconds": time.perf_counter() - started,
            "levels": [],
            "sizes": [size],
            "mxd": mxd,
        }

    if opts is None or opts.method == "direct":
        return direct()
    if size < opts.min_dof:
        return direct("below_min_dof")

    level_sizes = (
        [int(np.asarray(level).size) for level in levels] if levels is not None else []
    )
    preconditioner_name = opts.preconditioner
    inverse = preconditioner
    fallback_note = None
    if inverse is None:
        try:
            if preconditioner_name == "mg":
                if levels is None or len(levels) < 2:
                    preconditioner_name = "jacobi"
                else:
                    cycle = PMultigridPreconditioner(
                        matrix,
                        levels,
                        is_spd=is_spd,
                        smoother=opts.smoother,
                        damping=opts.damping,
                        pre_sweeps=opts.pre_sweeps,
                        post_sweeps=opts.post_sweeps,
                    )
                    inverse = cycle.aslinearoperator()
            if preconditioner_name == "jacobi":
                inverse = jacobi_preconditioner(matrix)
        except Exception as exc:  # singular coarse block, bad smoother, ...
            fallback_note = f"preconditioner failed ({type(exc).__name__}: {exc})"
            preconditioner_name = "jacobi"
            try:
                inverse = jacobi_preconditioner(matrix)
            except Exception:
                inverse = None
                preconditioner_name = "none"

    method = opts.method
    if method == "cg" and not is_spd:
        method = "gmres"

    try:
        if method == "cg":
            iteration = solve_cg(
                matrix, rhs, inverse, tol=opts.tol, maxiter=opts.maxiter
            )
        else:
            iteration = solve_gmres(
                matrix, rhs, inverse, tol=opts.tol, restart=opts.restart,
                maxiter=opts.maxiter,
            )
    except Exception as exc:
        if opts.direct_fallback:
            return direct(f"{method} raised {type(exc).__name__}: {exc}")
        raise

    if not iteration.converged and opts.direct_fallback:
        return direct("iterative solver did not converge")

    stats = {
        "method": method,
        "preconditioner": preconditioner_name,
        "iterations": int(iteration.iterations),
        "residual": float(iteration.residual),
        "converged": bool(iteration.converged),
        "used_direct": False,
        "fallback_reason": fallback_note,
        "seconds": time.perf_counter() - started,
        "levels": level_sizes,
        "sizes": level_sizes or [size],
    }
    return iteration.solution, stats


class LinearSolver:
    """Solve ``matrix @ x = rhs`` under a single, reusable policy.

    Bundles :class:`SolverOptions`, the assembled matrix, and an optional
    preconditioner / level set so callers do not thread ``opts`` through every
    helper.  Delegates to :func:`solve_linear_system` (direct SuperLU, GMRES, or
    CG, optionally p-multigrid preconditioned).

    Example::

        solver = LinearSolver(A, opts=SolverOptions.from_options(options),
                              levels=levels, is_spd=False)
        x = solver.solve(b)
        solver.last_stats  # dict from the last solve
    """

    def __init__(
        self,
        matrix,
        *,
        opts: Optional[SolverOptions] = None,
        levels: Optional[Sequence[np.ndarray]] = None,
        is_spd: bool = False,
        preconditioner: Optional[spla.LinearOperator] = None,
    ) -> None:
        self.matrix = sp.csr_matrix(matrix)
        self.opts = opts if opts is not None else SolverOptions()
        self.levels = levels
        self.is_spd = bool(is_spd)
        self.preconditioner = preconditioner
        self.last_stats: Optional[Dict[str, object]] = None

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """Solve ``matrix @ x = rhs`` and return the solution vector."""
        solution, _stats = self.solve_with_stats(rhs)
        return solution

    def solve_with_stats(
        self, rhs: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """Solve ``matrix @ x = rhs`` and return ``(solution, stats)``."""
        solution, stats = solve_linear_system(
            self.matrix,
            rhs,
            levels=self.levels,
            is_spd=self.is_spd,
            opts=self.opts,
            preconditioner=self.preconditioner,
        )
        self.last_stats = stats
        return solution, stats

    def direct(self) -> "LinearSolver":
        """A copy of this solver that takes the direct SuperLU path."""
        return LinearSolver(
            self.matrix,
            opts=self.opts.direct(),
            levels=self.levels,
            is_spd=self.is_spd,
            preconditioner=self.preconditioner,
        )

    def with_options(self, opts: SolverOptions) -> "LinearSolver":
        """A copy of this solver with different :class:`SolverOptions`."""
        return LinearSolver(
            self.matrix,
            opts=opts,
            levels=self.levels,
            is_spd=self.is_spd,
            preconditioner=self.preconditioner,
        )
