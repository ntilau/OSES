"""Mixed H(div) x H(grad) Poisson on triangular and tetrahedral meshes.

This module assembles the two lowest stable Raviart-Thomas pairs for the mixed
Poisson problem:

    u = grad p,
    (u, v) + (p, div v) = 0        for every v with v.n = 0 on the boundary,
    (div u, q)          = (f, q)   for every scalar q,

with the normal flux ``u.n`` prescribed on every boundary edge (2D) or face
(3D):

    * order 1: RT0 x P0 -- ``u`` in the lowest-order Raviart-Thomas space, ``p``
      piecewise constant with one unknown per element.
    * order 2: RT1 x P1 -- ``u`` in the next Raviart-Thomas space, ``p``
      continuous and piecewise linear at the nodes.

The global system is the symmetric saddle point

    [ M   B^T ] [u]   [ 0 ]
    [ B    0  ] [p] = [ f ]

where ``M`` is the H(div) mass, ``B`` the divergence coupling, and the constant
pressure mode is pinned by default (all boundary fluxes are prescribed, so
``p`` is determined only up to an additive constant).

RT0 × P0 is the lowest-order member of the stable Raviart-Thomas family.
RT1 × P1 is stable as well, since ``div RT1 = P1`` elementwise; pairing RT0
with P1 (:func:`fe.core.element_matrix.div_hdiv`) is *not* LBB-stable because
``div RT0`` is only elementwise constant.

This is a general numerical utility.  It is not wired into the ``.poly`` CLI
yet: the reference formulations have no mixed H(div) driver, and a CLI
formulation still needs a source/boundary data model and vector post-processing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Union

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..dof import hdiv_dof_count, hdiv_dof_map, scalar_dof_count, scalar_dof_map
from ..element_matrix import div_hdiv, div_hdiv_p0, mass_hdiv
from ..multigrid import PMultigridPreconditioner, SolverOptions, solve_linear_system
from ..quadrature import quadrature_2d, quadrature_3d
from ..shape_hdiv import _VERTICES_2D, _VERTICES_3D
from ..shape_hdiv import shape_hdiv_2d, shape_hdiv_3d

__all__ = [
    "MixedPoissonSystem",
    "assemble_mixed_poisson",
    "hdiv_boundary_dofs",
    "uniform_flux_dofs",
]

#: Source term: a constant, one value per element, or ``f(x)`` evaluated at
#: quadrature points of shape ``(n, dim)``.
Source = Union[float, np.ndarray, Callable[[np.ndarray], np.ndarray]]
#: Boundary normal-flux data: a constant, a value per boundary DOF, or a full
#: ``(n_hdiv,)`` vector (interior entries are ignored).
Flux = Union[None, float, np.ndarray]


@dataclass
class MixedPoissonSystem:
    """Everything the mixed-Poisson assembler produced.

    ``boundary`` and ``free`` are the global H(div) DOF ids that were
    prescribed and left free.  ``mass`` and ``divergence`` are the full-size
    global blocks; ``matrix`` and ``rhs`` are the *reduced* saddle point
    system after eliminating the prescribed flux DOFs (and, when
    ``pin_pressure`` was set, pinning the first pressure unknown to zero).
    ``u`` is the full ``(n_hdiv,)`` flux vector and ``p`` the
    ``(n_pressure,)`` pressure vector -- piecewise constant per cell for
    order 1, nodal P1 for order 2; both are ``None`` when ``solve=False``.
    ``n_pressure`` is the number of pressure unknowns (``n_cells`` for order
    1, ``n_nodes`` for order 2).
    """

    mesh: object
    order: int
    n_hdiv: int
    n_cells: int
    n_pressure: int
    boundary: np.ndarray
    free: np.ndarray
    mass: sp.csr_matrix
    divergence: sp.csr_matrix
    source: np.ndarray
    flux: np.ndarray
    matrix: Optional[sp.csr_matrix] = None
    rhs: Optional[np.ndarray] = None
    u: Optional[np.ndarray] = None
    p: Optional[np.ndarray] = None
    solver_stats: Optional[Dict[str, object]] = None


def _dimension(mesh) -> int:
    """Return 3 for a tetrahedral mesh, 2 otherwise."""
    return 3 if getattr(mesh, "dim", 2) == 3 else 2


def hdiv_boundary_dofs(mesh) -> np.ndarray:
    """Return the RT0 DOF ids on the boundary, in ascending order.

    An entity is a boundary entity when exactly one element references it in
    the connectivity table (``face_edges`` in 2D, ``tet_faces`` in 3D), which
    is independent of the mesh's boundary labels.  The connectivity is built
    if it is missing.
    """
    if _dimension(mesh) == 3:
        local = getattr(mesh, "tet_faces", None)
        if local is None:
            mesh.build_tet_connectivity()
            local = mesh.tet_faces
        count = int(mesh.n_faces)
    else:
        local = getattr(mesh, "face_edges", None)
        if local is None:
            mesh.build_2d_edge_connectivity()
            local = mesh.face_edges
        count = int(mesh.n_edges)
    used = np.bincount(np.asarray(local, dtype=np.int64).ravel(), minlength=count)
    return np.flatnonzero(used == 1).astype(np.int64)


def _outward_entity(mesh, entity: int):
    """Return ``(outward_normal, measure, global_flux)`` for a boundary entity.

    *entity* is a boundary edge (2D) or boundary face (3D) whose global
    H(div) DOF id is the entity itself (RT0).  The outward normal is computed
    geometrically: the adjacent element lies on the negative side, so the
    normal points away from the element's opposite vertex.  ``global_flux`` is
    the normal flux of the unit global RT0 basis through the entity, which is
    ``+1`` or ``-1``.
    """
    dim = _dimension(mesh)
    nodes = np.asarray(mesh.nodes, dtype=float)[:, :dim]
    if dim == 2:
        if getattr(mesh, "face_edges", None) is None:
            mesh.build_2d_edge_connectivity()
        faces = np.argwhere(np.asarray(mesh.face_edges) == entity)
        if faces.shape[0] != 1:
            raise ValueError(
                f"boundary edge {entity} is referenced by {faces.shape[0]} triangles"
            )
        cell = int(faces[0, 0])
        a, b = (int(v) for v in mesh.edges[entity])
        pa, pb = nodes[a], nodes[b]
        third = next(int(v) for v in mesh.faces[cell] if int(v) not in (a, b))
        tangent = pb - pa
        measure = float(np.linalg.norm(tangent))
        normal = np.array([tangent[1], -tangent[0]]) / measure
        if np.dot(normal, 0.5 * (pa + pb) - nodes[third]) < 0.0:
            normal = -normal
        vertices = _VERTICES_2D
    else:
        if getattr(mesh, "face_adj_tet", None) is None:
            mesh.build_face_adjacency()
        adjacent = np.asarray(mesh.face_adj_tet[entity], dtype=np.int64)
        if adjacent.size == 0:
            raise ValueError(f"boundary face {entity} has no adjacent tetrahedron")
        cell = int(adjacent[0])
        face_nodes = [int(v) for v in mesh.faces[entity]]
        p0, p1, p2 = (nodes[v] for v in face_nodes)
        raw = np.cross(p1 - p0, p2 - p0)
        area = 0.5 * float(np.linalg.norm(raw))
        normal = raw / (2.0 * area)
        opposite = next(
            int(v) for v in mesh.tetras[cell] if int(v) not in face_nodes
        )
        centroid = (p0 + p1 + p2) / 3.0
        if np.dot(normal, centroid - nodes[opposite]) < 0.0:
            normal = -normal
        measure = area
        vertices = _VERTICES_3D

    dof = hdiv_dof_map(mesh, 1, cell)
    ids = np.asarray(dof.ids, dtype=np.int64)
    matches = np.flatnonzero(ids == entity)
    if matches.size != 1:
        raise ValueError(
            f"entity {entity} is not a local entity of cell {cell}"
        )
    local = int(matches[0])
    sign = float(np.asarray(dof.signs)[local])

    geo = nodes[np.asarray(mesh.faces[cell] if dim == 2 else mesh.tetras[cell])]
    reference = np.mean(
        np.delete(vertices, local, axis=0), axis=0
    )
    if dim == 2:
        basis = shape_hdiv_2d(1, reference[None, :], geo)
    else:
        basis = shape_hdiv_3d(1, reference[None, :], geo)
    local_basis = basis.N[0, local]
    # The global RT0 basis has unit flux along its fixed global normal.  Its
    # outward flux is therefore +-1; the coefficient that prescribes a given
    # outward flux density is the value divided by this sign.
    global_flux = sign * float(np.dot(local_basis, normal)) * measure
    if not np.isclose(abs(global_flux), 1.0, rtol=0.0, atol=1e-8):
        raise RuntimeError(
            "RT0 boundary basis does not have unit normal flux "
            f"(entity {entity}, flux {global_flux!r})"
        )
    return normal, measure, global_flux


def uniform_flux_dofs(
    mesh,
    flux_by_label,
    order: int = 1,
) -> np.ndarray:
    """Return the boundary DOF values for uniform flux vectors on labelled boundaries.

    Parameters
    ----------
    mesh : Mesh2D | Mesh3D
        Mesh whose boundary labels are used.
    flux_by_label : mapping
        ``{label: (ux, uy[, uz])}``: the flux density vector prescribed on
        every boundary edge/face with that label.  Boundary entities whose
        label is absent get zero flux.  A 2D mesh needs two components, a 3D
        mesh three.
    order : int
        ``1`` for RT0 (one normal-flux DOF per boundary entity) or ``2`` for
        RT1 (the zeroth and linear normal-flux moments of every boundary edge
        in 2D, or of every boundary face in 3D).

    Returns
    -------
    ndarray, shape ``(n_hdiv,)``
        Values of the H(div) DOFs suitable for the ``flux`` argument of
        :func:`assemble_mixed_poisson`.  These are integral fluxes (density
        times edge length / face area), not point samples, so a uniform
        density ``u0`` contributes ``u0 . n * measure``.  For RT1 the linear
        moments carry one third of that measure on a face (the barycentric
        coordinates average to one third); in 2D the linear edge weight is
        mean zero, so a uniform density contributes only the zeroth moment.

    Notes
    -----
    The outward density is ``u0 . n_out`` with ``n_out`` the geometric outward
    normal of the adjacent element.  Global RT1 moments are taken along the
    sorted-vertex normal, so each moment is multiplied by the outward flux of
    the unit global basis (``+1`` or ``-1``).
    """
    order = int(order)
    if order not in (1, 2):
        raise ValueError(
            "only RT0 (order 1) and RT1 (order 2) are implemented; "
            f"got order {order}"
        )
    dim = _dimension(mesh)
    count = int(hdiv_dof_count(mesh, order))
    values = np.zeros(count, dtype=float)
    if not flux_by_label:
        return values

    if dim == 2:
        labels = np.asarray(getattr(mesh, "edge_labels", []), dtype=np.int64)
        limit = int(getattr(mesh, "n_boundary_edges", labels.size))
    else:
        labels = np.asarray(getattr(mesh, "face_labels", []), dtype=np.int64)
        limit = int(mesh.n_faces)

    moment_count = 2 if dim == 2 else 3
    # Integral of the linear moment weight over the entity: the barycentric
    # coordinates average to one third on a triangle; in 2D the linear edge
    # weight 2s/L - 1 averages to zero, so uniform flux has no linear moment.
    moment_weights = (1.0, 0.0) if dim == 2 else (1.0, 1.0 / 3.0, 1.0 / 3.0)

    for label, vector in flux_by_label.items():
        direction = np.asarray(vector, dtype=float).ravel()
        if direction.size != dim:
            raise ValueError(
                f"boundary label {label!r} needs a {dim}-component flux "
                f"vector; got {direction.size}"
            )
        entities = np.flatnonzero(labels[:limit] == int(label)).astype(np.int64)
        if entities.size == 0:
            raise ValueError(
                f"no boundary entity carries label {label!r}"
            )
        for entity in entities:
            normal, measure, global_flux = _outward_entity(mesh, int(entity))
            density = float(np.dot(direction, normal))
            if order == 1:
                values[int(entity)] = density * measure / global_flux
            else:
                base = moment_count * int(entity)
                for m in range(moment_count):
                    values[base + m] = (
                        global_flux * density * measure * moment_weights[m]
                    )
    return values


def _geometry(mesh):
    """Return ``(geo, det, volumes)`` for every element.

    ``geo`` is ``(n_cells, 4, 3)`` or ``(n_cells, 3, 2)``.  ``det`` is the
    absolute reference Jacobian determinant (twice the area in 2D, six times
    the volume in 3D), so ``det * quadrature_weights`` integrates over the
    physical element.
    """
    dim = _dimension(mesh)
    nodes = np.asarray(mesh.nodes, dtype=float)[:, :dim]
    cells = mesh.tetras if dim == 3 else mesh.faces
    geo = nodes[np.asarray(cells, dtype=np.int64)]
    if dim == 3:
        edge_a = geo[:, 1] - geo[:, 0]
        edge_b = geo[:, 2] - geo[:, 0]
        edge_c = geo[:, 3] - geo[:, 0]
        det = np.abs(np.einsum("ij,ij->i", edge_a, np.cross(edge_b, edge_c)))
        volumes = det / 6.0
    else:
        edge_a = geo[:, 1] - geo[:, 0]
        edge_b = geo[:, 2] - geo[:, 0]
        det = np.abs(
            edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0]
        )
        volumes = det / 2.0
    return geo, det, volumes


def _source_terms(source: Source, geo: np.ndarray, det: np.ndarray,
                  volumes: np.ndarray, dim: int) -> np.ndarray:
    """Return ``(f, q_e) = int_K f dx`` for every element."""
    n_cells = det.shape[0]
    if callable(source):
        if dim == 3:
            points, weights = quadrature_3d(2)
        else:
            points, weights = quadrature_2d(2)
        lam = np.column_stack([1.0 - points.sum(axis=1), points])
        # Physical quadrature points, (n_cells, nq, dim).
        at = np.einsum("qa,ead->eqd", lam, geo)
        values = np.asarray(source(at.reshape(-1, dim)), dtype=float)
        if values.size == 1 and n_cells * points.shape[0] > 1:
            values = np.full(n_cells * points.shape[0], float(values.flat[0]))
        if values.size != n_cells * points.shape[0]:
            raise ValueError(
                "source callable must return one value per point; expected "
                f"{n_cells * points.shape[0]}, got {values.size}"
            )
        values = values.reshape(n_cells, points.shape[0])
        return det * (values @ weights)

    values = np.asarray(source, dtype=float)
    if values.ndim == 0:
        return float(values) * volumes
    if values.shape != (n_cells,):
        raise ValueError(
            f"source must be a scalar, a ({n_cells},) array, or a callable; "
            f"got shape {values.shape}"
        )
    return values * volumes


def _boundary_flux(flux: Flux, n_hdiv: int, boundary: np.ndarray) -> np.ndarray:
    """Return the full ``(n_hdiv,)`` vector of prescribed flux DOFs."""
    prescribed = np.zeros(n_hdiv)
    if flux is None:
        return prescribed
    values = np.asarray(flux, dtype=float)
    if values.ndim == 0:
        prescribed[boundary] = float(values)
        return prescribed
    if values.shape == (n_hdiv,):
        prescribed = values.astype(float, copy=True)
    elif values.shape == boundary.shape:
        prescribed[boundary] = values
    else:
        raise ValueError(
            "flux must be None, a scalar, a full (n_hdiv,) vector, or one "
            f"value per boundary DOF ({boundary.size},); got shape "
            f"{values.shape}"
        )
    if not np.all(np.isfinite(prescribed[boundary])):
        raise ValueError("prescribed boundary flux values must be finite")
    return prescribed


def _mixed_p_levels(
    mesh,
    order: int,
    free: np.ndarray,
    boundary: np.ndarray,
    n_free: int,
    n_pressure: int,
) -> Optional[List[np.ndarray]]:
    """Return p-level index arrays for the reduced saddle-point unknown.

    The reduced unknown is ordered ``[u_free; p]``.  RT0 x P0 (order 1) has no
    hierarchy, so ``None`` is returned and the solve degrades to the direct /
    Jacobi path.  RT1 x P1 (order 2) coarsens the H(div) flux unknowns from RT1
    to its RT0 subset -- the zeroth moment of every interior entity -- while the
    pressure unknowns are kept at the fine level only (P1 has no coarser nested
    space, and coarsening pressure with an RT0 flux subset is singular because
    RT0 x P1 is not LBB stable).  The coarse level is therefore the flux mass
    block on the RT0 subset of the free flux unknowns, which is symmetric
    positive definite.
    """
    order = int(order)
    if order == 1:
        return None
    dim = _dimension(mesh)
    n_entities = int(mesh.n_faces) if dim == 3 else int(mesh.n_edges)
    stride = 3 if dim == 3 else 2  # RT1 moments per entity; RT0 is the zeroth.
    rt0_global = np.array([stride * i for i in range(n_entities)], dtype=np.int64)
    boundary_set = set(int(g) for g in np.asarray(boundary, dtype=np.int64).ravel())
    coarse_global = np.array(
        [int(g) for g in rt0_global if int(g) not in boundary_set], dtype=np.int64
    )
    if coarse_global.size == 0:
        return None
    free = np.asarray(free, dtype=np.int64)
    coarse_u_positions = np.searchsorted(free, coarse_global)
    size = int(n_free) + int(n_pressure)
    level1 = coarse_u_positions
    if level1.size >= size:
        return None
    level0 = np.arange(size, dtype=np.int64)
    return [level0, level1]


class _SaddlePreconditioner(spla.LinearOperator):
    """Block lower-triangular preconditioner for the reduced saddle system.

    The reduced unknown is ordered ``[u_free; p]`` and the matrix is

        [ M   B^T ] [u]   [r_u]
        [ B    0  ] [p] = [r_p]

    with the first pressure row pinned to the identity.  A plain p-multigrid
    V-cycle on this full matrix cannot correct the pressure unknowns: their
    diagonal is zero, so damped Jacobi leaves them untouched, and coarsening
    pressure together with an RT0 flux subset is singular (RT0 x P1 is not
    LBB stable).  Pressure is therefore left to the outer Krylov iteration.

    The preconditioner is

        P = [ M  0 ]
            [ B  I ]

    whose action is ``x_u = M^{-1} r_u`` -- a p-multigrid V-cycle on the H(div)
    flux mass block -- followed by ``x_p = r_p - B x_u``.  It is nonsingular
    and gives GMRES a mesh-independent convergence rate for the mixed Poisson
    problem without needing a pressure mass matrix or a pressure hierarchy.
    """

    def __init__(
        self,
        flux_mass: sp.csr_matrix,
        flux_levels: List[np.ndarray],
        divergence: sp.csr_matrix,
        n_pressure: int,
        *,
        smoother: str = "jacobi",
        damping: float = 0.4,
        pre_sweeps: int = 2,
        post_sweeps: int = 2,
    ) -> None:
        self.n_pressure = int(n_pressure)
        self.divergence = sp.csr_matrix(divergence)
        self.flux_mg = PMultigridPreconditioner(
            sp.csr_matrix(flux_mass),
            flux_levels,
            is_spd=True,
            smoother=smoother,
            damping=damping,
            pre_sweeps=pre_sweeps,
            post_sweeps=post_sweeps,
        ).aslinearoperator()
        size = int(flux_mass.shape[0]) + int(n_pressure)
        super().__init__(float, (size, size))

    def _matvec(self, rhs) -> np.ndarray:
        rhs = np.asarray(rhs, dtype=float)
        n_u = rhs.size - self.n_pressure
        r_u = rhs[:n_u]
        r_p = rhs[n_u:]
        x_u = self.flux_mg @ r_u
        x_p = r_p - self.divergence @ x_u
        return np.concatenate([x_u, x_p])


def assemble_mixed_poisson(
    mesh,
    source: Source = 0.0,
    *,
    flux: Flux = None,
    order: int = 1,
    solve: bool = True,
    pin_pressure: bool = True,
    solver: Optional[SolverOptions] = None,
) -> MixedPoissonSystem:
    """Assemble (and by default solve) the mixed Poisson system.

    Parameters
    ----------
    mesh : Mesh2D | Mesh3D
        Triangular or tetrahedral mesh.  Connectivity is built if missing.
    source : float, ndarray, or callable
        The right-hand side ``f`` in ``div u = f``: a constant, one value per
        element, or a function of the physical coordinates.
    flux : None, float, ndarray, optional
        Prescribed normal flux ``u.n`` on the boundary, given as values of the
        H(div) boundary DOFs (one per edge for RT0, all moments of every
        boundary edge/face for RT1).  ``None`` means a homogeneous boundary;
        a scalar or one value per boundary DOF is broadcast.  A full
        ``(n_hdiv,)`` vector is also accepted (its interior entries are
        ignored).  Flux data must be consistent with *source*: the total
        source ``int f`` equals the total boundary flux.
    order : int
        ``1`` for the RT0×P0 pair (piecewise-constant pressure) or ``2`` for
        the RT1×P1 pair (nodal, piecewise-linear pressure).  Any other value
        raises :class:`ValueError`.
    solve : bool
        When ``False`` only the matrices and right-hand side are built.
    pin_pressure : bool
        Pin the first pressure unknown to zero.  All boundary fluxes are
        prescribed, so the pressure is determined only up to an additive
        constant; pinning removes that null mode.  Set ``False`` to obtain the
        singular saddle-point matrix.
    solver : Optional[SolverOptions]
        Direct / iterative solve policy.  When ``None`` or ``direct``, the
        sparse SuperLU factorisation is used.  When iterative (``+gmres`` /
        ``+mg``) the saddle-point system is solved with GMRES preconditioned by
        a p-multigrid V-cycle on the nested RT1 -> RT0 flux levels (order 2
        only; order 1 has no hierarchy and stays direct), with direct fallback.
        Statistics are stored on ``system.solver_stats``.

    Returns
    -------
    MixedPoissonSystem
    """
    order = int(order)
    if order not in (1, 2):
        raise ValueError(
            "only RT0 x P0 (order 1) and RT1 x P1 (order 2) are implemented; "
            f"got order {order}"
        )

    dim = _dimension(mesh)
    if dim == 3:
        if getattr(mesh, "tet_faces", None) is None:
            mesh.build_tet_connectivity()
        n_cells = int(mesh.n_tetras)
    else:
        if getattr(mesh, "face_edges", None) is None:
            mesh.build_2d_edge_connectivity()
        n_cells = int(mesh.n_faces)

    geo, det, volumes = _geometry(mesh)
    source_terms = _source_terms(source, geo, det, volumes, dim)
    n_hdiv = int(hdiv_dof_count(mesh, order))
    n_pressure = n_cells if order == 1 else int(scalar_dof_count(mesh, 1))

    # Boundary DOFs: entity ids for RT0; all moments of boundary entities for RT1.
    entities = hdiv_boundary_dofs(mesh)
    moment_count = 2 if dim == 2 else 3
    if order == 1:
        boundary = entities
    else:
        boundary = np.sort(
            np.concatenate(
                [moment_count * entities + m for m in range(moment_count)]
            )
        )
    is_boundary = np.zeros(n_hdiv, dtype=bool)
    is_boundary[boundary] = True
    free = np.flatnonzero(~is_boundary).astype(np.int64)
    prescribed = _boundary_flux(flux, n_hdiv, boundary)

    # P1 pressure source terms are evaluated element by element on the same
    # rules the mass/divergence kernels use.
    points, weights = (
        quadrature_2d(3) if dim == 2 else quadrature_3d(3)
    )
    lam = np.column_stack([1.0 - points.sum(axis=1), points])

    mass_rows, mass_cols, mass_vals = [], [], []
    div_rows, div_cols, div_vals = [], [], []
    rhs_p = np.zeros(n_pressure, dtype=float)
    for cell in range(n_cells):
        dof = hdiv_dof_map(mesh, order, cell)
        ids = np.asarray(dof.ids, dtype=np.int64)
        n_local = ids.size

        if order == 1:
            local_mass = mass_hdiv(1, geo[cell], dof.signs)
            local_div = div_hdiv_p0(1, geo[cell], dof.signs)[0]
            press = np.array([cell], dtype=np.int64)
            rhs_p[cell] += source_terms[cell]
        else:
            transform = np.asarray(dof.transform, dtype=float)
            local_mass = (
                transform.T @ mass_hdiv(2, geo[cell], None) @ transform
            )
            # Local divergence D_loc[i, a] = int div N_i lambda_a; with local
            # coefficients d = transform @ c, the row for pressure dof a is
            # (D_loc.T @ transform).T, i.e. rows = pressure dofs.
            local_div = div_hdiv(2, geo[cell], None).T @ transform
            press = scalar_dof_map(mesh, 1, cell)
            if callable(source):
                at = np.einsum("qa,ad->qd", lam, geo[cell])
                values = np.asarray(source(at), dtype=float)
                if values.size == 1:
                    values = np.full(points.shape[0], float(values.flat[0]))
                if values.size != points.shape[0]:
                    raise ValueError(
                        "source callable must return one value per quadrature "
                        f"point; expected {points.shape[0]}, got {values.size}"
                    )
            else:
                values = np.asarray(source, dtype=float)
                if values.ndim == 0:
                    values = float(values)
                elif values.shape == (n_cells,):
                    values = float(values[cell])
                else:
                    raise ValueError(
                        "source must be a scalar, a "
                        f"({n_cells},) array, or a callable; got shape "
                        f"{values.shape}"
                    )
            rhs_p[press] += det[cell] * (weights * values) @ lam

        mass_rows.append(np.repeat(ids, n_local))
        mass_cols.append(np.tile(ids, n_local))
        mass_vals.append(local_mass.ravel())
        div_rows.append(np.repeat(press, n_local))
        div_cols.append(np.tile(ids, press.size))
        div_vals.append(local_div.ravel())

    if n_cells:
        mass = sp.coo_matrix(
            (
                np.concatenate(mass_vals),
                (np.concatenate(mass_rows), np.concatenate(mass_cols)),
            ),
            shape=(n_hdiv, n_hdiv),
        ).tocsr()
        divergence = sp.coo_matrix(
            (
                np.concatenate(div_vals),
                (np.concatenate(div_rows), np.concatenate(div_cols)),
            ),
            shape=(n_pressure, n_hdiv),
        ).tocsr()
    else:
        mass = sp.csr_matrix((n_hdiv, n_hdiv))
        divergence = sp.csr_matrix((0, n_hdiv))

    # Eliminate the prescribed flux DOFs:
    #   M_FF u_F + B_F^T p = -M_FI g_I
    #   B_F u_F            = f - B_I g_I
    mass_ff = mass[free][:, free]
    mass_fi = mass[free][:, boundary]
    div_f = divergence[:, free]
    div_i = divergence[:, boundary]
    matrix = sp.bmat([[mass_ff, div_f.T], [div_f, None]], format="csr")
    rhs = np.concatenate(
        [-mass_fi @ prescribed[boundary], rhs_p - div_i @ prescribed[boundary]]
    )

    if pin_pressure and n_pressure:
        # Fix p_0 = 0; the pressure is otherwise determined up to a constant.
        pinned = matrix.tolil()
        index = int(free.size)
        pinned[index, :] = 0.0
        pinned[:, index] = 0.0
        pinned[index, index] = 1.0
        matrix = pinned.tocsr()
        rhs[index] = 0.0

    u = None
    p = None
    solver_stats = None
    if solve and matrix.shape[0]:
        # Order 1 (RT0 x P0) has no p-hierarchy: keep the direct solver even
        # when an iterative policy was requested, mirroring em_e_fd.
        opts = solver
        if opts is not None and order < 2:
            opts = opts.direct()
        levels = _mixed_p_levels(mesh, order, free, boundary, free.size, n_pressure)
        preconditioner = None
        if (
            opts is not None
            and opts.method != "direct"
            and order == 2
            and levels is not None
            and len(levels) >= 2
        ):
            # Mixed saddle-point system.  A plain V-cycle on the full matrix
            # cannot correct the pressure unknowns: their diagonal is zero, so
            # damped Jacobi leaves them untouched, and coarsening pressure with
            # an RT0 flux subset is singular (RT0 x P1 is not LBB stable).
            # Pressure is therefore left to the outer Krylov iteration through
            # a block lower-triangular preconditioner [M 0; B I] whose (1,1)
            # block is a p-multigrid V-cycle on the H(div) flux mass block.
            n_free = int(free.size)
            flux_levels = [
                np.arange(n_free, dtype=np.int64),
                np.asarray(levels[1], dtype=np.int64),
            ]
            preconditioner = _SaddlePreconditioner(
                matrix[:n_free, :n_free],
                flux_levels,
                div_f,
                n_pressure,
                smoother=opts.smoother,
                damping=opts.damping,
                pre_sweeps=opts.pre_sweeps,
                post_sweeps=opts.post_sweeps,
            )
        solution, solver_stats = solve_linear_system(
            matrix,
            rhs,
            levels=levels,
            is_spd=False,
            opts=opts,
            preconditioner=preconditioner,
        )
        u = prescribed.copy()
        u[free] = solution[: free.size]
        p = np.asarray(solution[free.size :], dtype=float)

    return MixedPoissonSystem(
        mesh=mesh,
        order=order,
        n_hdiv=n_hdiv,
        n_cells=n_cells,
        n_pressure=n_pressure,
        boundary=boundary,
        free=free,
        mass=mass,
        divergence=divergence,
        source=rhs_p,
        flux=prescribed,
        matrix=matrix,
        rhs=rhs,
        u=u,
        p=p,
        solver_stats=solver_stats,
    )
