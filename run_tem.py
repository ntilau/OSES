"""Microstrip TEM mode across p=1..4 with hole, targeting kc^2 ≈ 0 (λ = -kk)."""
from __future__ import annotations

import numpy as np
import scipy.sparse.linalg

from fe.api import plan_run
from fe.core.options import parse_argv
from fe.drivers import install
from fe.mesh.mesh2d import mesh_from_poly
from fe.core.assemblers.em_etz_fw_eig import (
    _assemble_blocks,
    _dirichlet_dofs,
    _dirichlet_node_dofs,
    _bc_type_map,
)
from fe.core.dof import vector_dof_count, scalar_dof_count
from fe.constants import PI, C0

install()

freq = 5e9
k0 = 2.0 * PI * freq / C0
kk = k0 * k0
# TEM mode: kc^2 ≈ 0 → λ = kc^2 - kk ≈ -kk = -10981
# Shift slightly offset from -kk to avoid singular factorization at the eigenvalue
TARGET_LAM = -kk * 0.999

print(f"freq={freq:.2e} Hz, k0={k0:.4f}, kk={kk:.4e}", flush=True)
print(f"Target lambda = -kk = {TARGET_LAM:.4e} (TEM: kc^2 ≈ 0)", flush=True)
print(f"{'order':>5} {'alpha (1/m)':>14} {'beta (1/m)':>12} {'kc (1/m)':>12} {'beta/k0':>10} {'DOFs':>8}", flush=True)

results = {}
for order in (1, 2, 3, 4):
    options = parse_argv(["microstrip", "+f", str(freq), "+poly", "+p", str(order)])
    plan = plan_run("microstrip", options=options, command="eigen")
    mesh = mesh_from_poly(plan.model.path, options.poly_cmd or "", h_ord=options.h_ord)

    n_edges = vector_dof_count(mesh, order)
    n_nodes = scalar_dof_count(mesh, order)
    mesh.build_2d_edge_connectivity()
    St, Tt, Tt2, Sz, Tz, G, maxepsr, maxmur = _assemble_blocks(mesh, order)

    bc_types = _bc_type_map(mesh.boundaries)
    dirichlet = _dirichlet_dofs(mesh, order, bc_types)
    dirichlet_set = {int(d) for d in dirichlet}
    free_v = np.array([i for i in range(n_edges) if i not in dirichlet_set], dtype=np.int64)
    dirichlet_nodes = _dirichlet_node_dofs(mesh, order, bc_types)
    dirichlet_node_set = {int(d) for d in dirichlet_nodes}
    free_s = np.array([i for i in range(n_nodes) if i not in dirichlet_node_set], dtype=np.int64)

    St_fv = St[free_v][:, free_v].tocsr()
    Tt_fv = Tt[free_v][:, free_v].tocsr()
    Tt2_fv = Tt2[free_v][:, free_v].tocsr()
    A_tt = St_fv - kk * Tt_fv

    k_arpack = min(24, free_v.size - 1)
    theta = scipy.sparse.linalg.eigs(
        A_tt, k=k_arpack, M=Tt2_fv, sigma=TARGET_LAM, which="LM", tol=1e-6,
        return_eigenvectors=False,
    )
    lam = np.asarray(theta, dtype=complex)
    kc2 = kk + lam

    # TEM-like mode = smallest |kc^2| (closest to 0).  Do NOT apply the
    # kc^2 > 0.001*kk cutoff here — the TEM mode has kc^2 ≈ 0 by definition.
    idx = np.argmin(np.abs(np.real(kc2)))
    kc2_0 = kc2[idx]
    lam0 = kc2_0 - kk
    alpha = np.sqrt(np.real(lam0)) if np.real(lam0) > 0 else 0.0
    beta2 = kk - np.real(kc2_0)
    beta = np.sqrt(beta2) if beta2 > 0 else 0.0
    propagating = beta2 > 0

    results[order] = (alpha, beta, np.sqrt(max(np.real(kc2_0), 0)), n_edges + n_nodes)
    print(f"{order:>5d} {alpha:>14.2f} {beta:>12.2f} {np.sqrt(max(np.real(kc2_0),0)):>12.2f} "
          f"{beta/k0:>10.3f} {n_edges + n_nodes:>8d}  {'prop' if propagating else 'evan'}", flush=True)

print(f"\nExpected TEM: beta ≈ k0*sqrt(eps_eff) ≈ {k0 * 1.8:.1f}-{k0 * 2.1:.1f} 1/m, alpha ≈ 0", flush=True)
print(f"k0 = {k0:.1f} 1/m", flush=True)
