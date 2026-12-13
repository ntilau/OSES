"""Examine eigenvalues near kc^2 = 0 for the TEM mode at p=2, using B_schur."""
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
from scipy.sparse.linalg import splu

install()

freq = 5e9
k0 = 2.0 * PI * freq / C0
kk = k0 * k0
order = 2

options = parse_argv(["microstrip", "+f", str(freq), "+poly", "+p", str(order)])
plan = plan_run("microstrip", options=options, command="eigen")
mesh = mesh_from_poly(plan.model.path, options.poly_cmd or "", h_ord=options.h_ord)

n_edges = vector_dof_count(mesh, order)
n_nodes = scalar_dof_count(mesh, order)
print(f"DOFs: edge={n_edges}, node={n_nodes}", flush=True)

mesh.build_2d_edge_connectivity()
St, Tt, Tt2, Sz, Tz, G, maxepsr, maxmur = _assemble_blocks(mesh, order)
print(f"maxepsr={maxepsr:.4f}, maxmur={maxmur:.4f}", flush=True)

bc_types = _bc_type_map(mesh.boundaries)
dirichlet = _dirichlet_dofs(mesh, order, bc_types)
dirichlet_set = {int(d) for d in dirichlet}
free_v = np.array([i for i in range(n_edges) if i not in dirichlet_set], dtype=np.int64)
dirichlet_nodes = _dirichlet_node_dofs(mesh, order, bc_types)
dirichlet_node_set = {int(d) for d in dirichlet_nodes}
free_s = np.array([i for i in range(n_nodes) if i not in dirichlet_node_set], dtype=np.int64)
print(f"free_v={free_v.size}, free_s={free_s.size}", flush=True)

St_fv = St[free_v][:, free_v].tocsr()
Tt_fv = Tt[free_v][:, free_v].tocsr()
Tt2_fv = Tt2[free_v][:, free_v].tocsr()
A_tt = St_fv - kk * Tt_fv

# Build B_schur = Tt2 - G*D^-1*G^T
Sz_ss = Sz[free_s][:, free_s].tocsr()
Tz_ss = Tz[free_s][:, free_s].tocsr()
D = Sz_ss - kk * Tz_ss
splu_D = splu(D.tocsc())
Gf = G[free_v][:, free_s].tocsr()
Gf_dense = Gf.toarray()
D_dense = D.toarray()
B_schur = Tt2_fv.toarray() - Gf_dense @ splu_D.solve(Gf_dense.conj().T)
print(f"B_schur shape: {B_schur.shape}", flush=True)

# Dense generalized eigenproblem for the smallest 200 eigenvalues
# Use shift-invert at sigma near -kk
TARGET_LAM = -kk * 0.999
k_arpack = min(50, free_v.size - 1)
theta = scipy.sparse.linalg.eigs(
    A_tt, k=k_arpack, M=B_schur, sigma=TARGET_LAM, which="LM", tol=1e-6,
    return_eigenvectors=False,
)
lam = np.asarray(theta, dtype=complex)
kc2 = kk + lam

order_idx = np.argsort(np.abs(np.real(kc2)))
print(f"\n{'#':>3} {'lambda':>16} {'kc^2':>14} {'kc (1/m)':>12} {'beta (1/m)':>14} {'eps_eff':>10}", flush=True)
for i in order_idx[:15]:
    kc2_i = np.real(kc2[i])
    lam_i = np.real(lam[i])
    beta2 = kk - kc2_i
    beta = np.sqrt(beta2) if beta2 > 0 else 0.0
    eps_eff = beta2 / kk if beta2 > 0 else 0.0
    alpha = np.sqrt(lam_i) if lam_i > 0 else 0.0
    print(f"{i:>3d} {lam_i:>16.2f} {kc2_i:>14.2f} {np.sqrt(max(kc2_i,0)):>12.2f} "
          f"{beta:>14.2f} {eps_eff:>10.4f}", flush=True)
