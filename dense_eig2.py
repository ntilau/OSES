"""Examine the eigenvalue spectrum of the microstrip pencil."""
from __future__ import annotations

import numpy as np
import scipy.linalg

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
order = 1

print(f"freq={freq:.2e} Hz, k0={k0:.4f}, kk={kk:.4e}", flush=True)

options = parse_argv(["microstrip", "+f", str(freq), "+poly", "+p", str(order)])
plan = plan_run("microstrip", options=options, command="eigen")
mesh = mesh_from_poly(plan.model.path, options.poly_cmd or "", h_ord=options.h_ord)

n_edges = vector_dof_count(mesh, order)
n_nodes = scalar_dof_count(mesh, order)
mesh.build_2d_edge_connectivity()
St, Tt, Tt2, Sz, Tz, G, maxepsr, maxmur = _assemble_blocks(mesh, order)
print(f"maxepsr={maxepsr:.4f}, maxmur={maxmur:.4f}", flush=True)
print(f"n_edges={n_edges}, n_nodes={n_nodes}", flush=True)

bc_types = _bc_type_map(mesh.boundaries)
dirichlet = _dirichlet_dofs(mesh, order, bc_types)
dirichlet_set = {int(d) for d in dirichlet}
free_v = np.array([i for i in range(n_edges) if i not in dirichlet_set], dtype=np.int64)
dirichlet_nodes = _dirichlet_node_dofs(mesh, order, bc_types)
dirichlet_node_set = {int(d) for d in dirichlet_nodes}
free_s = np.array([i for i in range(n_nodes) if i not in dirichlet_node_set], dtype=np.int64)
print(f"free_v={free_v.size}, free_s={free_s.size}", flush=True)

St_fv = St[free_v][:, free_v].tocsc()
Tt_fv = Tt[free_v][:, free_v].tocsc()
Tt2_fv = Tt2[free_v][:, free_v].tocsc()
A_tt = St_fv - kk * Tt_fv

Sz_ss = Sz[free_s][:, free_s].tocsc()
Tz_ss = Tz[free_s][:, free_s].tocsc()
D = Sz_ss - kk * Tz_ss
splu_D = splu(D.tocsc())
Gf = G[free_v][:, free_s].tocsc()
Gf_dense = Gf.toarray()
D_dense = D.toarray()
B_schur = Tt2_fv.toarray() - Gf_dense @ splu_D.solve(Gf_dense.conj().T)
print(f"A_tt shape: {A_tt.shape}, B_schur shape: {B_schur.shape}", flush=True)

# Dense generalized eigensolve
print("Computing dense eigensolve...", flush=True)
lam, vec = scipy.linalg.eig(A_tt.toarray(), B_schur)
kc2 = kk + lam

# Sort by kc² ascending
order_idx = np.argsort(np.real(kc2))

print(f"\n{'#':>3} {'lambda (kc²-kk)':>18} {'kc²':>14} {'kc':>12} {'beta':>14} {'eps_eff':>10}", flush=True)
for i in order_idx[:30]:
    lam_i = lam[order_idx[i]]
    kc2_i = kk + lam_i
    beta2 = kk - np.real(kc2_i)
    beta = np.sqrt(beta2) if beta2 > 0 else 0.0
    eps_eff = beta2 / kk if beta2 > 0 else 0.0
    print(f"{i:>3d} {np.real(lam_i):>18.2f} {np.real(kc2_i):>14.2f} "
          f"{np.sqrt(max(np.real(kc2_i),0)):>12.2f} {beta:>14.2f} {eps_eff:>10.4f}", flush=True)

# Check condition number of B_schur
print(f"\ncond(B_schur) = {np.linalg.cond(B_schur):.3e}", flush=True)
print(f"cond(A_tt) = {np.linalg.cond(A_tt.toarray()):.3e}", flush=True)

# Check if B_schur is positive definite
eig_B = np.linalg.eigvalsh((B_schur + B_schur.conj().T) / 2)
print(f"min eig of (B+B^H)/2: {eig_B.min():.3e}, max: {eig_B.max():.3e}", flush=True)
print(f"num negative eig of B: {np.count_nonzero(eig_B <= 0)}", flush=True)
