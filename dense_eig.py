"""Dense eigensolve of the microstrip pencil to find propagating modes."""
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

options = parse_argv(["microstrip", "+f", str(freq), "+poly", "+p", str(order)])
plan = plan_run("microstrip", options=options, command="eigen")
mesh = mesh_from_poly(plan.model.path, options.poly_cmd or "", h_ord=options.h_ord)

n_edges = vector_dof_count(mesh, order)
n_nodes = scalar_dof_count(mesh, order)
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

propagating = np.real(kc2) < kk
n_prop = int(np.count_nonzero(propagating))
print(f"\nTotal eigenvalues: {len(lam)}")
print(f"Propagating (kc^2 < kk): {n_prop}")
print(f"Evanescent (kc^2 >= kk): {len(lam) - n_prop}")

if n_prop > 0:
    prop_idx = np.where(propagating)[0]
    prop_order = np.argsort(np.real(kc2[prop_idx]))
    print(f"\n{'#':>3} {'kc^2':>14} {'kc (1/m)':>12} {'beta (1/m)':>14} {'eps_eff':>10} {'alpha (1/m)':>12}", flush=True)
    for i in prop_order[:15]:
        kc2_i = np.real(kc2[prop_idx[i]])
        lam_i = lam[prop_idx[i]]
        beta2 = kk - kc2_i
        beta = np.sqrt(beta2) if beta2 > 0 else 0.0
        eps_eff = beta2 / kk if beta2 > 0 else 0.0
        # alpha from imaginary part of lam (kc^2 > kk means evanescent)
        alpha = 0.0  # propagating modes have alpha=0
        print(f"{i:>3d} {kc2_i:>14.2f} {np.sqrt(max(kc2_i,0)):>12.2f} "
              f"{beta:>14.2f} {eps_eff:>10.4f} {alpha:>12.2f}", flush=True)
