"""Verify if dense QZ eigenvalues are correct by checking residuals."""
from __future__ import annotations

import numpy as np
import scipy.linalg

from fe.api import plan_run
from fe.core.options import parse_argv
from fe.drivers import install
from fe.mesh.mesh2d import mesh_from_poly
from fe.core.assemblers.em_etz_fw_eig import (
    _assemble_blocks, _dirichlet_dofs, _dirichlet_node_dofs, _bc_type_map
)
from fe.core.dof import vector_dof_count, scalar_dof_count
from fe.constants import PI, C0
from scipy.sparse.linalg import splu

install()

freq = 5e9
k0 = 2*np.pi*freq/C0
kk = k0*k0
order = 1

options = parse_argv(['microstrip', '+f', str(freq), '+poly', '+p', str(order)])
plan = plan_run('microstrip', options=options, command='eigen')
mesh = mesh_from_poly(plan.model.path, options.poly_cmd or '', h_ord=options.h_ord)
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
St_fv = St[free_v][:, free_v].tocsc()
Tt_fv = Tt[free_v][:, free_v].tocsc()
Tt2_fv = Tt2[free_v][:, free_v].tocsc()
A_tt = St_fv - kk*Tt_fv
Sz_ss = Sz[free_s][:, free_s].tocsc()
Tz_ss = Tz[free_s][:, free_s].tocsc()
D = Sz_ss - kk*Tz_ss
splu_D = splu(D.tocsc())
Gf = G[free_v][:, free_s].tocsc()
Gf_dense = Gf.toarray()
B_schur = Tt2_fv.toarray() - Gf_dense @ splu_D.solve(Gf_dense.conj().T)

print(f"A_tt shape: {A_tt.shape}, B_schur shape: {B_schur.shape}", flush=True)
print(f"cond(B_schur) = {np.linalg.cond(B_schur):.3e}", flush=True)
print(f"smallest |eig(B_schur)|: ", end="", flush=True)
eig_B = np.linalg.eigvals(B_schur)
print(f"{np.min(np.abs(eig_B)):.3e}", flush=True)

# Dense QZ
print("\nComputing dense QZ eigenvalues...", flush=True)
lam, vec = scipy.linalg.eig(A_tt.toarray(), B_schur)
kc2 = kk + lam

# Check residuals for the eigenvalues with smallest |kc²|
order_idx = np.argsort(np.abs(np.real(kc2)))
print(f"\n{'#':>3} {'lambda':>14} {'kc^2':>14} {'residual':>12} {'prop?':>6}", flush=True)
for i in order_idx[:10]:
    idx = order_idx[i]
    lam_i = lam[idx]
    kc2_i = kk + lam_i
    v = vec[:, idx]
    r = A_tt.toarray() @ v - lam_i * (B_schur @ v)
    res = np.linalg.norm(r) / np.linalg.norm(B_schur @ v)
    prop = "YES" if np.real(kc2_i) < kk else "no"
    print(f"{i:>3d} {np.real(lam_i):>14.1f} {np.real(kc2_i):>14.1f} {res:>12.3e} {prop:>6}", flush=True)

# Also check: are there ANY eigenvalues with kc^2 < kk?
n_prop = int(np.count_nonzero(np.real(kc2) < kk))
print(f"\nPropagating (kc^2 < kk): {n_prop} / {len(lam)}")
if n_prop > 0:
    prop_idx = np.where(np.real(kc2) < kk)[0]
    prop_order = np.argsort(np.real(kc2[prop_idx]))
    for i in prop_order[:5]:
        idx = prop_idx[i]
        kc2_i = np.real(kc2[idx])
        lam_i = np.real(lam[idx])
        beta2 = kk - kc2_i
        beta = np.sqrt(beta2) if beta2 > 0 else 0.0
        eps_eff = beta2/kk if beta2 > 0 else 0.0
        print(f"  lambda={lam_i:12.1f} kc^2={kc2_i:12.1f} beta={beta:10.1f} eps_eff={eps_eff:.3f}")
