"""Test scipy eigs with shift-invert for microstrip p=1."""
from __future__ import annotations

import numpy as np
import scipy.sparse.linalg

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
k0 = 2*np.pi*freq/C0  # use numpy pi to match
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

shift = -kk * maxepsr * maxmur
n = A_tt.shape[0]
k_arpack = min(max(5*6, 16), n - 1)
ncv = min(2*k_arpack + 1, n - 1)
rng = np.random.default_rng(0)
v0 = rng.standard_normal(n) + 1j*rng.standard_normal(n)
v0 = v0 / np.linalg.norm(v0)

print(f"shift={shift:.2f}, n={n}, k={k_arpack}, ncv={ncv}", flush=True)

lam, vec = scipy.sparse.linalg.eigs(
    A_tt, k=k_arpack, M=B_schur, sigma=shift, which="LM",
    ncv=ncv, tol=1e-8, v0=v0, return_eigenvectors=True)
lam = np.asarray(lam, dtype=complex)
kc2 = kk + lam

# Sort by distance to shift
dist = np.abs(lam - shift)
order_idx = np.argsort(dist)

print(f"\nEigenvalues sorted by distance to shift ({shift:.0f}):", flush=True)
print(f"{'dist':>12} {'lambda':>14} {'kc^2':>14} {'beta':>12} {'eps_eff':>10} {'prop':>6}", flush=True)
for i in order_idx[:12]:
    d = dist[i]
    lam_i = np.real(lam[i])
    kc2_i = np.real(kc2[i])
    beta2 = kk - kc2_i
    beta = np.sqrt(beta2) if beta2 > 0 else 0.0
    eps_eff = beta2/kk if beta2 > 0 else 0.0
    prop = "YES" if beta2 > 0 else "no"
    print(f"{d:>12.1f} {lam_i:>14.1f} {kc2_i:>14.1f} {beta:>12.1f} {eps_eff:>10.3f} {prop:>6}", flush=True)

n_phys = int(np.count_nonzero(np.real(kc2) < kk))
print(f"\nPhysical (kc^2 < kk): {n_phys} / {len(lam)}", flush=True)

# Show ALL physical modes sorted by kc^2
phys_idx = np.where(np.real(kc2) < kk)[0]
phys_order = np.argsort(np.real(kc2[phys_idx]))
print(f"\nAll physical modes sorted by kc^2:", flush=True)
print(f"{'#':>3} {'lambda':>14} {'kc^2':>14} {'beta':>12} {'eps_eff':>10}", flush=True)
for i in phys_order[:10]:
    idx = phys_idx[i]
    kc2_i = np.real(kc2[idx])
    lam_i = np.real(lam[idx])
    beta2 = kk - kc2_i
    beta = np.sqrt(beta2) if beta2 > 0 else 0.0
    eps_eff = beta2/kk if beta2 > 0 else 0.0
    print(f"{i:>3d} {lam_i:>14.1f} {kc2_i:>14.1f} {beta:>12.1f} {eps_eff:>10.3f}", flush=True)
