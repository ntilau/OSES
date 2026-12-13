"""Search for TEM mode eigenvalue near lambda = kc^2 - kk where kc^2 < 0."""
from __future__ import annotations

import numpy as np
import scipy.linalg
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
k0 = 2*np.pi*freq/C0
kk = k0*k0
order = 1

print(f"freq={freq:.0f} Hz, k0={k0:.4f}, kk={kk:.4f}", flush=True)
print(f"Expected TEM: eps_eff ~ 2-3, kc^2 = kk*(1-eps_eff) ~ {-kk:.1f} to {-2*kk:.1f}", flush=True)
print(f"Expected lambda = kc^2 - kk ~ {-2*kk:.1f} to {-3*kk:.1f}", flush=True)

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

numt = len(free_v)
numz = len(free_s)

St_fv = St[free_v][:, free_v].toarray()
Tt_fv = Tt[free_v][:, free_v].toarray()
Tt2_fv = Tt2[free_v][:, free_v].toarray()
A_tt = St_fv - kk*Tt_fv

Sz_ss = Sz[free_s][:, free_s].tocsc()
Tz_ss = Tz[free_s][:, free_s].tocsc()
D = Sz_ss - kk*Tz_ss
Gf = G[free_v][:, free_s].tocsc()
Gf_dense = Gf.toarray()

print(f"\nnumt={numt}, numz={numz}", flush=True)

# Build B_schur
splu_D = splu(D.tocsc())
B_schur = Tt2_fv - Gf_dense @ splu_D.solve(Gf_dense.conj().T)
print(f"cond(B_schur) = {np.linalg.cond(B_schur):.3e}", flush=True)

# Dense QZ - look at ALL eigenvalues
print("\n=== Dense QZ: all eigenvalues ===", flush=True)
lam, vec = scipy.linalg.eig(A_tt, B_schur)
kc2 = kk + lam

# Sort by kc^2 ascending
order_idx = np.argsort(np.real(kc2))
print(f"\n{'#':>3} {'lambda':>14} {'kc^2':>14} {'beta^2':>14} {'eps_eff':>10} {'residual':>10}", flush=True)
for i in order_idx[:20]:
    idx = order_idx[i]
    lam_i = lam[idx]
    kc2_i = kc2[idx]
    beta2_i = kk - kc2_i
    eps_eff = beta2_i / kk
    v = vec[:, idx]
    r = A_tt @ v - lam_i * (B_schur @ v)
    res = np.linalg.norm(r) / (np.linalg.norm(B_schur @ v) + 1e-30)
    print(f"{i:>3d} {np.real(lam_i):>14.4f} {np.real(kc2_i):>14.4f} {np.real(beta2_i):>14.4f} {np.real(eps_eff):>10.4f} {res:>10.2e}", flush=True)

# Also look at eigenvalues near expected TEM range
print("\n=== Eigenvalues with kc^2 < 0 (eps_eff > 1) ===", flush=True)
neg_kc2 = np.where(np.real(kc2) < 0)[0]
print(f"Count: {len(neg_kc2)}")
if len(neg_kc2) > 0:
    neg_order = np.argsort(np.real(kc2[neg_kc2]))
    for i in neg_order[:10]:
        idx = neg_kc2[i]
        lam_i = lam[idx]
        kc2_i = kc2[idx]
        beta2_i = kk - kc2_i
        eps_eff = beta2_i / kk
        v = vec[:, idx]
        r = A_tt @ v - lam_i * (B_schur @ v)
        res = np.linalg.norm(r) / (np.linalg.norm(B_schur @ v) + 1e-30)
        print(f"  lambda={np.real(lam_i):14.4f} kc^2={np.real(kc2_i):14.4f} eps_eff={np.real(eps_eff):10.4f} res={res:.2e}")

# Look for eigenvalues near lambda = -2*kk to -3*kk (expected TEM range)
print("\n=== Eigenvalues near expected TEM lambda (~-2*kk to -3*kk) ===", flush=True)
tem_range = np.where((np.real(lam) > -4*kk) & (np.real(lam) < -kk))[0]
print(f"Count in (-4*kk, -kk): {len(tem_range)}")
if len(tem_range) > 0:
    tem_order = np.argsort(np.abs(np.real(lam[tem_range]) - (-2*kk)))
    for i in tem_order[:10]:
        idx = tem_range[tem_order[i]]
        lam_i = lam[idx]
        kc2_i = kc2[idx]
        beta2_i = kk - kc2_i
        eps_eff = beta2_i / kk
        v = vec[:, idx]
        r = A_tt @ v - lam_i * (B_schur @ v)
        res = np.linalg.norm(r) / (np.linalg.norm(B_schur @ v) + 1e-30)
        print(f"  lambda={np.real(lam_i):14.4f} kc^2={np.real(kc2_i):14.4f} eps_eff={np.real(eps_eff):10.4f} res={res:.2e}")
