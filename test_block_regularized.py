"""Test regularized full block pencil for TEM mode."""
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

print(f"freq={freq:.0f} Hz, k0={k0:.4f}, kk={kk:.4f}", flush=True)
print(f"Expected TEM: eps_eff between 1 and 4.4, kc^2 = kk*(1-eps_eff) in [{kk*(1-4.4):.1f}, 0]", flush=True)
print(f"Expected lambda = kc^2 - kk in [{kk*(1-4.4)-kk:.1f}, {-kk:.1f}]", flush=True)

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

Sz_ss = Sz[free_s][:, free_s].toarray()
Tz_ss = Tz[free_s][:, free_s].toarray()
D = Sz_ss - kk*Tz_ss
Gf = G[free_v][:, free_s].toarray()

print(f"\nnumt={numt}, numz={numz}, numtot={numt+numz}", flush=True)

# Full block system:
# left = [A_tt, 0; G^T, D]
# right = [Tt2, G; 0, 0]
left = np.block([
    [A_tt, np.zeros((numt, numz), dtype=complex)],
    [Gf.T, D]
])
right = np.block([
    [Tt2_fv, Gf],
    [np.zeros((numz, numt + numz), dtype=complex)]
])

print(f"\ncond(left) = {np.linalg.cond(left):.3e}", flush=True)
print(f"cond(right) = inf (singular)", flush=True)

# Try regularized right matrix
print("\n=== Regularized block pencil ===", flush=True)
for delta1 in [1e-12, 1e-10, 1e-8, 1e-6]:
    for delta2 in [1e-12, 1e-10, 1e-8, 1e-6]:
        right_reg = right.copy()
        right_reg[:numt, :numt] += delta1 * np.eye(numt)
        right_reg[numt:, numt:] += delta2 * np.eye(numz)
        try:
            lam, vec = scipy.linalg.eig(left, right_reg)
            kc2 = kk + lam
            # Find eigenvalues in TEM range: kc^2 in [kk*(1-4.4), 0]
            tem_mask = (np.real(kc2) > kk*(1-4.4)) & (np.real(kc2) < 0)
            n_tem = int(np.count_nonzero(tem_mask))
            # Also find eigenvalues near lambda = -2*kk to -3*kk
            lam_mask = (np.real(lam) > -4*kk) & (np.real(lam) < -kk)
            n_lam = int(np.count_nonzero(lam_mask))
            if n_tem > 0 or n_lam > 0:
                print(f"\n  delta1={delta1:.0e}, delta2={delta2:.0e}: n_tem_kc2={n_tem}, n_lam_range={n_lam}")
                tem_idx = np.where(tem_mask | lam_mask)[0]
                tem_order = np.argsort(np.real(kc2[tem_idx]))
                for i in tem_order[:10]:
                    idx = tem_idx[tem_order[i]]
                    lam_i = lam[idx]
                    kc2_i = kc2[idx]
                    beta2_i = kk - kc2_i
                    eps_eff = beta2_i / kk
                    v = vec[:, idx]
                    r = left @ v - lam_i * (right_reg @ v)
                    res = np.linalg.norm(r) / (np.linalg.norm(right_reg @ v) + 1e-30)
                    print(f"    lambda={np.real(lam_i):14.4f} kc^2={np.real(kc2_i):14.4f} eps_eff={np.real(eps_eff):10.4f} res={res:.2e}")
        except Exception as e:
            print(f"  delta1={delta1:.0e}, delta2={delta2:.0e}: ERROR {e}")
