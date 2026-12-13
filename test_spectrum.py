"""Full spectrum analysis of the projected eigenproblem."""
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

print(f"freq={freq:.0f} Hz, kk={kk:.2f}", flush=True)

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

splu_D = splu(D.tocsc())
B_schur = Tt2_fv - Gf_dense @ splu_D.solve(Gf_dense.conj().T)

print(f"numt={numt}, numz={numz}", flush=True)
print(f"cond(B_schur) = {np.linalg.cond(B_schur):.3e}", flush=True)

# Eigendecomposition of B_schur
print("\nComputing eigendecomposition of B_schur...", flush=True)
evals_B, evecs_B = np.linalg.eigh(B_schur)
print(f"evals_B: min={evals_B[0]:.3e}, max={evals_B[-1]:.3e}")
print(f"Negative eigenvalues: {np.count_nonzero(evals_B < 0)}")
print(f"Near-zero (|ev| < 1e-8): {np.count_nonzero(np.abs(evals_B) < 1e-8)}")
print(f"Near-zero (|ev| < 1e-6): {np.count_nonzero(np.abs(evals_B) < 1e-6)}")

# Project onto subspace where |evals_B| > threshold
for threshold_rel in [1e-10, 1e-8, 1e-6]:
    threshold = threshold_rel * np.max(np.abs(evals_B))
    keep = np.abs(evals_B) > threshold
    n_keep = int(np.count_nonzero(keep))
    print(f"\n=== Threshold={threshold_rel}: keeping {n_keep}/{numt} ===", flush=True)

    Q_keep = evecs_B[:, keep]
    Lambda_keep = np.diag(evals_B[keep])

    A_proj = Q_keep.T @ A_tt @ Q_keep

    try:
        lam, vec_proj = scipy.linalg.eig(A_proj, Lambda_keep)
        kc2 = kk + lam

        # Sort by kc^2
        order_idx = np.argsort(np.real(kc2))

        n_prop = int(np.count_nonzero(np.real(kc2) < kk))
        n_tem = int(np.count_nonzero((np.real(kc2) > kk*(1-4.4)) & (np.real(kc2) < 0)))
        print(f"  Propagating (kc^2 < kk): {n_prop} / {len(lam)}")
        print(f"  TEM range: {n_tem}")

        # Print eigenvalues closest to TEM lambda range
        lam_range = np.where((np.real(lam) > -4*kk) & (np.real(lam) < kk))[0]
        print(f"  Eigenvalues in lambda range (-4*kk, kk): {len(lam_range)}")
        if len(lam_range) > 0:
            lam_order = np.argsort(np.real(lam[lam_range]))
            for i in lam_order[:10]:
                idx = lam_range[lam_order[i]]
                lam_i = lam[idx]
                kc2_i = kk + lam_i
                eps_eff = (kk - np.real(kc2_i)) / kk
                print(f"    lambda={np.real(lam_i):14.2f} kc^2={np.real(kc2_i):14.2f} eps_eff={eps_eff:10.4f}")

        # Print eigenvalues with smallest |kc^2|
        kc2_order = np.argsort(np.abs(np.real(kc2)))
        print(f"\n  Smallest |kc^2|:")
        for i in kc2_order[:8]:
            idx = kc2_order[i]
            lam_i = lam[idx]
            kc2_i = kk + lam[idx]
            eps_eff = (kk - np.real(kc2_i)) / kk
            print(f"    #{i} lambda={np.real(lam_i):14.2f} kc^2={np.real(kc2_i):14.2f} eps_eff={eps_eff:10.4f}")

    except Exception as e:
        print(f"  ERROR: {e}")
