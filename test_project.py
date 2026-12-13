"""Project onto well-conditioned subspace of B_schur to find TEM mode."""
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
print(f"Expected TEM: kc^2 in [{kk*(1-4.4):.1f}, 0], lambda = kc^2 - kk in [{kk*(1-4.4)-kk:.1f}, {-kk:.1f}]", flush=True)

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

print(f"\nnumt={numt}, numz={numz}", flush=True)
print(f"cond(B_schur) = {np.linalg.cond(B_schur):.3e}", flush=True)

# Eigendecomposition of B_schur (real symmetric)
print("\nComputing eigendecomposition of B_schur...", flush=True)
evals_B, evecs_B = np.linalg.eigh(B_schur)
print(f"B_schur eigenvalues: min={evals_B[0]:.3e}, max={evals_B[-1]:.3e}")
print(f"Near-zero eigenvalues (|ev| < 1e-6): {np.count_nonzero(np.abs(evals_B) < 1e-6)} / {numt}")

# Project onto well-conditioned subspace
for threshold_rel in [1e-10, 1e-8, 1e-6, 1e-4]:
    threshold = threshold_rel * np.max(np.abs(evals_B))
    keep = np.abs(evals_B) > threshold
    n_keep = int(np.count_nonzero(keep))
    print(f"\n=== Threshold={threshold_rel} (|ev| > {threshold:.2e}): keeping {n_keep}/{numt} ===", flush=True)

    Q_keep = evecs_B[:, keep]  # numt × n_keep
    Lambda_keep = np.diag(evals_B[keep])  # n_keep × n_keep

    # Project A_tt: A_proj = Q_keep^T @ A_tt @ Q_keep
    A_proj = Q_keep.T @ A_tt @ Q_keep

    # Solve projected generalized eigenproblem: A_proj @ w = lambda @ Lambda_keep @ w
    try:
        lam, vec_proj = scipy.linalg.eig(A_proj, Lambda_keep)
        kc2 = kk + lam

        # Find eigenvalues in TEM range
        tem_mask = (np.real(kc2) > kk*(1-4.4)) & (np.real(kc2) < 0)
        n_tem = int(np.count_nonzero(tem_mask))
        lam_mask = (np.real(lam) > -4*kk) & (np.real(lam) < -kk)
        n_lam = int(np.count_nonzero(lam_mask))

        print(f"  Eigenvalues in TEM kc^2 range: {n_tem}")
        print(f"  Eigenvalues in TEM lambda range (-4*kk, -kk): {n_lam}")

        if n_tem > 0 or n_lam > 0:
            combined = np.where(tem_mask | lam_mask)[0]
            order_idx = np.argsort(np.real(kc2[combined]))
            for i in order_idx[:10]:
                idx = combined[order_idx[i]]
                lam_i = lam[idx]
                kc2_i = kc2[idx]
                beta2_i = kk - kc2_i
                eps_eff = beta2_i / kk
                # Check residual in full space
                v_full = Q_keep @ vec_proj[:, idx]
                r = A_tt @ v_full - lam_i * (B_schur @ v_full)
                res = np.linalg.norm(r) / (np.linalg.norm(B_schur @ v_full) + 1e-30)
                print(f"    lambda={np.real(lam_i):14.4f} kc^2={np.real(kc2_i):14.4f} eps_eff={np.real(eps_eff):10.4f} res={res:.2e}")
    except Exception as e:
        print(f"  ERROR: {e}", flush=True)
