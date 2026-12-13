"""Test block-sparse ARPACK shift-invert (avoids ill-conditioned B_schur)."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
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
from fe.core.assemblers.port_pencil import _port_eigenpairs_arpack_block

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

St_fv = St[free_v][:, free_v].tocsr()
Tt_fv = Tt[free_v][:, free_v].tocsr()
Tt2_fv = Tt2[free_v][:, free_v].tocsr()
A_tt = St_fv - kk*Tt_fv

Sz_ss = Sz[free_s][:, free_s].tocsc()
Tz_ss = Tz[free_s][:, free_s].tocsc()
D = Sz_ss - kk*Tz_ss
Gf = G[free_v][:, free_s].tocsc()

print(f"\nnumt={numt}, numz={numz}", flush=True)

# Try block-sparse ARPACK with different shifts
for shift_mult in [1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 4.4]:
    shift = -kk * shift_mult
    print(f"\n=== Block-sparse ARPACK, shift={shift:.1f} (mult={shift_mult}) ===", flush=True)
    try:
        result = _port_eigenpairs_arpack_block(
            A_tt, Tt2_fv, D, Gf, shift, nmodes=6, eig_tol=1e-8)
        if result is None:
            print("  ARPACK returned None (did not converge)")
            continue
        lam, vectors = result
        lam = np.asarray(lam, dtype=complex)
        kc2 = kk + lam
        n_prop = int(np.count_nonzero(np.real(kc2) < kk))
        n_tem = int(np.count_nonzero((np.real(kc2) > kk*(1-4.4)) & (np.real(kc2) < 0)))
        print(f"  Propagating (kc^2 < kk): {n_prop} / {len(lam)}")
        print(f"  TEM range (kc^2 in [{kk*(1-4.4):.0f}, 0]): {n_tem}")

        # Sort by kc^2 ascending
        order_idx = np.argsort(np.real(kc2))
        print(f"  {'#':>3} {'lambda':>14} {'kc^2':>14} {'eps_eff':>10} {'prop':>6}", flush=True)
        for i in order_idx[:10]:
            idx = order_idx[i]
            lam_i = np.real(lam[idx])
            kc2_i = np.real(kc2[idx])
            beta2_i = kk - kc2_i
            eps_eff = beta2_i / kk
            prop = "YES" if beta2_i > 0 else "no"
            tem = "TEM?" if (kk*(1-4.4) < kc2_i < 0) else ""
            print(f"    {i:>3d} {lam_i:>14.1f} {kc2_i:>14.1f} {eps_eff:>10.3f} {prop:>6} {tem}", flush=True)

        # Check residuals
        print(f"  Residuals:", flush=True)
        for i in order_idx[:3]:
            idx = order_idx[i]
            v = vectors[:, idx]
            # Build full vector [v; 0] and check block residual
            # From row 1: A_tt @ v = lam @ (Tt2 @ v + Gf @ w)
            # From row 2: Gf.T @ v + D @ w = 0  => w = -D^{-1} @ Gf.T @ v
            w = -splu(D).solve(Gf.T @ v)
            r1 = A_tt @ v - lam[idx] * (Tt2_fv @ v + Gf @ w)
            r2 = Gf.T @ v + D @ w
            res1 = np.linalg.norm(r1) / (np.linalg.norm(Tt2_fv @ v + Gf @ w) + 1e-30)
            res2 = np.linalg.norm(r2) / (np.linalg.norm(D @ w) + 1e-30)
            print(f"    mode {i}: row1_res={res1:.2e} row2_res={res2:.2e}")

    except Exception as e:
        print(f"  ERROR: {e}", flush=True)
        import traceback
        traceback.print_exc()
