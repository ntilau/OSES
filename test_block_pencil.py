"""Test full block pencil for microstrip TEM mode."""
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

print(f"numt={numt}, numz={numz}, numtot={numt+numz}", flush=True)

# Full block pencil:
# [A_tt, 0] [v]   = lambda [Tt2, G] [v]
# [G^T, D] [w]         [0, 0] [w]
left = np.block([
    [A_tt, np.zeros((numt, numz), dtype=complex)],
    [Gf.T, D]
])
right = np.block([
    [Tt2_fv, Gf],
    [np.zeros((numz, numt + numz), dtype=complex)]
])

print(f"left shape: {left.shape}, right shape: {right.shape}", flush=True)
print(f"cond(left) = {np.linalg.cond(left):.3e}", flush=True)
print(f"cond(right) = {np.linalg.cond(right):.3e}", flush=True)

print("Computing generalized eigenvalues...", flush=True)
result = scipy.linalg.eig(left, right, homogeneous_eigvals=True)
print(f"result type: {type(result)}, len: {len(result) if isinstance(result, tuple) else 'N/A'}", flush=True)
if isinstance(result, tuple):
    for i, r in enumerate(result):
        print(f"  result[{i}]: shape={r.shape}, dtype={r.dtype}", flush=True)
w, v = result
print(f"w shape: {w.shape}, v shape: {v.shape}", flush=True)
# w might be (2, n) where w[0] = alpha, w[1] = beta (homogeneous eigenvalues)
alpha = w[0]
beta = w[1]
print(f"alpha shape: {alpha.shape}, beta shape: {beta.shape}", flush=True)
finite_mask = np.abs(beta) > 1e-10 * np.max(np.abs(beta))
lam_finite = alpha[finite_mask] / beta[finite_mask]
print(f"Finite eigenvalues: {np.count_nonzero(finite_mask)} / {len(alpha)}")

kc2 = kk + lam_finite
propagating = np.real(kc2) < kk
n_prop = int(np.count_nonzero(propagating))
print(f"Propagating (kc^2 < kk): {n_prop}")

if n_prop > 0:
    prop_idx = np.where(propagating)[0]
    prop_order = np.argsort(np.real(kc2[prop_idx]))
    print(f"\n{'#':>3} {'lambda':>14} {'kc^2':>14} {'beta':>12} {'eps_eff':>10}", flush=True)
    for i in prop_order[:12]:
        idx = prop_idx[i]
        lam_i = np.real(lam_finite[idx])
        kc2_i = np.real(kc2[idx])
        beta2 = kk - kc2_i
        beta_val = np.sqrt(beta2) if beta2 > 0 else 0.0
        eps_eff = beta2/kk if beta2 > 0 else 0.0
        print(f"{i:>3d} {lam_i:>14.1f} {kc2_i:>14.1f} {beta_val:>12.1f} {eps_eff:>10.3f}", flush=True)

# Check residuals for first few propagating modes
if n_prop > 0:
    print("\nResiduals (reduced pencil):", flush=True)
    B_schur = Tt2_fv - Gf @ np.linalg.solve(D, Gf.T)
    for i in prop_order[:3]:
        idx = prop_idx[i]
        lam_i = lam_finite[idx]
        v = np.linalg.solve(B_schur, np.eye(numt)[:, :1])  # dummy
        # Just check: A_tt v = lam B_schur v for the eigenvector
        # We don't have eigenvectors from the block pencil, skip
        pass
