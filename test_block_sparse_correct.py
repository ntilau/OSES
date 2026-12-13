"""Correct block-sparse ARPACK: B_schur applied implicitly via Tt2 - G D^{-1} G^T."""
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
numtot = numt + numz

St_fv = St[free_v][:, free_v].tocsr()
Tt_fv = Tt[free_v][:, free_v].tocsr()
Tt2_fv = Tt2[free_v][:, free_v].tocsr()
A_tt = St_fv - kk*Tt_fv

Sz_ss = Sz[free_s][:, free_s].tocsc()
Tz_ss = Tz[free_s][:, free_s].tocsc()
D = Sz_ss - kk*Tz_ss
Gf = G[free_v][:, free_s].tocsc()

splu_D = splu(D.tocsc())

print(f"\nnumt={numt}, numz={numz}, numtot={numtot}", flush=True)

# Build the block system M = [A_tt - shift*Tt2, -shift*G; G^T, D]
# This is factored once with SuperLU

def solve_block(shift):
    A_block = A_tt - shift * Tt2_fv
    top_right = -shift * Gf
    bottom_left = Gf.conj().T

    rows = []
    cols = []
    data = []

    def _add_block(block, r_offset, c_offset):
        if block is None or block.nnz == 0:
            return
        b = block.tocoo()
        rows.append(b.row + r_offset)
        cols.append(b.col + c_offset)
        data.append(b.data)

    _add_block(A_block, 0, 0)
    _add_block(top_right, 0, numt)
    _add_block(bottom_left, numt, 0)
    _add_block(D, numt, numt)

    M = sp.coo_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=(numtot, numtot),
        dtype=complex,
    ).tocsc()

    try:
        lu = splu(M)
    except RuntimeError:
        return None
    return lu

# B_schur applied implicitly: B_schur @ x = Tt2 @ x - G @ D^{-1} @ G^H @ x
def b_schur_apply(x):
    y = Tt2_fv @ x - Gf @ splu_D.solve(Gf.conj().T @ x)
    return y

# Try with correct B_schur
for shift_mult in [2.0, 2.5, 3.0]:
    shift = -kk * shift_mult
    print(f"\n=== Corrected block-sparse ARPACK, shift={shift:.1f} (mult={shift_mult}) ===", flush=True)

    lu = solve_block(shift)
    if lu is None:
        print("  LU factorization failed")
        continue

    n = numt
    k = min(max(6*6, 16), n - 1)
    ncv = min(2*k + 1, n - 1)
    rng = np.random.default_rng(0)
    v0 = rng.standard_normal(n) + 1j*rng.standard_normal(n)
    v0 = v0 / np.linalg.norm(v0)

    def matvec(x):
        x = np.asarray(x, dtype=complex).reshape(n)
        b = np.zeros(numtot, dtype=complex)
        b[:n] = b_schur_apply(x)
        try:
            sol = lu.solve(b)
        except RuntimeError:
            return np.zeros(n, dtype=complex)
        return sol[:n].reshape(n)

    operator = scipy.sparse.linalg.LinearOperator((n, n), matvec=matvec, dtype=complex)

    try:
        theta, vectors = scipy.sparse.linalg.eigs(
            operator, k=k, which="LM", ncv=ncv, tol=1e-8, v0=v0, return_eigenvectors=True)
        theta = np.asarray(theta, dtype=complex)
        lam = shift + 1.0 / theta
        vectors = np.asarray(vectors, dtype=complex)

        kc2 = kk + lam
        n_prop = int(np.count_nonzero(np.real(kc2) < kk))
        n_tem = int(np.count_nonzero((np.real(kc2) > kk*(1-4.4)) & (np.real(kc2) < 0)))
        print(f"  Propagating (kc^2 < kk): {n_prop} / {len(lam)}")
        print(f"  TEM range: {n_tem}")

        # Sort by distance to shift
        dist = np.abs(lam - shift)
        order_idx = np.argsort(dist)
        print(f"  {'#':>3} {'dist':>12} {'lambda':>14} {'kc^2':>14} {'eps_eff':>10}", flush=True)
        for i in order_idx[:10]:
            d = dist[order_idx[i]]
            idx = order_idx[i]
            lam_i = np.real(lam[idx])
            kc2_i = np.real(kc2[idx])
            beta2_i = kk - kc2_i
            eps_eff = beta2_i / kk
            print(f"    {i:>3d} {d:>12.1f} {lam_i:>14.1f} {kc2_i:>14.1f} {eps_eff:>10.3f}", flush=True)

        # Check residuals for best mode
        print(f"  Residuals:", flush=True)
        for i in order_idx[:3]:
            idx = order_idx[i]
            v = vectors[:, idx]
            # Full residual: A_tt @ v = lam @ B_schur @ v
            b_schur_v = b_schur_apply(v)
            r = A_tt @ v - lam[idx] * b_schur_v
            res = np.linalg.norm(r) / (np.linalg.norm(b_schur_v) + 1e-30)
            print(f"    mode {i}: residual={res:.2e}")

    except Exception as e:
        print(f"  ERROR: {e}", flush=True)
        import traceback
        traceback.print_exc()
