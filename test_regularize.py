"""Investigate B_schur conditioning and try regularization for TEM mode."""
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

print(f"freq={freq:.0f} Hz, k0={k0:.2f}, kk={kk:.2f}", flush=True)
print(f"Expected TEM: kc^2 ≈ 0, lambda ≈ -kk = {-kk:.2f}", flush=True)
print(f"Expected eps_eff between 1 and 4.4", flush=True)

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

St_fv = St[free_v][:, free_v].tocsc()
Tt_fv = Tt[free_v][:, free_v].tocsc()
Tt2_fv = Tt2[free_v][:, free_v].tocsc()
A_tt = St_fv - kk*Tt_fv

Sz_ss = Sz[free_s][:, free_s].tocsc()
Tz_ss = Tz[free_s][:, free_s].tocsc()
D = Sz_ss - kk*Tz_ss
Gf = G[free_v][:, free_s].tocsc()
Gf_dense = Gf.toarray()

print(f"\nnumt={numt}, numz={numz}", flush=True)

# Check D conditioning
print(f"\n=== D matrix conditioning ===", flush=True)
splu_D = splu(D.tocsc())
D_cond = np.linalg.cond(D.toarray())
print(f"cond(D) = {D_cond:.3e}", flush=True)
D_eig = np.linalg.eigvals(D.toarray())
print(f"D eigenvalues: min|eig|={np.min(np.abs(D_eig)):.3e}, max|eig|={np.max(np.abs(D_eig)):.3e}")
print(f"D eigenvalues near 0: {np.count_nonzero(np.abs(D_eig) < 1e-3)} / {len(D_eig)}")

# Build B_schur
B_schur = Tt2_fv.toarray() - Gf_dense @ splu_D.solve(Gf_dense.conj().T)

print(f"\n=== B_schur conditioning ===", flush=True)
print(f"cond(B_schur) = {np.linalg.cond(B_schur):.3e}", flush=True)
B_eig = np.linalg.eigvals(B_schur)
print(f"B_schur eigenvalues: min|eig|={np.min(np.abs(B_eig)):.3e}, max|eig|={np.max(np.abs(B_eig)):.3e}")
print(f"B_schur eigenvalues near 0: {np.count_nonzero(np.abs(B_eig) < 1e-3)} / {len(B_eig)}")

# A_tt conditioning
A_dense = A_tt.toarray()
print(f"\n=== A_tt conditioning ===", flush=True)
print(f"cond(A_tt) = {np.linalg.cond(A_dense):.3e}", flush=True)

# Try regularized B_schur
print(f"\n=== Regularized B_schur ===", flush=True)
for delta in [1e-12, 1e-10, 1e-8, 1e-6, 1e-4]:
    B_reg = B_schur + delta * np.eye(numt)
    try:
        lam, vec = scipy.linalg.eig(A_dense, B_reg)
        kc2 = kk + lam
        n_prop = int(np.count_nonzero(np.real(kc2) < kk))
        # Find eigenvalue closest to -kk (TEM)
        dist_to_tem = np.abs(lam - (-kk))
        idx_tem = np.argmin(dist_to_tem)
        lam_tem = lam[idx_tem]
        kc2_tem = kk + lam_tem
        beta2 = kk - np.real(kc2_tem)
        beta = np.sqrt(beta2) if beta2 > 0 else 0.0
        eps_eff = beta2/kk if beta2 > 0 else 0.0
        # Check residual
        v = vec[:, idx_tem]
        r = A_dense @ v - lam_tem * (B_reg @ v)
        res = np.linalg.norm(r) / (np.linalg.norm(A_dense @ v) + np.linalg.norm(B_reg @ v))
        print(f"  delta={delta:.0e}: nearest-to-TEM lambda={np.real(lam_tem):12.4f} kc^2={np.real(kc2_tem):12.4f} beta={beta:10.4f} eps_eff={eps_eff:.4f} n_prop={n_prop} res={res:.2e}")
    except Exception as e:
        print(f"  delta={delta:.0e}: ERROR {e}")

# Also try: solve (A_tt + kk*B_schur) v = kc^2 * B_schur v
# i.e., find eigenvalues of B_schur^{-1} * (A_tt + kk*B_schur) = B_schur^{-1} * A_tt + kk*I
# The eigenvalues are kc^2 directly
print(f"\n=== Direct kc^2 formulation: solve A_tt v = (kc^2 - kk) B_schur v ===", flush=True)
print(f"This is the same as before, just checking:", flush=True)
print(f"  lambda_TEM_expected = -kk = {-kk:.2f}", flush=True)
print(f"  kc^2_TEM_expected = 0", flush=True)

# Try ARPACK shift-invert on the REGULARIZED problem
print(f"\n=== ARPACK shift-invert on regularized B_schur ===", flush=True)
n = A_tt.shape[0]
k_arpack = min(max(5*6, 16), n - 1)
ncv = min(2*k_arpack + 1, n - 1)
rng = np.random.default_rng(0)
v0 = rng.standard_normal(n) + 1j*rng.standard_normal(n)
v0 = v0 / np.linalg.norm(v0)

for delta in [1e-10, 1e-8]:
    B_reg = B_schur + delta * np.eye(numt)
    B_reg_csc = scipy.sparse.csc_matrix(B_reg)
    try:
        lam, vec = scipy.sparse.linalg.eigs(
            A_tt, k=k_arpack, M=B_reg_csc, sigma=-kk, which="LM",
            ncv=ncv, tol=1e-8, v0=v0, return_eigenvectors=True)
        lam = np.asarray(lam, dtype=complex)
        kc2 = kk + lam
        n_phys = int(np.count_nonzero(np.real(kc2) < kk))
        dist = np.abs(lam - (-kk))
        order_idx = np.argsort(dist)
        print(f"\n  delta={delta:.0e}:")
        print(f"    Physical (kc^2 < kk): {n_phys} / {len(lam)}")
        print(f"    Nearest to TEM (lambda=-kk={-kk:.0f}):")
        for i in order_idx[:6]:
            d = dist[order_idx[i]]
            lam_i = np.real(lam[order_idx[i]])
            kc2_i = np.real(kc2[order_idx[i]])
            beta2 = kk - kc2_i
            beta = np.sqrt(beta2) if beta2 > 0 else 0.0
            eps_eff = beta2/kk if beta2 > 0 else 0.0
            print(f"      dist={d:10.1f} lambda={lam_i:12.1f} kc^2={kc2_i:12.1f} beta={beta:10.1f} eps_eff={eps_eff:.4f}")
    except Exception as e:
        print(f"  delta={delta:.0e}: ERROR {e}")
