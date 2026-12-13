"""Verify St @ G ≈ 0 and check null(St) ∩ null(G^T) for TEM existence."""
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
from fe.constants import C0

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

# === Check 1: St @ G ≈ 0? ===
print("\n=== Check 1: St @ G ≈ 0? ===", flush=True)
St_full = St.tocsc()
G_full = G.tocsc()
SG = St_full @ G_full
print(f"||St @ G||_inf = {np.abs(SG.data).max() if SG.nnz > 0 else 0:.3e}")
print(f"nnz(St @ G) = {SG.nnz} out of {SG.shape[0]*SG.shape[1]}")

# === Check 2: St_fv @ Gf ≈ 0? ===
St_fv = St[free_v][:, free_v].tocsc()
Gf = G[free_v][:, free_s].tocsc()
SGf = St_fv @ Gf
print(f"\n||St_fv @ Gf||_inf = {np.abs(SGf.data).max() if SGf.nnz > 0 else 0:.3e}")
print(f"nnz(St_fv @ Gf) = {SGf.nnz}")

# === Check 3: Is (G @ phi)_d = 0 for phi constant on each boundary? ===
print("\n=== Check 3: (G @ phi) on Dirichlet edges ===", flush=True)
# Build phi: 1 on trace, 0 on ground/walls
node_labels = {}
for edge_id in range(mesh.n_edges):
    marker = int(mesh.edge_labels[edge_id])
    a, b = mesh.edges[edge_id]
    if a not in node_labels:
        node_labels[a] = marker
    if b not in node_labels:
        node_labels[b] = marker

phi_full = np.zeros(n_nodes, dtype=float)
for node_id, label in node_labels.items():
    if label == 2:
        phi_full[node_id] = 1.0
    elif label in (1, 99):
        phi_full[node_id] = 0.0

# Solve Laplace on free nodes
Sz_ss = Sz[free_s][:, free_s].tocsc()
dirichlet_node_list = sorted(dirichlet_node_set)
free_node_list = sorted(free_s)
Sz_fd = Sz[free_s][:, dirichlet_node_list].tocsc()
phi_dir = np.array([phi_full[nid] for nid in dirichlet_node_list], dtype=float)
rhs = -Sz_fd @ phi_dir
phi_s = scipy.sparse.linalg.spsolve(Sz_ss.tocsc(), rhs)
phi_full = phi_full.copy()
for i, nid in enumerate(free_node_list):
    phi_full[nid] = phi_s[i]

# G @ phi on ALL edges
Gphi = G_full @ phi_full
# On Dirichlet edges (PerfectE), should be zero
dirichlet_edge_list = sorted(dirichlet_set)
gphi_on_dirichlet = Gphi[dirichlet_edge_list]
print(f"|G@phi| on Dirichlet edges: max={np.abs(gphi_on_dirichlet).max():.3e}")
print(f"|G@phi| on Dirichlet edges: rms={np.sqrt(np.mean(gphi_on_dirichlet**2)):.3e}")

# On free edges
gphi_on_free = Gphi[free_v]
print(f"|G@phi| on free edges: max={np.abs(gphi_on_free).max():.3e}")

# === Check 4: St_fv @ (G@phi)_free == 0? ===
v_from_phi = gphi_on_free.astype(complex)
Stv = St_fv @ v_from_phi
print(f"\n=== Check 4: St_fv @ (G@phi)_free ===", flush=True)
print(f"||St_fv @ v_from_phi|| / ||v_from_phi|| = {np.linalg.norm(Stv)/np.linalg.norm(v_from_phi):.3e}")
print(f"v^T St v = {np.real(v_from_phi.conj().T @ Stv):.3e}")

# === Check 5: G^T @ v_from_phi == 0? (divergence free) ===
Gf_dense = Gf.toarray()
Gtv = Gf_dense.conj().T @ v_from_phi
print(f"\n=== Check 5: G^T @ v_from_phi == 0? ===", flush=True)
print(f"||G^T v|| / ||v|| = {np.linalg.norm(Gtv)/np.linalg.norm(v_from_phi):.3e}")

# === Check 6: Null space of St_fv ===
print("\n=== Check 6: Null space of St_fv ===", flush=True)
# St_fv is positive semidefinite. Find smallest eigenvalues.
St_fv_dense = St_fv.toarray()
evals_St = np.linalg.eigvalsh(St_fv_dense)
print(f"St_fv eigenvalues: {evals_St[:10]}")
print(f"Number of eigenvalues < 1e-10: {np.count_nonzero(evals_St < 1e-10)}")

# For the smallest eigenvalue eigenvector, check G^T v
if np.count_nonzero(evals_St < 1e-10) > 0:
    _, evecs_St = np.linalg.eigh(St_fv_dense)
    n_null = np.count_nonzero(evals_St < 1e-10)
    for i in range(min(n_null, 3)):
        v_null = evecs_St[:, i]
        Gtv_null = Gf_dense.conj().T @ v_null
        print(f"  Null vector #{i}: ||G^T v||/||v|| = {np.linalg.norm(Gtv_null)/np.linalg.norm(v_null):.3e}")
        print(f"    St v norm: {np.linalg.norm(St_fv_dense @ v_null):.3e}")
