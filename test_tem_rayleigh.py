"""Construct trial TEM mode from electrostatic solution and check Rayleigh quotient."""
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
dirichlet_node_set = {int(dof) for dof in dirichlet_nodes}
free_s = np.array([i for i in range(n_nodes) if i not in dirichlet_node_set], dtype=np.int64)

numt = len(free_v)
numz = len(free_s)

print(f"numt={numt}, numz={numz}", flush=True)
print(f"n_edges={n_edges}, n_nodes={n_nodes}", flush=True)
print(f"dirichlet edges: {len(dirichlet)}, dirichlet nodes: {len(dirichlet_nodes)}", flush=True)

# Build free submatrices
St_fv = St[free_v][:, free_v].tocsc()
Tt_fv = Tt[free_v][:, free_v].tocsc()
Tt2_fv = Tt2[free_v][:, free_v].tocsc()
A_tt = St_fv - kk*Tt_fv

Sz_ss = Sz[free_s][:, free_s].tocsc()
Tz_ss = Tz[free_s][:, free_s].tocsc()
D = Sz_ss - kk*Tz_ss
Gf = G[free_v][:, free_s].tocsc()

splu_D = splu(D.tocsc())

def b_schur_apply(x):
    return Tt2_fv @ x - Gf @ splu_D.solve(Gf.conj().T @ x)

# Build full B_schur dense for Rayleigh quotient
B_schur_dense = Tt2_fv.toarray() - Gf.toarray() @ splu_D.solve(Gf.toarray().conj().T)
A_tt_dense = A_tt.toarray()

# === Construct trial TEM mode from electrostatic solution ===
# Solve Laplace equation: Sz * phi = 0 with Dirichlet BCs
# phi = 1 on signal strip edges (label 2), phi = 0 on ground (label 1) and walls (label 99)
print("\n=== Building trial TEM mode from electrostatic solution ===", flush=True)

# Identify which free nodes are on which boundary
# We need to map node DOFs to boundary labels
# For order 1, scalar DOFs are just the nodes
# Node DOFs on PerfectE edges are Dirichlet (in dirichlet_node_set)
# We need to set phi = 1 on trace nodes, phi = 0 on GND/WALLS nodes

# Build node->boundary label map from edges
node_labels = {}  # node_id -> boundary label
for edge_id in range(mesh.n_edges):
    marker = int(mesh.edge_labels[edge_id])
    a, b = mesh.edges[edge_id]
    if a not in node_labels:
        node_labels[a] = marker
    if b not in node_labels:
        node_labels[b] = marker

# For order 1, scalar DOFs = node indices
# Set phi = 1 on TRACE (label 2), phi = 0 on GND (label 1) and WALLS (label 99)
phi_full = np.zeros(n_nodes, dtype=float)
for node_id, label in node_labels.items():
    if label == 2:  # TRACE
        phi_full[node_id] = 1.0
    elif label in (1, 99):  # GND or WALLS
        phi_full[node_id] = 0.0

# Solve Laplace on free nodes: Sz_ss * phi_s = -Sz_sf * phi_f (Dirichlet)
# But we don't have Sz_sf easily. Let's use the full Sz with penalty method instead.
# Actually, for order 1, let's just solve the reduced system.

# Get Sz for free nodes only
Sz_free = Sz_ss  # already free x free

# We need the coupling from Dirichlet nodes to free nodes
# Sz_full[free_s, dirichlet_nodes] @ phi_dirichlet
# Build the RHS
dirichlet_node_list = sorted(dirichlet_node_set)
free_node_list = sorted(free_s)

# Create mapping from global node id to free index
free_idx = {nid: i for i, nid in enumerate(free_node_list)}
dirichlet_idx = {nid: i for i, nid in enumerate(dirichlet_node_list)}

# Sz_free_dirichlet = Sz[free_s][:, dirichlet_nodes]
Sz_fd = Sz[free_s][:, dirichlet_node_list].tocsc()
phi_dir = np.array([phi_full[nid] for nid in dirichlet_node_list], dtype=float)

# Solve: Sz_ss * phi_s = -Sz_fd @ phi_dir
rhs = -Sz_fd @ phi_dir
phi_s = scipy.sparse.linalg.spsolve(Sz_ss.tocsc(), rhs)

# Build full phi vector
phi_full = phi_full.copy()
for i, nid in enumerate(free_node_list):
    phi_full[nid] = phi_s[i]

print(f"phi range: [{phi_full.min():.4f}, {phi_full.max():.4f}]", flush=True)

# E_t = -G * phi  (gradient of phi)
# G maps nodal DOFs to edge DOFs: G[v, s] = integral of (edge basis) dot (grad of nodal basis)
# E_t = -grad(phi), so edge DOFs of E_t = -G @ phi
E_t_full = -G.toarray() @ phi_full  # n_edges vector

# Restrict to free edge DOFs
v_trial = E_t_full[free_v].astype(complex)

# Normalize
v_trial = v_trial / np.linalg.norm(v_trial)

print(f"v_trial norm: {np.linalg.norm(v_trial):.6f}", flush=True)

# Rayleigh quotient: lambda_RQ = (v^T A_tt v) / (v^T B_schur v)
vAv = np.real(v_trial.conj().T @ A_tt_dense @ v_trial)
vBv = np.real(v_trial.conj().T @ B_schur_dense @ v_trial)
lambda_rq = vAv / vBv
kc2_rq = kk + lambda_rq
beta2 = kk - kc2_rq
eps_eff = beta2 / kk

print(f"\n=== Rayleigh Quotient for trial TEM mode ===", flush=True)
print(f"v^T A_tt v = {vAv:.6e}", flush=True)
print(f"v^T B_schur v = {vBv:.6e}", flush=True)
print(f"lambda_RQ = {lambda_rq:.6f}", flush=True)
print(f"kc^2_RQ = {kc2_rq:.6f}", flush=True)
print(f"eps_eff = {eps_eff:.6f}", flush=True)
print(f"Expected eps_eff ~ 3.17 for microstrip", flush=True)

# Also check: is v_trial divergence-free (G^T v = 0)?
Gtv = Gf.conj().T.toarray() @ v_trial
print(f"\n||G^T v_trial|| / ||v_trial|| = {np.linalg.norm(Gtv):.6e}", flush=True)

# Check St v_trial (curl energy)
Stv = np.real(v_trial.conj().T @ St_fv.toarray() @ v_trial)
Ttv = np.real(v_trial.conj().T @ Tt_fv.toarray() @ v_trial)
print(f"v^T St v = {Stv:.6e} (curl energy, should be ~0 for curl-free TEM)", flush=True)
print(f"v^T Tt v = {Ttv:.6e}", flush=True)
