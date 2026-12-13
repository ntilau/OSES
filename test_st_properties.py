"""Check St symmetry, PSD property, and mesh topology."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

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

print(f"\nMesh: n_nodes={mesh.n_nodes}, n_edges={mesh.n_edges}, n_faces={mesh.n_faces}")
print(f"n_edges_total={n_edges}, n_nodes_total={n_nodes}")

# Check St symmetry
St_dense = St.toarray()
print(f"\nSt dtype: {St.dtype}, shape: {St.shape}")
print(f"St has complex entries: {np.any(np.abs(St_dense.imag) > 1e-15)}")
print(f"St max imaginary: {np.abs(St_dense.imag).max():.3e}")
print(f"St is symmetric: {np.allclose(St_dense, St_dense.T, atol=1e-10)}")
print(f"St is Hermitian: {np.allclose(St_dense, St_dense.conj().T, atol=1e-10)}")

# Check St eigenvalues (full)
evals_St = np.linalg.eigvalsh(St_dense.real)
print(f"\nSt eigenvalues: min={evals_St[0]:.3e}, max={evals_St[-1]:.3e}")
print(f"St eigenvalues < 1e-10: {np.count_nonzero(np.abs(evals_St) < 1e-10)}")
print(f"St eigenvalues < 0: {np.count_nonzero(evals_St < 0)}")
print(f"St smallest 10 eigenvalues: {evals_St[:10]}")

# Check Tt symmetry
Tt_dense = Tt.toarray()
print(f"\nTt is symmetric: {np.allclose(Tt_dense, Tt_dense.T, atol=1e-10)}")
evals_Tt = np.linalg.eigvalsh(Tt_dense.real)
print(f"Tt eigenvalues: min={evals_Tt[0]:.3e}, max={evals_Tt[-1]:.3e}")

# Check Tt2 symmetry
Tt2_dense = Tt2.toarray()
print(f"\nTt2 is symmetric: {np.allclose(Tt2_dense, Tt2_dense.T, atol=1e-10)}")

# Check G properties
G_dense = G.toarray()
print(f"\nG shape: {G_dense.shape}")
print(f"G is real: {np.all(np.abs(G_dense.imag) < 1e-15)}")

# Check boundary labels
bc_types = _bc_type_map(mesh.boundaries)
print(f"\nBoundary types: {bc_types}")

# Count edges by label
from collections import Counter
edge_labels = [int(m) for m in mesh.edge_labels]
label_counts = Counter(edge_labels)
print(f"Edge label counts: {dict(label_counts)}")

# Count nodes by label
node_labels = {}
for edge_id in range(mesh.n_edges):
    marker = int(mesh.edge_labels[edge_id])
    a, b = mesh.edges[edge_id]
    if a not in node_labels:
        node_labels[a] = marker
    if b not in node_labels:
        node_labels[b] = marker
node_label_counts = Counter(node_labels.values())
print(f"Node label counts: {dict(node_label_counts)}")

# Dirichlet counts
dirichlet = _dirichlet_dofs(mesh, order, bc_types)
dirichlet_nodes = _dirichlet_node_dofs(mesh, order, bc_types)
print(f"\nDirichlet edge DOFs: {len(dirichlet)}")
print(f"Dirichlet node DOFs: {len(dirichlet_nodes)}")

# Check material properties
print(f"\nMaterial properties:")
for face_id in range(mesh.n_faces):
    epsr, mur = mesh.material_properties(face_id)
    print(f"  Face {face_id}: epsr={epsr}, mur={mur}")

# Check if St has null space by looking at smallest eigenvalues more carefully
print(f"\n=== St eigenvalue spectrum detail ===")
n_zero = np.count_nonzero(np.abs(evals_St) < 1e-8)
print(f"Eigenvalues with |λ| < 1e-8: {n_zero}")
if n_zero > 0:
    print(f"First {min(n_zero, 5)} near-zero eigenvalues: {evals_St[:min(n_zero,5)]}")
print(f"First eigenvalue: {evals_St[0]:.6e}")
print(f"Is St PSD? {evals_St[0] >= -1e-10}")

# Check A_tt = St - kk*Tt on free DOFs
dirichlet_set = {int(d) for d in dirichlet}
free_v = np.array([i for i in range(n_edges) if i not in dirichlet_set], dtype=np.int64)
St_fv = St[free_v][:, free_v].toarray()
Tt_fv = Tt[free_v][:, free_v].toarray()
A_tt = St_fv - kk*Tt_fv
evals_Att = np.linalg.eigvalsh(A_tt.real)
print(f"\n=== A_tt on free DOFs ===")
print(f"A_tt eigenvalues: min={evals_Att[0]:.3e}, max={evals_Att[-1]:.3e}")
print(f"A_tt eigenvalues < 0: {np.count_nonzero(evals_Att < 0)}")

# Check St_fv eigenvalues
evals_Stfv = np.linalg.eigvalsh(St_fv.real)
print(f"\nSt_fv eigenvalues: min={evals_Stfv[0]:.3e}, max={evals_Stfv[-1]:.3e}")
print(f"St_fv eigenvalues < 1e-10: {np.count_nonzero(np.abs(evals_Stfv) < 1e-10)}")
print(f"St_fv eigenvalues < 0: {np.count_nonzero(evals_Stfv < 0)}")
print(f"St_fv smallest 15 eigenvalues: {evals_Stfv[:15]}")
