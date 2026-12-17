"""Curved / prismatic classification of a CAD mesh by its features.

A mesh is curved when it has a primary curved feature (a hole, boss, cylinder wall or revolved
wall), and prismatic when it is planar or curved only by edge blends (fillets and chamfers).
The rule uses the boundary of each curved patch, not its area. A small through-hole is a curved
feature with a small area, and a large fillet is a blend with a large area.

Rule:

1. A face is curved when it touches an edge with a dihedral angle in (0.5, 30) degrees.
2. Curved faces form patches that connect across every edge that is not sharp (< 30 degrees).
   A finely tessellated cylinder has neighbour faces below 0.5 degrees, so a band-only
   connection would break it into many fragments.
3. For each patch, ``sharp_frac`` is the share of its boundary edges with a dihedral angle of
   30 degrees or more. A blend meets its neighbours tangentially (low ``sharp_frac``), and a
   wall ends at a sharp rim (high ``sharp_frac``).
4. A patch is a primary curved feature when ``sharp_frac >= 0.5`` and its area fraction is at
   least ``min_area`` (0 by default).

The paper uses ``sharp_frac = 0.5`` and ``min_area = 0``, the column ``curved_sf0.5_ma0.0``. A
fully tangent-continuous solid has no sharp boundary and is classified as prismatic (2 of the
8,046 DeepCAD test meshes).
"""

import os
from collections.abc import Sequence
from itertools import product

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

LOW_DEG, HIGH_DEG = 0.5, 30.0
PAPER_COLUMN = "curved_sf0.5_ma0.0"


def column_name(sharp_frac: float, min_area: float) -> str:
    return f"curved_sf{sharp_frac}_ma{min_area}"


def curved_patches(mesh: trimesh.Trimesh) -> list[tuple[float, float]] | None:
    """``(sharp_frac, area_frac)`` of each curved patch of ``mesh`` that has a boundary.

    Returns None for a mesh without curved faces.
    """
    angles = np.degrees(mesh.face_adjacency_angles)
    adjacency = mesh.face_adjacency
    n_faces = len(mesh.faces)

    in_band = (angles > LOW_DEG) & (angles < HIGH_DEG)
    if not in_band.any():
        return None
    curved_faces = np.unique(adjacency[in_band].ravel())
    is_curved = np.zeros(n_faces, dtype=bool)
    is_curved[curved_faces] = True

    link = (angles < HIGH_DEG) & is_curved[adjacency[:, 0]] & is_curved[adjacency[:, 1]]
    linked = adjacency[link]
    graph = coo_matrix(
        (np.ones(len(linked)), (linked[:, 0], linked[:, 1])), shape=(n_faces, n_faces)
    )
    _, labels = connected_components(graph, directed=False)

    patches = []
    total_area = float(mesh.area)
    for patch in np.unique(labels[curved_faces]):
        inside = labels == patch
        boundary = inside[adjacency[:, 0]] ^ inside[adjacency[:, 1]]
        if not boundary.any():
            continue
        sharp_frac = float((angles[boundary] >= HIGH_DEG).mean())
        area_frac = float(mesh.area_faces[inside].sum() / total_area) if total_area > 0 else 0.0
        patches.append((sharp_frac, area_frac))
    return patches


def classify_mesh(
    path: str, sharp_fracs: Sequence[float] = (0.5,), min_areas: Sequence[float] = (0.0,)
) -> dict:
    """Classify one mesh file for every pair of thresholds.

    Returns:
        A CSV row: ``file_name``, ``n_faces``, ``n_patches``, ``max_sharp_frac`` and one 0/1
        column per threshold pair, or ``file_name`` and ``error``.
    """
    name = os.path.splitext(os.path.basename(path))[0]
    try:
        mesh = trimesh.load_mesh(path)
        if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
            return {"file_name": name, "error": "not-a-mesh"}
        patches = curved_patches(mesh)
    except Exception as error:
        return {"file_name": name, "error": str(error)[:120]}

    row = {"file_name": name, "n_faces": len(mesh.faces)}
    if patches is None:
        row.update(n_patches=0, max_sharp_frac="")
        patches = []
    else:
        max_sharp_frac = max((s for s, _ in patches), default=0.0)
        row.update(n_patches=len(patches), max_sharp_frac=f"{max_sharp_frac:.4f}")
    for sharp_frac, min_area in product(sharp_fracs, min_areas):
        is_curved = any(s >= sharp_frac and a >= min_area for s, a in patches)
        row[column_name(sharp_frac, min_area)] = int(is_curved)
    return row
