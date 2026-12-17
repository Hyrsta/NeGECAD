"""Surface sampling, per-sample attributes and occupancy queries.

This module defines what the tokenizer sees of a mesh. Every mesh is first moved into a
canonical frame: the bounding box is centred at the origin and its longest side is scaled to 1,
so the mesh lies in [-0.5, 0.5]^3. A surface sample carries its position and five attributes:
the unit normal of its face (3), the dihedral sharpness of that face (1) and the distance to
the nearest sharp edge (1).

All sampling draws from the global NumPy random state. Seed it for a reproducible draw.
"""

import logging

import numpy as np
import trimesh
from scipy.spatial import cKDTree

logger = logging.getLogger(__name__)

NUM_SURFACE_SAMPLES = 8192  # surface samples per mesh (M in the paper)
NUM_ATTRIBUTES = 5  # normal (3) + sharpness (1) + distance to the nearest sharp edge (1)
SHARP_DEG = 30.0  # an edge is sharp when its dihedral angle is larger than this
EDGE_SAMPLE_BUDGET = 8192  # points placed along the sharp edges for the edge-distance attribute


def normalize_to_unit_cube(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Return a copy of ``mesh`` centred at the origin with its longest side scaled to 1."""
    m = mesh.copy()
    m.apply_translation(-m.bounding_box.centroid)
    scale = float(m.bounding_box.extents.max()) or 1.0
    m.apply_scale(1.0 / scale)
    return m


def needs_winding_fix(mesh: trimesh.Trimesh) -> bool:
    """True when the face winding is inconsistent or the solid is inside out.

    Such a mesh has flipped normals and wrong dihedral angles. Repair a copy of it with
    ``mesh.fix_normals()``.
    """
    if not mesh.is_winding_consistent:
        return True
    try:
        return bool(mesh.is_watertight and mesh.volume < 0)
    except Exception:
        return False


def mesh_contains(mesh: trimesh.Trimesh, points: np.ndarray) -> np.ndarray:
    """Boolean mask of the points that lie inside the watertight ``mesh``.

    Uses Open3D ray casting when it is available, and trimesh otherwise.
    """
    points = np.asarray(points, dtype=np.float32)
    try:
        import open3d as o3d

        if not hasattr(o3d, "t"):
            raise AttributeError("open3d.t is not available")
    except (ImportError, AttributeError):
        logger.warning("Open3D ray casting is not available. Using trimesh for occupancy.")
        try:
            return mesh.contains(points)
        except Exception:
            return trimesh.proximity.ProximityQuery(mesh).signed_distance(points) > 0

    mesh_o3d = o3d.t.geometry.TriangleMesh()
    mesh_o3d.vertex.positions = o3d.core.Tensor(
        mesh.vertices.astype(np.float32), dtype=o3d.core.Dtype.Float32
    )
    mesh_o3d.triangle.indices = o3d.core.Tensor(
        mesh.faces.astype(np.int32), dtype=o3d.core.Dtype.Int32
    )
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(mesh_o3d)
    return scene.compute_occupancy(o3d.core.Tensor(points)).numpy().astype(bool)


def face_dihedral_sharpness(mesh: trimesh.Trimesh) -> np.ndarray:
    """Per face, the largest dihedral angle (radians) to its adjacent faces."""
    sharp = np.zeros(len(mesh.faces), dtype=np.float32)
    adjacency = mesh.face_adjacency
    if len(adjacency):
        angles = np.asarray(mesh.face_adjacency_angles, dtype=np.float32)
        np.maximum.at(sharp, adjacency[:, 0], angles)
        np.maximum.at(sharp, adjacency[:, 1], angles)
    return sharp


def sharp_edge_segments(mesh: trimesh.Trimesh) -> np.ndarray | None:
    """The sharp edges as endpoint pairs of shape ``(E, 2, 3)``, or None if there are none."""
    angles = mesh.face_adjacency_angles
    edges = mesh.face_adjacency_edges[angles > np.deg2rad(SHARP_DEG)]
    if len(edges) == 0:
        return None
    return mesh.vertices[edges]


def sample_segments(segments: np.ndarray, max_total: int = EDGE_SAMPLE_BUDGET) -> np.ndarray:
    """Place at most ``max_total`` points along ``segments``, in proportion to their length.

    Each kept segment gets its two endpoints and a share of the remaining budget. If the
    endpoints alone exceed the budget, only the longest ``max_total // 2`` segments are kept.
    Returns an array of shape ``(N, 3)`` with ``N <= max_total``.
    """
    lengths = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
    n_segments = len(segments)

    if 2 * n_segments > max_total:
        keep = max_total // 2
        if keep == 0:
            return segments[0:1, 0, :].astype(np.float32)
        order = np.sort(np.argsort(lengths)[::-1][:keep])
        segments = segments[order]
        lengths = lengths[order]
        n_segments = len(segments)

    total_length = lengths.sum()
    endpoints = 2
    extra_budget = max(0, max_total - n_segments * endpoints)
    if total_length > 0:
        extra = np.floor(extra_budget * lengths / total_length).astype(int)
    else:
        extra = np.zeros(n_segments, dtype=int)
    counts = extra + endpoints

    points = []
    for i in range(n_segments):
        t = np.linspace(0.0, 1.0, counts[i])[:, None]
        points.append(segments[i, 0] + t * (segments[i, 1] - segments[i, 0]))
    return np.concatenate(points, axis=0).astype(np.float32)


def sample_surface_with_features(
    mesh: trimesh.Trimesh,
    num_samples: int = NUM_SURFACE_SAMPLES,
    normalize: bool = True,
    in_feat: int = NUM_ATTRIBUTES,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw area-weighted surface samples and their attributes.

    Args:
        mesh: The mesh to sample.
        num_samples: Number of samples.
        normalize: Map the mesh to the unit cube first. Pass False only for a mesh that is
            already in that frame.
        in_feat: 5 for the full attributes, or 0 for positions only.

    Returns:
        ``(points, features)``, float32 arrays of shape ``(num_samples, 3)`` and
        ``(num_samples, in_feat)``. The feature columns are ``[normal_x, normal_y, normal_z,
        sharpness, edge_distance]``. The edge distance is 1 for a mesh without sharp edges.
    """
    if in_feat not in (0, NUM_ATTRIBUTES):
        raise ValueError(f"in_feat must be 0 or {NUM_ATTRIBUTES}, got {in_feat}")
    m = normalize_to_unit_cube(mesh) if normalize else mesh
    points, face_ids = trimesh.sample.sample_surface(m, num_samples)
    if in_feat == 0:
        return points.astype(np.float32), np.zeros((len(points), 0), dtype=np.float32)

    normals = m.face_normals[face_ids]
    sharpness = face_dihedral_sharpness(m)[face_ids][:, None]
    segments = sharp_edge_segments(m)
    if segments is None:
        edge_distance = np.full((num_samples, 1), 1.0, dtype=np.float32)
    else:
        edge_points = sample_segments(segments, max_total=EDGE_SAMPLE_BUDGET)
        edge_distance = cKDTree(edge_points).query(points)[0][:, None].astype(np.float32)
    features = np.concatenate([normals, sharpness, edge_distance], axis=1).astype(np.float32)
    return points.astype(np.float32), features


def sample_occupancy_queries(
    mesh: trimesh.Trimesh,
    n_near: int = 2048,
    n_uniform: int = 2048,
    near_sigma: float = 0.02,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw occupancy query points of a watertight mesh and their inside/outside labels.

    The near-surface queries are surface samples with a Gaussian offset of scale ``near_sigma``.
    The uniform queries fill [-0.6, 0.6]^3, a margin around the unit cube.

    Returns:
        ``(queries, labels)``, float32 arrays of shape ``(n_near + n_uniform, 3)`` and
        ``(n_near + n_uniform,)``. The label is 1 inside the solid.
    """
    m = normalize_to_unit_cube(mesh) if normalize else mesh
    if not m.is_watertight:
        raise ValueError("mesh is not watertight; occupancy labels are undefined")
    surface, _ = trimesh.sample.sample_surface(m, n_near)
    near = surface + np.random.randn(n_near, 3) * near_sigma
    uniform = np.random.uniform(-0.6, 0.6, size=(n_uniform, 3))
    queries = np.concatenate([near, uniform], axis=0).astype(np.float32)
    labels = mesh_contains(m, queries).astype(np.float32)
    return queries, labels


def remesh_augment(mesh: trimesh.Trimesh, mode: str = "identity") -> trimesh.Trimesh:
    """Return ``mesh`` unchanged (``"identity"``) or midpoint-subdivided (``"subdivide"``).

    Subdivision changes the triangulation but not the surface, so it teaches the tokenizer to
    ignore the tessellation density.
    """
    if mode == "identity":
        return mesh
    if mode == "subdivide":
        return mesh.subdivide()
    raise ValueError(f"unknown remesh mode {mode!r}")
