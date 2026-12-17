# Derived from cadrille (https://github.com/col14m/cadrille), Apache License 2.0.
# Modified by the NeGECAD authors. See NOTICE.
"""Point-cloud input: area-weighted surface samples reduced by farthest-point sampling."""

import numpy as np
import torch
import trimesh

NUM_PRE_POINTS = 8192  # surface samples before farthest-point sampling


def sample_point_cloud(
    mesh: trimesh.Trimesh, n_points: int, n_pre_points: int = NUM_PRE_POINTS
) -> np.ndarray:
    """Return ``n_points`` xyz points of ``mesh`` as a float64 array of shape ``(n_points, 3)``.

    The surface sampling uses the global NumPy random state. Farthest-point sampling starts at
    the first sample, so it adds no randomness.
    """
    from pytorch3d.ops import sample_farthest_points

    vertices, _ = trimesh.sample.sample_surface(mesh, n_pre_points)
    _, ids = sample_farthest_points(torch.tensor(vertices).unsqueeze(0), K=n_points)
    return np.asarray(vertices[ids[0].numpy()])
