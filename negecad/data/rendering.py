"""Rendered views for the image input, with PyTorch3D.

The views follow the render protocol of cadrille, which uses Open3D: four views of a yellow
mesh on a white background, rendered at 500 px and reduced to ``img_size`` with anti-aliasing.
Each view gets a 3 px black border, and the four views form a 2 x 2 grid. PyTorch3D renders on
a headless GPU without an OpenGL stack.
"""

from collections.abc import Sequence

import numpy as np
import skimage.transform
import torch
from PIL import Image, ImageOps
from torch.utils.data import get_worker_info

VIEW_DIRECTIONS = [[1, 1, 1], [-1, -1, -1], [-1, 1, -1], [1, -1, 1]]
CAMERA_DISTANCE = -0.9
LOOK_AT = (0.5, 0.5, 0.5)
MESH_COLOR = (1.0, 1.0, 0.533)
BORDER_PX = 3


def supersample_size(img_size: int) -> int:
    """The render resolution before anti-aliasing: 500 px for a 128 px view."""
    return img_size * 500 // 128


def _render_device() -> torch.device:
    # A forked DataLoader worker cannot initialize CUDA, so it renders on the CPU.
    if torch.cuda.is_available() and get_worker_info() is None:
        return torch.device("cuda")
    return torch.device("cpu")


def render_views(
    vertices: np.ndarray,
    faces: np.ndarray,
    fronts: Sequence[Sequence[float]],
    camera_distance: float,
    img_size: int,
    color: tuple[float, float, float] = MESH_COLOR,
    supersample: int = 500,
) -> list[np.ndarray]:
    """Render one shaded view of the mesh for each direction in ``fronts``.

    Args:
        vertices: ``(V, 3)`` vertex array in the render frame (the unit cube ``[0, 1]^3``).
        faces: ``(F, 3)`` face index array.
        fronts: View directions. The camera sits at ``LOOK_AT + front * camera_distance``.
        camera_distance: Signed camera offset along each direction.
        img_size: Side of the output images in pixels.
        color: RGB color of the mesh.
        supersample: Render side before the anti-aliased reduction to ``img_size``.

    Returns:
        A list of ``(img_size, img_size, 3)`` uint8 arrays.
    """
    from pytorch3d.renderer import (
        BlendParams,
        FoVPerspectiveCameras,
        MeshRasterizer,
        MeshRenderer,
        PointLights,
        RasterizationSettings,
        SoftPhongShader,
        TexturesVertex,
        look_at_view_transform,
    )
    from pytorch3d.structures import Meshes

    device = _render_device()
    render_size = supersample if supersample and supersample > img_size else img_size
    verts = torch.as_tensor(np.asarray(vertices), dtype=torch.float32, device=device)
    faces_t = torch.as_tensor(np.asarray(faces), dtype=torch.int64, device=device)
    texture = torch.tensor(color, dtype=torch.float32, device=device).expand(verts.shape[0], 3)
    mesh = Meshes(verts=[verts], faces=[faces_t], textures=TexturesVertex([texture]))
    at = torch.tensor([LOOK_AT], dtype=torch.float32, device=device)
    # The face limit per bin follows the mesh size, so that no face of a dense mesh is dropped.
    raster = RasterizationSettings(
        image_size=render_size,
        blur_radius=0.0,
        faces_per_pixel=1,
        max_faces_per_bin=max(10000, int(faces_t.shape[0])),
    )
    blend = BlendParams(background_color=(1.0, 1.0, 1.0))

    images = []
    for front in fronts:
        eye = (at[0] + torch.tensor(front, dtype=torch.float32, device=device) * camera_distance)[
            None
        ]
        # up = -Y gives the same image orientation as the Open3D camera of cadrille.
        R, T = look_at_view_transform(eye=eye, at=at, up=((0.0, -1.0, 0.0),), device=device)
        cameras = FoVPerspectiveCameras(device=device, R=R, T=T, fov=60.0)
        lights = PointLights(device=device, location=eye)
        renderer = MeshRenderer(
            rasterizer=MeshRasterizer(cameras=cameras, raster_settings=raster),
            shader=SoftPhongShader(
                device=device, cameras=cameras, lights=lights, blend_params=blend
            ),
        )
        image = renderer(mesh)[0, ..., :3].clamp(0.0, 1.0).detach().cpu().numpy()
        image = (image * 255).astype(np.uint8)
        if render_size != img_size:
            image = skimage.transform.resize(
                image,
                output_shape=(img_size, img_size),
                order=2,
                anti_aliasing=True,
                preserve_range=True,
            ).astype(np.uint8)
        images.append(image)
    return images


def render_view_grid(
    vertices: np.ndarray, faces: np.ndarray, img_size: int, num_imgs: int = 4
) -> Image.Image:
    """Render the canonical views and combine them into one PIL image.

    ``num_imgs`` = 1 gives the first view, 2 gives two views side by side and 4 gives a 2 x 2
    grid.
    """
    arrays = render_views(
        vertices,
        faces,
        VIEW_DIRECTIONS,
        camera_distance=CAMERA_DISTANCE,
        img_size=img_size,
        supersample=supersample_size(img_size),
    )
    views = [
        np.array(ImageOps.expand(Image.fromarray(a), border=BORDER_PX, fill="black"))
        for a in arrays
    ]
    if num_imgs == 1:
        return Image.fromarray(views[0])
    if num_imgs == 2:
        return Image.fromarray(np.hstack((views[0], views[1])))
    if num_imgs == 4:
        return Image.fromarray(
            np.vstack((np.hstack((views[0], views[1])), np.hstack((views[2], views[3]))))
        )
    raise ValueError(f"num_imgs must be 1, 2 or 4, got {num_imgs}")
