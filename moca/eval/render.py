"""Preview image of placed fragment meshes, rasterised with PyTorch3D.

demo.py uses it to draw its three scenes (input, output, output_spread) side by side.
The triangles of the meshes are drawn, not point samples. Scenes are in metres with
y up; every fragment has one colour. Shading is flat and two-sided, so open fragments
look the same from inside and outside, and the scene casts a soft shadow on its floor.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

BACKGROUND = (1.0, 1.0, 1.0)
LIGHT = (0.45, 1.0, 0.55)        # direction towards the key light (y up)


def render_scene(verts: list[np.ndarray], faces: list[np.ndarray], colors: np.ndarray, device: torch.device,
                 *, size: int = 800, supersample: int = 2, elev: float = 28.0, fov: float = 26.0) -> np.ndarray:
    """One square image ``(size, size, 3)`` uint8 of the fragments.

    verts, faces: per fragment ``(V_i, 3)`` float and ``(F_i, 3)`` int arrays.
    colors: ``(P, 3)`` uint8, one colour per fragment.
    The camera looks down at `elev` degrees across the shorter side of the scene and is
    moved back until everything, shadow included, is in view."""
    from pytorch3d.renderer import FoVPerspectiveCameras, MeshRasterizer, RasterizationSettings, look_at_view_transform
    from pytorch3d.structures import Meshes

    offsets = np.concatenate([[0], np.cumsum([len(v) for v in verts])[:-1]])
    V = torch.as_tensor(np.concatenate(verts, axis=0), dtype=torch.float32, device=device)
    F = torch.as_tensor(np.concatenate([np.asarray(f) + o for f, o in zip(faces, offsets)], axis=0),
                        dtype=torch.int64, device=device)
    face_rgb = torch.as_tensor(np.concatenate([np.tile(c, (len(f), 1)) for f, c in zip(faces, colors)], axis=0),
                               dtype=torch.float32, device=device) / 255.0
    light = torch.nn.functional.normalize(torch.tensor(LIGHT, dtype=torch.float32, device=device), dim=0)

    # Shadow: the mesh projected along the light onto the floor under the lowest point.
    lo, hi = V.min(dim=0).values, V.max(dim=0).values
    V_shadow = V - light * ((V[:, 1:2] - lo[1]) / light[1])

    # Camera: across the shorter horizontal side, as close as the scene allows.
    centre = 0.5 * (lo + hi)
    azim = 25.0 if float(hi[0] - lo[0]) >= float(hi[2] - lo[2]) else 115.0
    fit = torch.cat([V, V_shadow], dim=0)
    dist = float((hi - lo).norm()) / (2.0 * np.sin(np.radians(fov / 2.0))) + 1e-6
    for _ in range(3):
        R, T = look_at_view_transform(dist=dist, elev=elev, azim=azim, at=centre[None], device=device)
        cameras = FoVPerspectiveCameras(R=R, T=T, fov=fov, znear=0.05 * dist, zfar=20.0 * dist, device=device)
        reach = float(cameras.transform_points_ndc(fit)[:, :2].abs().max())
        if abs(reach - 0.92) < 0.01:
            break
        dist *= reach / 0.92

    side = int(size) * int(supersample)
    settings = RasterizationSettings(image_size=side, blur_radius=0.0, faces_per_pixel=1, bin_size=None,
                                     max_faces_per_bin=int(F.shape[0]), cull_backfaces=False)
    rasterizer = MeshRasterizer(cameras=cameras, raster_settings=settings)
    hit = rasterizer(Meshes(verts=[V], faces=[F])).pix_to_face[0, ..., 0]                 # (side, side), -1 = empty
    shadow = (rasterizer(Meshes(verts=[V_shadow], faces=[F])).pix_to_face[0, ..., 0] >= 0).float()

    # Flat shading with the normal turned towards the camera: a key light and a headlight.
    tri = V[F]
    normal = torch.nn.functional.normalize(torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1), dim=1)
    to_camera = torch.nn.functional.normalize(cameras.get_camera_center()[0] - tri.mean(dim=1), dim=1)
    facing = (normal * to_camera).sum(dim=1)
    normal = torch.where(facing[:, None] < 0, -normal, normal)
    shade = 0.46 + 0.42 * (normal @ light).clamp(min=0.0) + 0.16 * facing.abs()
    face_color = (face_rgb * shade[:, None]).clamp(0.0, 1.0)

    kernel = 2 * max(1, side // 160) + 1
    shadow = torch.nn.functional.avg_pool2d(shadow[None, None], kernel, stride=1, padding=kernel // 2)[0, 0]
    image = torch.tensor(BACKGROUND, dtype=torch.float32, device=device) * (1.0 - 0.22 * shadow[..., None])
    covered = hit >= 0
    image[covered] = face_color[hit[covered]]
    image = torch.nn.functional.avg_pool2d(image.permute(2, 0, 1)[None], int(supersample))[0].permute(1, 2, 0)
    return (image.clamp(0.0, 1.0) * 255.0).round().byte().cpu().numpy()


def write_preview(path: Path, panels: list[tuple[str, list[np.ndarray], list[np.ndarray], np.ndarray]],
                  device: torch.device, *, size: int = 800) -> None:
    """Render every panel ``(title, verts, faces, colors)`` and save them side by side."""
    from PIL import Image, ImageDraw, ImageFont

    gap = size // 40
    sheet = Image.new("RGB", (len(panels) * size + (len(panels) - 1) * gap, size), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default(size=size // 32)
    except TypeError:                                   # Pillow < 10.1 has one fixed size
        font = ImageFont.load_default()
    for k, (title, verts, faces, colors) in enumerate(panels):
        left = k * (size + gap)
        sheet.paste(Image.fromarray(render_scene(verts, faces, colors, device, size=size)), (left, 0))
        draw.text((left + size // 40, size // 50), title, fill=(40, 40, 40), font=font)
    sheet.save(str(path))
