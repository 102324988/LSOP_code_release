"""Generate a licensed-by-repository calibrated example and independent analytic reference."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from reconstruction.scene import write_ply


def camera(azimuth, elevation):
    az, el = np.deg2rad([azimuth, elevation])
    center = .34 * np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
    forward = -center / np.linalg.norm(center)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    rotation = np.stack((right, np.cross(forward, right), forward))
    return center, rotation


def render(center, rotation, intrinsic, width, height, radii, waves):
    y, x = np.mgrid[:height, :width]
    pixels = np.stack((x + .5, y + .5, np.ones_like(x)), axis=-1)
    ray = pixels @ np.linalg.inv(intrinsic).T @ rotation
    local_ray = ray / radii
    local_center = center / radii
    a = (local_ray**2).sum(axis=-1)
    b = local_ray @ local_center
    c = (local_center**2).sum() - 1.
    discriminant = b**2 - a * c
    mask = discriminant >= 0
    depth = (-b[mask] - np.sqrt(discriminant[mask])) / a[mask]
    points = center + ray[mask] * depth[:, None]
    normals = points / radii**2
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    phase = points @ waves.T
    colors = .50 + .18 * np.sin(phase[:, :3]) + .13 * np.cos(phase[:, 3:6]) + .10 * np.sin(phase[:, 6:])
    colors *= (.82 + .18 * (normals @ np.array([.36, -.48, .80])).clip(0.))[:, None]
    image = np.full((height, width, 3), 21, dtype=np.uint8)
    image[mask] = np.uint8(255 * colors.clip(0, 1))
    return image, mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    path = args.destination
    path.mkdir(parents=True, exist_ok=False)
    intrinsic = np.array([[334., 0, 201.], [0, 331., 146.], [0, 0, 1.]])
    radii = np.array([.082, .065, .092])
    rng = np.random.default_rng(260823206)
    waves = rng.normal(size=(9, 3))
    waves *= np.linspace(85., 280., len(waves))[:, None]
    views = []
    for i, azimuth in enumerate((0, 25, 50, 75, 100, 125, 145, 170, 190, 215, 230, 255, 270, 295, 310, 335)):
        center, rotation = camera(azimuth, 15 + 8 * np.sin(np.deg2rad(2 * azimuth)))
        rgb, mask = render(center, rotation, intrinsic, 400, 288, radii, waves)
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = -rotation @ center
        rgb_name, mask_name = f"rgb-{i:02}.png", f"mask-{i:02}.png"
        Image.fromarray(rgb).save(path / rgb_name)
        Image.fromarray(np.uint8(mask) * 255).save(path / mask_name)
        views.append({"rgb": rgb_name, "mask": mask_name, "intrinsics": intrinsic.tolist(),
                      "world_to_camera": pose.tolist()})
    scene = {"schema": 1, "scene": "analytic_ellipsoid", "world_units": "m", "object_center": [0, 0, 0],
             "object_scale": .1, "world_up": [0, 0, 1], "views": views,
             "supplemental_pairs": [[i, i + 1] for i in range(4, 16, 2)]}
    (path / "scene.json").write_text(json.dumps(scene, indent=2) + "\n", encoding="utf-8")
    n = 50000
    z = 1. - (2 * np.arange(n) + 1.) / n
    theta = (np.sqrt(5.) - 1.) * np.pi * np.arange(n)
    r = np.sqrt(1. - z**2)
    write_ply(path / "reference.ply", np.column_stack((r * np.cos(theta), r * np.sin(theta), z)) * radii, "m")


if __name__ == "__main__":
    main()
