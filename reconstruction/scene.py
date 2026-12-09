"""Read calibrated object images and preserve their world coordinates."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


WIDTH, HEIGHT = 160, 120


@dataclass
class View:
    rotation: np.ndarray
    position: np.ndarray
    intrinsic: np.ndarray
    rgb: np.ndarray
    mask: np.ndarray

    def project(self, points):
        camera = (points - self.position) @ self.rotation.T
        pixels = camera @ self.intrinsic.T
        with np.errstate(divide="ignore", invalid="ignore"):
            u = pixels[:, 0] / camera[:, 2]
            v = pixels[:, 1] / camera[:, 2]
        inside = (camera[:, 2] > 0) & (u >= 0) & (u < WIDTH) & (v >= 0) & (v < HEIGHT)
        x = np.where(inside, u, 0).astype(np.intp)
        y = np.where(inside, v, 0).astype(np.intp)
        return y, x, camera[:, 2], inside

    def backproject(self, depth):
        y, x = np.nonzero(np.isfinite(depth))
        pixels = np.column_stack((x + .5, y + .5, np.ones(len(x))))
        directions = pixels @ np.linalg.inv(self.intrinsic).T @ self.rotation
        return (self.position + directions * depth[y, x, None]).astype(np.float32), y, x


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_scene(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data.get("schema") != 1 or data.get("world_units") not in ("m", "mm"):
        raise ValueError("Expected schema 1 and world_units m or mm")
    center = np.asarray(data["object_center"], dtype=np.float64)
    scale = float(data["object_scale"])
    if center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a finite object center and positive object scale")
    if len(data["views"]) < 4:
        raise ValueError("At least four distinct, calibrated views are required")
    views, inputs = [], []
    for row in data["views"]:
        rgb_path, mask_path = (path.parent / row[k] for k in ("rgb", "mask"))
        rgb = cv2.imdecode(np.fromfile(rgb_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        mask = cv2.imdecode(np.fromfile(mask_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if rgb is None or mask is None or mask.shape != rgb.shape[:2] or not mask.any():
            raise ValueError(f"Expected a nonempty mask matching {rgb_path}")
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        k = np.asarray(row["intrinsics"], dtype=np.float64)
        pose = np.asarray(row["world_to_camera"], dtype=np.float64)
        if (k.shape != (3, 3) or not np.isfinite(k).all() or (k[0, 0] <= 0 or k[1, 1] <= 0)
                or not np.allclose(k[2], [0, 0, 1]) or not np.allclose([k[0, 1], k[1, 0]], 0)):
            raise ValueError(f"Expected undistorted pinhole intrinsics for {rgb_path}")
        if (pose.shape != (4, 4) or not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0, 0, 0, 1])):
            raise ValueError(f"Expected a 4x4 world-to-camera matrix for {rgb_path}")
        rotation, translation = pose[:3, :3], pose[:3, 3]
        if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5)):
            raise ValueError(f"Expected an orthonormal proper rotation for {rgb_path}")
        position = (-rotation.T @ translation - center) / scale
        if (rotation @ -position)[2] <= 0:
            raise ValueError(f"Object center is behind the camera for {rgb_path}")
        if row.get("prepared_crop", False):
            if rgb.shape[:2] != (2 * HEIGHT, 2 * WIDTH):
                raise ValueError("Prepared crops must be 320x240")
            affine = np.eye(3)
        else:
            x, y, width, height = cv2.boundingRect((mask > 0).astype(np.uint8))
            sy = HEIGHT / max(1.68 * height, 1.68 * width * HEIGHT / WIDTH)
            sx = sy * k[1, 1] / k[0, 0]
            affine = np.array([[2 * sx, 0, WIDTH - 2 * sx * (x + width / 2)],
                               [0, 2 * sy, HEIGHT - 2 * sy * (y + height / 2)], [0, 0, 1]])
            rgb = cv2.warpAffine(rgb, affine[:2], (2 * WIDTH, 2 * HEIGHT),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            mask = cv2.warpAffine(mask, affine[:2], (2 * WIDTH, 2 * HEIGHT), flags=cv2.INTER_NEAREST)
        intrinsics = np.diag([.5, .5, 1.]) @ affine @ k
        low_mask = cv2.resize((mask > 0).astype(np.uint8) * 255, (WIDTH, HEIGHT),
                              interpolation=cv2.INTER_AREA) > 0
        views.append(View(rotation, position, intrinsics, rgb, low_mask))
        inputs.append({"rgb": digest(rgb_path), "mask": digest(mask_path)})
    if len({row["rgb"] for row in inputs}) != len(inputs):
        raise ValueError("RGB view list contains repeated images")
    return data, views, center, scale, inputs


def write_ply(path, xyz, unit):
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("PLY vertices must be finite XYZ coordinates")
    with path.open("wb") as stream:
        stream.write(("ply\nformat binary_little_endian 1.0\n"
                      f"comment world_units {unit}\n"
                      f"element vertex {len(xyz)}\nproperty float x\nproperty float y\n"
                      "property float z\nend_header\n").encode("ascii"))
        stream.write(np.asarray(xyz, dtype="<f4").tobytes())
