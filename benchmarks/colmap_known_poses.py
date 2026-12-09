"""Run standalone COLMAP PatchMatch and fusion with frozen known poses."""
import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import trimesh

from reconstruction.scene import digest, load_scene, write_ply


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--colmap", required=True, type=Path)
    args = parser.parse_args()
    executable = args.colmap.resolve(strict=True)
    info, views, center, scale, inputs = load_scene(args.manifest)
    start = perf_counter()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for folder in ("input", "known"):
        (output / folder).mkdir()
    cameras, images, depths = [], [], []
    for idx, (row, view) in enumerate(zip(info["views"], views, strict=True), 1):
        # The existing scene reader applies identical calibrated crops to all methods.
        name = f"view-{idx:03}.png"
        Image.fromarray(view.rgb).save(output / "input" / name)
        world_to_camera = np.asarray(row["world_to_camera"])
        quaternion = Rotation.from_matrix(world_to_camera[:3, :3]).as_quat(scalar_first=True)
        t = world_to_camera[:3, 3]
        fx, fy, cx, cy = 2 * view.intrinsic[0, 0], 2 * view.intrinsic[1, 1], 2 * view.intrinsic[0, 2], 2 * view.intrinsic[1, 2]
        cameras.append(f"{idx} PINHOLE 320 240 {fx} {fy} {cx} {cy}")
        images.append(f"{idx} {' '.join(map(str, [*quaternion, *t]))} {idx} {name}\n")
        depths.append((view.rotation @ -view.position)[2] * scale)
    for file, lines in (("cameras.txt", cameras), ("images.txt", images), ("points3D.txt", [])):
        (output / "known" / file).write_text("\n".join(lines) + "\n", encoding="ascii")
    directions = np.stack([v.position / np.linalg.norm(v.position) for v in views])
    angles = np.degrees(np.arccos(np.clip(directions @ directions.T, -1., 1.)))
    patch = []
    for i, row in enumerate(angles):
        sources = sorted((j for j in range(len(views)) if i != j),
                         key=lambda j: (not 8. <= row[j] <= 65., abs(row[j] - 24.), j))[:3]
        patch.extend([f"view-{i + 1:03}.png", ", ".join(f"view-{j + 1:03}.png" for j in sources)])
    low = max(.07 * scale, min(depths) - 1.28 * scale)
    high = max(depths) + 1.28 * scale
    with (output / "colmap.log").open("w", encoding="utf-8") as log:
        def launch(*args):
            subprocess.run([str(executable), *args], cwd=output, check=True, stdout=log, stderr=log)

        launch("image_undistorter", "--image_path", "input", "--input_path", "known", "--output_path", "dense")
        stereo = output / "dense/stereo"
        (stereo / "patch-match.cfg").write_text("\n".join(patch) + "\n", encoding="ascii")
        launch("patch_match_stereo", "--workspace_path", "dense", "--PatchMatchStereo.depth_min", str(low),
               "--PatchMatchStereo.depth_max", str(high), "--PatchMatchStereo.geom_consistency", "1")
        launch("stereo_fusion", "--workspace_path", "dense", "--input_type", "geometric", "--output_path",
               "fused.ply", "--StereoFusion.min_num_pixels", "1")
    points = np.asarray(trimesh.load(output / "fused.ply", process=False).vertices)
    normalized = (points - center) / scale
    visible = np.zeros(len(points), dtype=np.int32)
    in_mask = np.zeros_like(visible)
    for view in views:
        y, x, _, in_frame = view.project(normalized)
        visible += in_frame
        in_mask += in_frame & view.mask[y, x]
    # Apply the same input masks to the COLMAP cloud, using two foreground views when available.
    inside = (in_mask >= 2) & (2 * in_mask >= visible) & (np.linalg.norm(normalized, axis=1) <= 1.6)
    points = points[inside]
    cloud = output / "cloud.ply"
    write_ply(cloud, points, info["world_units"])
    record = {"method": "colmap", "point_count": len(points), "world_units": info["world_units"],
              "elapsed_seconds": perf_counter() - start, "peak_cuda_bytes": None,
              "input_sha256": digest(args.manifest), "images": inputs, "executable_sha256": digest(executable),
              "cloud_sha256": digest(cloud)}
    (output / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"colmap: {len(points)} vertices in {cloud}", flush=True)


if __name__ == "__main__":
    main()
