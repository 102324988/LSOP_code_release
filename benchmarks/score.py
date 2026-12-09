"""Score a PLY against an independent reference with a fixed observed region."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.spatial import cKDTree
import trimesh

from reconstruction.scene import digest


def observed(points, center, radius, mask=None, plane=None):
    valid = np.linalg.norm(points - center, axis=1) <= radius
    if mask is not None:
        grid = mask["ObsMask"]
        coordinates = np.rint((points - mask["BB"].reshape(2, 3)[0]) / mask["Res"].item()).astype(np.int64)
        indices = np.flatnonzero(valid & ((coordinates >= 0) & (coordinates < grid.shape)).all(axis=1))
        valid[:] = False
        valid[indices] = grid[tuple(coordinates[indices].T)] != 0
    if plane is not None:
        valid &= points @ plane[:3] + plane[3] > 0
    return points[valid]


def distances(points, reference):
    return cKDTree(reference).query(points)[0]


def observe_score(points, reference, tolerance, cap):
    if not len(reference):
        raise ValueError("The reference evaluation region is empty")
    accuracy = distances(points, reference) if len(points) else np.array([np.inf])
    completeness = distances(reference, points)
    precision = float((accuracy <= tolerance).mean())
    recall = float((completeness <= tolerance).mean())
    return {"accuracy_mm": float(np.minimum(accuracy, cap).mean()),
            "completeness_mm": float(np.minimum(completeness, cap).mean()),
            "precision": precision, "recall": recall,
            "f_score": 2 * precision * recall / max(precision + recall, 1e-15),
            "evaluated_predictions": len(points), "evaluated_reference": len(reference)}


def ply_points(path, sample=None):
    data = trimesh.load(path, process=False)
    if sample and isinstance(data, trimesh.Trimesh):
        return trimesh.sample.sample_surface(data, sample, seed=260823206)[0]
    points = np.asarray(data.vertices, dtype=np.float64)
    if points.shape != (len(points), 3) or not np.isfinite(points).all():
        raise ValueError(f"Non-finite or malformed PLY vertices in {path}")
    return points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--obs-mask", type=Path)
    parser.add_argument("--plane", type=Path)
    parser.add_argument("--sample-mesh", type=int)
    parser.add_argument("--reference-units", choices=("m", "mm"))
    parser.add_argument("--threshold-mm", type=float, default=4.)
    parser.add_argument("--cap-mm", type=float, default=20.)
    args = parser.parse_args()
    if not 0 < args.threshold_mm <= args.cap_mm or (args.sample_mesh is not None and args.sample_mesh < 1):
        parser.error("Choose a positive threshold, cap and mesh sample size")
    scene = json.loads(args.scene.read_text(encoding="utf-8-sig"))
    run = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
    cloud = args.run / "cloud.ply"
    if digest(cloud) != run["cloud_sha256"] or digest(args.scene) != run["input_sha256"]:
        raise ValueError("Scene or PLY does not match the run record")
    scale_mm = {"m": 1000., "mm": 1.}
    mask = loadmat(args.obs_mask) if args.obs_mask else None
    plane = loadmat(args.plane)["P"].reshape(4) if args.plane else None
    scene_units = scene["world_units"]
    factor = scale_mm[scene_units]
    reference_factor = scale_mm[args.reference_units or scene_units] / factor
    if factor != 1 and (mask is not None or plane is not None):
        raise ValueError("DTU observation mask and ground-plane inputs use millimetres")
    center, radius = np.asarray(scene["object_center"]), scene["object_scale"] * 1.18
    target = observed(ply_points(args.reference, args.sample_mesh) * reference_factor, center, radius, mask, plane)
    points = observed(ply_points(cloud), center, radius, mask, plane)
    report = observe_score(points * factor, target * factor, args.threshold_mm, args.cap_mm)
    report.update(scene=scene.get("scene", args.scene.parent.name), method=run["method"],
                  point_count=run["point_count"], threshold_mm=args.threshold_mm, cap_mm=args.cap_mm,
                  empty_after_crop=not len(points), cloud_sha256=run["cloud_sha256"],
                  reference_sha256=digest(args.reference), elapsed_seconds=run["elapsed_seconds"],
                  timing_scope=run.get("timing_scope", "one_arm"),
                  peak_torch_cuda_bytes=run.get("peak_torch_cuda_bytes"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
