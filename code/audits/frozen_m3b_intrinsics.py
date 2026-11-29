
"""Swap the focal length in the frozen M3b projection with unchanged images."""
import hashlib

import numpy as np
import torch
from scipy.spatial import cKDTree
import trimesh

from archive_inputs import Renders, teacher
from audit_paths import E0, HERE, REPO, TEST_MESHES, read_json, splits, write_json
from d8_train_full import IMG_T, ray_encodings
from independent_geometry import D5, surface
from m3b_train_preray import Model, load_from_d8, ray_pixel_grid


AXIS = np.linspace(0, 1, 96, dtype=np.float32)
OPENGL_TO_CV = np.diag([1., -1., -1.])


def grid(meta, poses, directions, square_pixels, camera_records):
    cam = meta["meta"]
    k = (cam["fy"] if square_pixels else cam["fx"], cam["fy"], cam["cx"], cam["cy"])
    projections = []
    for pose in poses:
        camera = camera_records[pose["name"]]
        rotation = np.asarray(camera["rotation"])
        translation = np.asarray(camera["position"])
        expected = OPENGL_TO_CV @ np.asarray(pose["R_gl"]).T
        if not np.allclose(rotation, expected, atol=1e-5) or not np.allclose(translation, -expected @ np.asarray(pose["t"]), atol=1e-5):
            raise ValueError(f"Archived camera differs from original pose: {pose['name']}")
        projections.append(ray_pixel_grid(directions, k, rotation, translation))
    return np.stack(projections, axis=1)


def scan_index(name):
    source = trimesh.load(TEST_MESHES / (name + ".glb"), force="mesh")
    info = read_json(D5 / name / "meta.json")
    center = source.bounds.mean(axis=0)
    if not np.allclose(center, info["bbox_center"], atol=1e-5, rtol=0):
        raise ValueError(f"Unexpected canonical origin for {name}")
    scale = 1 / np.linalg.norm(source.vertices - center, axis=1).max()
    if not np.isclose(scale, info["scale"], rtol=1e-5):
        raise ValueError(f"Unexpected canonical scale for {name}")
    seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
    points = (surface(source, np.random.default_rng(seed)) - center) * scale
    return points, cKDTree(points)


def chamfer(points, scan):
    reference, tree = scan
    return float((tree.query(points)[0].mean() + cKDTree(points).query(reference)[0].mean()) / 2)


def scores(profile, directions, covered, peak, rmax, scan):
    depth = profile @ AXIS / np.maximum(profile.sum(-1), 1e-8)
    result = {"teacher_depth": float(np.median(np.abs(depth[covered] - peak[covered] / rmax)))}
    if scan is not None:
        radius = rmax * depth
        valid = covered & (radius >= .02) & (radius < rmax)
        result["scan_chamfer_teacher_support"] = chamfer(directions[valid] * radius[valid,None], scan)
    return result


def paired(rows):
    rng = np.random.default_rng(260823206)
    out = {}
    idx = rng.integers(0, len(rows), size=(30000, len(rows)))
    for metric in next(iter(rows.values()))["historical"]:
        a = np.array([r["historical"][metric] for r in rows.values()])
        b = np.array([r["square_pixel"][metric] for r in rows.values()])
        delta = b-a
        out[metric] = {
            "historical_median": float(np.median(a)),
            "square_pixel_median": float(np.median(b)),
            "median_paired_delta": float(np.median(delta)),
            "ci95": np.quantile(np.median(delta[idx], axis=1), [.025,.975]).tolist(),
        }
    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    pe, direction_tensor = ray_encodings()
    pe = pe.to(device)
    directions = direction_tensor.numpy()
    model = Model(rdim=128)
    load_from_d8(model, REPO / "weights" / "d8_mean_pool_model.pt")
    state = torch.load(REPO / "weights" / "m3b_v2_gamma1.5_head.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(state, strict=False)
    model = model.to(device).eval()
    out = {}
    with Renders() as source, torch.inference_mode():
        split_names = splits()
        for split in ("val", "test"):
            names = split_names[split]
            provenance = source.source_counts(names)
            if any(name not in source.names for name in names) or provenance["rerendered"]:
                raise RuntimeError(f"Missing original images for {split}")
            rows = {}
            archive_delta = []
            for index, name in enumerate(names, 1):
                meta, poses, photos = source.views(name)
                archive_camera = read_json(E0 / "output" / "gso_pilot" / name / "cameras.json")
                camera_records = {c["img_name"]: c for c in archive_camera}
                assert np.isclose(camera_records[poses[0]["name"]]["fx"],meta["meta"]["fx"])
                images = torch.stack([IMG_T(photo) for photo in photos])[None].to(device)
                az, el = (np.array([v[key] for v in poses]) for key in ("az","el"))
                features = torch.tensor(np.stack([np.sin(az),np.cos(az),np.sin(el),np.cos(el)],axis=-1), dtype=torch.float32, device=device)[None]
                _, coverage, peak, rmax = teacher(name)
                covered = coverage >= .02
                scan = scan_index(name) if split == "test" else None
                both = {}
                for label, correction in (("historical",False), ("square_pixel",True)):
                    projection = torch.from_numpy(grid(meta, poses, directions, correction, camera_records))[None].to(device)
                    profile = model(images, features, pe, projection).sigmoid()[0].cpu().numpy()
                    both[label] = scores(profile, directions, covered, peak, rmax, scan)
                    if not correction:
                        path = E0 / ("m3b_preray_sg15_" + split) / "profiles" / (name + "_prof.npy")
                        archived = np.load(path).reshape(profile.shape)
                        archive_delta.append(float(np.abs(archived - profile).mean()))
                rows[name] = both
                if index % 15 == 0:
                    print(split,index,flush=True)
            print(split,"archive profile mae",np.median(archive_delta),max(archive_delta),flush=True)
            out[split] = {"n":len(rows),"provenance":provenance,"checkpoint":"m3b_v2_gamma1.5_head.pt",
                          "median_per_object_profile_mae_to_archive":float(np.median(archive_delta)),
                          "max_per_object_profile_mae_to_archive":max(archive_delta),
                          "summary":paired(rows),"per_object":rows}
            print(split,out[split]["summary"],flush=True)
            write_json(HERE / "frozen_m3b_intrinsics.json",out)


if __name__ == "__main__":
    main()
