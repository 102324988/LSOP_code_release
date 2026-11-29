
"""Compare archived test predictions to the original GSO scans, with no alignment fitting."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
import struct
import time
from urllib.parse import quote

import numpy as np
import requests
from scipy.spatial import cKDTree

from audit_paths import E0 as DATA, HERE as ROOT, TEST_MESHES as MESHES, read_json, splits, write_json
D4 = DATA / "output" / "gso_d4"
D5 = DATA / "output" / "gso_d5"
NAMES = splits()["test"]
REVISION = "0499fa46dacafd32beb5ac52cb09acbfa2295767"
BASE = f"https://huggingface.co/datasets/WalkerCH/stream3d/resolve/{REVISION}/GSO/"


def glb(path):
    with path.open("rb") as handle:
        header = handle.read(12)
    return len(header) == 12 and struct.unpack("<4sII", header) == (b"glTF", 2, path.stat().st_size)

def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def acquire(name, directory=MESHES, base=BASE, suffix='.partial'):
    path = directory / f"{name}.glb"
    url = base + quote(name, safe="") + "/model.glb"
    if path.is_file() and glb(path):
        return name, path.stat().st_size, sha(path), None
    temp = path.with_suffix(suffix)
    message = ""
    for attempt in range(3):
        try:
            with requests.get(url, params={"download": "true", "attempt": attempt}, timeout=(15, 50), stream=True) as response:
                response.raise_for_status()
                with temp.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=262144):
                        handle.write(chunk)
                origin = response.history[0] if response.history else response
                expected_hash = origin.headers.get("X-Linked-ETag", "").strip('"')
            if not glb(temp):
                raise ValueError("GLB header or size is invalid")
            digest = sha(temp)
            if re.fullmatch(r"[0-9a-fA-F]{64}", expected_hash) and expected_hash.lower() != digest:
                raise ValueError("Upstream SHA-256 mismatch")
            temp.replace(path)
            return name, path.stat().st_size, digest, None
        except requests.HTTPError as error:
            message = f"HTTP {error.response.status_code}"
        except (requests.RequestException, OSError, ValueError) as error:
            message = type(error).__name__
        temp.unlink(missing_ok=True)
        if attempt < 2:
            time.sleep(2 * (attempt + 1))
    return name, 0, None, message

def dirs():
    th = np.linspace(.001, np.pi - .001, 64)
    ph = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    ph, th = np.meshgrid(ph, th, indexing="ij")
    return np.stack((np.sin(th)*np.cos(ph), np.sin(th)*np.sin(ph), np.cos(th)), -1).reshape(-1, 3)

def surface(mesh, rng, points=20000):
    triangles = np.asarray(mesh.triangles, dtype=np.float64)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    if not np.isfinite(areas).all() or areas.sum() <= 0:
        raise ValueError("Invalid face areas")
    sel = rng.choice(len(triangles), points, p=areas / areas.sum())
    tri = triangles[sel]
    u = np.sqrt(rng.random(points))[:, None]
    v = rng.random(points)[:, None]
    return (1 - u) * tri[:, 0] + u*(1-v)*tri[:, 1] + u*v*tri[:, 2]

def evaluate(name, ray_dirs, trimesh):
    info = read_json(D5 / name / "meta.json")
    mesh = trimesh.load(MESHES / f"{name}.glb", force="mesh")
    center = mesh.bounds.mean(0)
    scale = 1.0 / np.linalg.norm(mesh.vertices - center, axis=1).max()
    if np.linalg.norm(center - np.asarray(info["bbox_center"])) > 1e-5 or not np.isclose(scale, info["scale"], rtol=1e-5):
        raise ValueError("Source mesh does not match the archived canonical transform")
    seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
    target = (surface(mesh, np.random.default_rng(seed)) - center) * scale
    target_tree = cKDTree(target)
    teacher = np.load(D4 / name / "profiles/coverage.npy").reshape(-1) >= .02
    out = {}
    models = {
        "D8": DATA / "d8_mean_pool_test" / f"{name}_prof.npy",
        "M3b_gamma15": DATA / "m3b_preray_sg15_test/profiles" / f"{name}_prof.npy",
    }
    for model, pred_path in models.items():
        p = np.load(pred_path).reshape(8192, 96)
        score = p.max(-1)
        cent = (p @ np.arange(96)) / np.maximum(p.sum(-1), 1e-8)
        radii = cent / 95 * info["rmax"]
        valid = (radii >= .02) & (radii < info["rmax"])
        for support, mask in {
            "teacher_coverage": teacher,
            "pred_peak_0.2": score >= .2,
            "pred_peak_0.3": score >= .3,
            "pred_peak_0.5": score >= .5,
        }.items():
            proc = valid & mask
            cloud = ray_dirs[proc] * radii[proc,None]
            if len(cloud) < 1:
                out[f"{model}/{support}"] = None
                continue
            pred_to_scan = target_tree.query(cloud)[0]
            scan_to_pred = cKDTree(cloud).query(target)[0]
            precision = (pred_to_scan <= .02).mean()
            recall = (scan_to_pred <= .02).mean()
            out[f"{model}/{support}"] = {
                "chamfer": float((pred_to_scan.mean() + scan_to_pred.mean()) / 2),
                "directed_p90": float(np.quantile(pred_to_scan, .9)),
                "precision_at_0.02": float(precision),
                "recall_at_0.02": float(recall),
                "f1_at_0.02": float(2 * precision * recall / max(precision + recall, 1e-12)),
                "pred_points": len(cloud),
            }
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.download:
        MESHES.mkdir(parents=True, exist_ok=True)
        rows = []
        with ThreadPoolExecutor(args.workers) as pool:
            for idx, row in enumerate(pool.map(acquire, NAMES), 1):
                rows.append(row)
                if idx % 10 == 0 or row[-1]:
                    print(f"{idx}/{len(NAMES)} checked", row[0] if row[-1] else "", row[-1] or "", flush=True)
        write_json(ROOT / "mesh_sources.json", {"revision": REVISION, "records": rows})
        print("Downloaded verified meshes:", sum(row[-1] is None for row in rows), flush=True)
        return
    import trimesh
    objects, omitted = {}, {}
    vector = dirs()
    for name in NAMES:
        try:
            objects[name] = evaluate(name, vector, trimesh)
        except (ValueError, OSError) as error:
            omitted[name] = str(error)
    if not objects:
        raise RuntimeError("No held-out meshes passed source and transform checks")
    keys = next(iter(objects.values())).keys()
    summary = {}
    for key in keys:
        rows = [item[key] for item in objects.values() if item[key] is not None]
        if rows:
            row = {metric: float(np.median([v[metric] for v in rows])) for metric in rows[0]}
            row["n_valid"] = len(rows)
            summary[key] = row
    paired = {}
    rng = np.random.default_rng(260823206)
    for support in ("teacher_coverage", "pred_peak_0.3"):
        names = ["D8/"+support, "M3b_gamma15/"+support]
        deltas = np.array([x[names[1]]["chamfer"]-x[names[0]]["chamfer"] for x in objects.values() if all(x[k] is not None for k in names)])
        idx = rng.integers(0,len(deltas),size=(30000,len(deltas)))
        if len(deltas):
            paired[support] = {"n":len(deltas), "median_difference":float(np.median(deltas)),
                               "ci95":np.quantile(np.median(deltas[idx],axis=1),[.025,.975]).tolist()}
    result = {"revision":REVISION, "n_expected":len(NAMES), "n_evaluated":len(objects),
              "median_by_variant":summary, "paired_m3b_minus_d8_chamfer":paired,
              "omitted":omitted, "per_object":objects}
    write_json(ROOT / "independent_scan_metrics.json", result)
    print(json.dumps({k:v for k,v in result.items() if k!="per_object"}, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
