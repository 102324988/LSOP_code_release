
"""Compare generated shapes with equal-size pools of original train and test scans."""
import hashlib

import numpy as np
from scipy.spatial import cKDTree
import torch
import trimesh

from audit_paths import RESULTS, TRAIN_MESHES, diffusion_file
from archive_inputs import E0, HERE, read_json, read_weights, splits, write_json
from distribution_metrics import clouds, scan_references
from independent_geometry import D5, glb, sha, surface
from m1_train_vae import VAE, ray_encodings
from m2_gen import ddim_sample
from m2_train import TimeMLP, get_beta_schedule


def digest(name):
    return hashlib.sha256(name.encode()).digest()


def training_references(names, size):
    points, hashes = {}, {}
    for name in sorted(names, key=digest):
        path = HERE / "meshes_recovery" / (name + ".glb")
        if not path.is_file() or not glb(path):
            continue
        mesh = trimesh.load(path, force="mesh")
        meta = read_json(D5 / name / "meta.json")
        center = mesh.bounds.mean(0)
        scale = 1.0 / np.linalg.norm(mesh.vertices - center, axis=1).max()
        if np.linalg.norm(center - meta["bbox_center"]) > 1e-5 or not np.isclose(scale, meta["scale"], rtol=1e-5):
            raise ValueError(f"Incorrect archived transform for {name}")
        seed = int.from_bytes(digest(name)[:8], "little")
        points[name] = (surface(mesh, np.random.default_rng(seed), 1024) - center) * scale
        hashes[name] = expected_hash
    return points, hashes


def index(reference):
    return [(name, points, cKDTree(points)) for name, points in reference.items()]


def nearest(cloud, references):
    cloud_index = cKDTree(cloud)
    return [
        min(
            ((tree.query(cloud)[0].mean() + cloud_index.query(points)[0].mean()) / 2, name)
            for name, points, tree in pool
        )
        for pool in references
    ]


def main():
    device = torch.device("cpu")
    torch.set_num_threads(2)
    directory = E0 / "m2_latent_diff"
    meta = read_json(diffusion_file("m2_latent_diff", "meta.json"))
    ids, scan = scan_references()
    split = splits()
    assert set(meta["train_names"]) == set(split["train"]) and set(ids) == set(split["test"])
    assert set(ids).isdisjoint(meta["train_names"]) and len(ids) == 90
    train, source_sha256 = training_references(meta["train_names"], 90)
    references = [index(train), index(dict(zip(ids, scan)))]
    print("Indexed 90 training scans and 90 held-out scans", flush=True)
    dim = meta["dim_g"]
    model = read_weights(TimeMLP(dim), directory / "denoiser.pt", device)
    vae = read_weights(VAE(dim_g=dim), E0 / meta["m1_ckpt"] / "model.pt", device)
    _, _, ab = get_beta_schedule(meta["T"])
    mean = torch.from_numpy(np.load(diffusion_file("m2_latent_diff", "z_mean.npy")))
    std = torch.from_numpy(np.load(diffusion_file("m2_latent_diff", "z_std.npy")))
    encoding, dirs = ray_encodings()
    report = {"training_reference_sha256": source_sha256, "test_reference_names": ids, "samples_requested": 90, "runs": []}
    for seed in (7, 19, 42):
        torch.manual_seed(seed)
        from_ddim = ddim_sample(model, ab, 90, dim, 50, meta["target"], 0, device)
        torch.manual_seed(seed)
        from_gaussian = torch.randn(90, dim)
        for label, batch in (("m2_ddim", from_ddim), ("matched_whitened_gaussian", from_gaussian)):
            per_sample = [nearest(cloud, references) for cloud in clouds(batch * std + mean, vae, encoding, dirs.numpy(), seed)]
            scores = np.array([[left[0], right[0]] for left, right in per_sample])
            delta = scores[:, 0] - scores[:, 1]
            run = {
                "seed": seed, "model": label, "finite": len(per_sample),
                "median_nearest_train": float(np.median(scores[:, 0])),
                "median_nearest_test": float(np.median(scores[:, 1])),
                "median_paired_train_minus_test": float(np.median(delta)),
                "fraction_nearer_to_train": float((delta < 0).mean()),
            }
            print(run, flush=True)
            report["runs"].append({**run, "per_sample_train_and_test_distance_and_id": per_sample})
            write_json(HERE / "generation_nearest_reference.json", report)


if __name__ == "__main__":
    main()
