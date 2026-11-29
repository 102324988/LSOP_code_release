
"""Recompute teacher-cloud metrics with archived peak depths in canonical units."""
import sys

import numpy as np

from audit_paths import E0, HERE, REPO, read_json, splits, write_json

sys.path.insert(0, str(REPO / "code"))
from d5_pack import teacher_peak_cloud
from d7_eval_fixed import dirs_grid, score

VARIANTS = {
    "D8": "d8_mean_pool",
    "M3b_v1": "m3b_preray",
    "M3b_gamma1.5": "m3b_preray_sg15",
    "M3b_gamma2": "m3b_preray_sg2",
    "M3b_gamma1.5_rdim512": "m3b_preray_sg15_r512",
}


def predictions(model, split, name):
    directory = E0 / (VARIANTS[model] + "_" + split)
    if model != "D8":
        directory = directory / "profiles"
    return np.load(directory / (name + "_prof.npy")).reshape(-1,96)


def main():
    dirs = dirs_grid()
    axis = np.arange(96)
    output = {}
    for split, names in splits().items():
        if split == "train":
            continue
        rows = {}
        radius_archive_delta = []
        for index, name in enumerate(names, 1):
            data = E0 / "output" / "gso_d4" / name / "profiles"
            cov = np.load(data / "coverage.npy").reshape(-1)
            peak = np.load(data / "depth_peak.npy").reshape(-1)
            rmax = read_json(data / "meta.json")["rmax"]
            if peak.min() < 0 or peak.max() > rmax + 1e-5:
                raise ValueError(f"Invalid canonical peak radius for {name}")
            corrected = teacher_peak_cloud(peak, cov, dirs)
            legacy = np.load(E0 / "output" / "gso_d5" / name / "surf_points.npy")
            scale_twice = peak * rmax
            old_mask = (cov >= .02) & (scale_twice >= .02)
            rebuilt = scale_twice[old_mask,None] * dirs[old_mask]
            if legacy.shape != rebuilt.shape:
                raise ValueError(f"Archive shape mismatch for {name}")
            radius_archive_delta.append(float(np.abs(legacy-rebuilt).max()))
            if radius_archive_delta[-1] > 1e-5:
                raise ValueError(f"Archive does not match the legacy formula for {name}")
            model_rows = {}
            for model in VARIANTS:
                p = predictions(model,split,name)
                soft = (p * axis[None, :]).sum(-1) / (p.sum(-1) + 1e-6)
                model_rows[model] = {
                    "depth": float(np.median(np.abs(soft[cov>=.02]/95 - peak[cov>=.02]/rmax))),
                    "chamfer_legacy": score(soft,rmax,cov,dirs,.02,legacy),
                    "chamfer_corrected": score(soft,rmax,cov,dirs,.02,corrected),
                }
            rows[name] = model_rows
            if index % 15 == 0:
                print(split,index,flush=True)
        summary = {}
        for model in VARIANTS:
            vals = [row[model] for row in rows.values()]
            summary[model] = {k:float(np.median([r[k] for r in vals if r[k] is not None])) for k in vals[0]}
        changes = np.array([
            r["M3b_gamma1.5"]["chamfer_corrected"] - r["D8"]["chamfer_corrected"]
            for r in rows.values()
        ])
        sample = np.random.default_rng(260823206).integers(0, len(changes), size=(30000, len(changes)))
        paired = {"median_difference": float(np.median(changes)),
                  "ci95": np.quantile(np.median(changes[sample],axis=1), [.025,.975]).tolist()}
        output[split] = {"n":len(rows),"legacy_cloud_max_reconstruction_error":max(radius_archive_delta),
                         "medians":summary,"per_object":rows,
                         "paired_m3b_gamma1p5_minus_d8_corrected_chamfer":paired}
        print(split,summary,flush=True)
        write_json(HERE / "teacher_cloud_unit_correction.json",output)


if __name__ == "__main__":
    main()
