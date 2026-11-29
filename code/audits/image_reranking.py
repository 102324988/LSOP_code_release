
"""Re-score correctly grouped M3a samples using the observed images only."""
import argparse
import hashlib

import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing, binary_opening, maximum_filter
from scipy.stats import spearmanr
import torch

from audit_paths import diffusion_file
from archive_inputs import HERE, E0, Renders, encoding, load_encoder, read_json, read_weights, splits, teacher, write_json
from m1_train_vae import VAE, ray_encodings
from m2_train import get_beta_schedule
from m3a_cfg import ddim_sample_cfg
from m3a_train_cond import CondTimeMLP

RMAX = float(np.sqrt(3) * 1.3)
BINS = np.arange(96, dtype=np.float32)

def observations(pictures, poses, camera):
    width, height = 200, 150
    scale = height / camera["height"]
    fy = height / (2 * np.tan(np.deg2rad(camera["yfov_deg"]) / 2))
    cx = camera["cx"] * width / camera["width"]
    cy = camera["cy"] * scale
    for photo, view in zip(pictures, poses):
        image = np.asarray(photo.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32)
        border = np.concatenate((image[0], image[-1], image[:,0], image[:,-1]))
        background = np.median(border, axis=0)
        mask = np.max(np.abs(image-background), axis=2) > 18
        mask = binary_closing(binary_opening(mask))
        if .005 < mask.mean() < .8:
            yield mask, np.asarray(view["R_gl"]), np.asarray(view["t"]), fy, cx, cy

def similarity(points, observed):
    if not len(points) or not observed:
        return 0.
    scores = []
    for mask, rotation, pos, focal, cx, cy in observed:
        xyz = (points - pos) @ rotation
        z = -xyz[:,2]
        xyz, z = xyz[z > 1e-4], z[z > 1e-4]
        u = np.rint(cx + focal*xyz[:,0]/z).astype(int)
        v = np.rint(cy - focal*xyz[:,1]/z).astype(int)
        height, width = mask.shape
        valid = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        raster = np.zeros_like(mask)
        raster[v[valid],u[valid]] = True
        raster = maximum_filter(raster, size=3)
        scores.append(float((raster & mask).sum() / max(1, (raster | mask).sum())))
    return float(np.median(scores))

def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = read_json(diffusion_file("m3a_cond", "meta.json"))
    dim = config["dim_g"]
    encoder = load_encoder(device)
    vae = read_weights(VAE(dim_g=dim), E0 / config["m1_ckpt"] / "model.pt", device)
    den = read_weights(CondTimeMLP(dim, config["cond_dim"]), E0 / "m3a_cond/denoiser.pt", device)
    _, _, alpha_bar = get_beta_schedule(config["T"])
    mean = torch.as_tensor(np.load(diffusion_file("m3a_cond", "z_mean.npy")), device=device)
    std = torch.as_tensor(np.load(diffusion_file("m3a_cond", "z_std.npy")), device=device)
    pe, dirs = ray_encodings()
    pe = pe.to(device)
    dirs = dirs.numpy()
    result = {}

    with Renders(args.renders,args.originals) as archive, torch.inference_mode():
        for split in args.splits:
            names = splits()[split]
            if args.require_complete and any(n not in archive.names for n in names):
                raise RuntimeError(f"Incomplete source images for {split} split")
            entries = {}
            for name in (n for n in names if n in archive.names):
                meta, poses, pics = archive.views(name)
                obs = list(observations(pics, poses, meta["meta"]))
                c = encoding(encoder, pics, poses, device).expand(8,-1)
                proto = {}
                seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")
                # Compute candidates and their image scores before reading any teacher files.
                for w in (1.,8.):
                    torch.manual_seed(seed)
                    z = ddim_sample_cfg(den, alpha_bar, c, dim, w, 50, device)
                    p = torch.sigmoid(vae.decode(z*std + mean,pe)).cpu().numpy()
                    if p.shape != (8,8192,96):
                        raise RuntimeError(f"Unexpected sample grouping: {p.shape}")
                    depth = (p @ BINS) / np.maximum(p.sum(-1),1e-8) / 95
                    scores = []
                    for k in range(8):
                        radius = RMAX * depth[k]
                        keep = (p[k].max(-1) >= .15) & (radius >= .02) & (radius < RMAX)
                        scores.append(similarity(radius[keep,None] * dirs[keep], obs))
                    proto[str(int(w))] = (depth, scores, int(np.argmax(scores)), p)
                _, cov, peak, rmax = teacher(name)
                if not np.isclose(rmax,RMAX,atol=1e-5):
                    raise ValueError(f"Mismatched radial scale: {name}")
                mask = cov >= .02
                truth = peak[mask] / rmax
                rows = {}
                for w, (depth, scores, best, p) in proto.items():
                    depth = depth[:,mask]
                    errors = np.median(np.abs(depth-truth[None]),axis=1)
                    a = p[:,mask].mean(0)
                    average = np.median(np.abs((a@BINS)/np.maximum(a.sum(-1),1e-8)/95 - truth))
                    lower, upper = np.quantile(depth,[.05,.95],axis=0)
                    rho = spearmanr(depth.std(0), np.abs(depth.mean(0)-truth)).statistic
                    rows[w] = {"first":float(errors[0]),"seed_mean":float(errors.mean()),
                               "image_selected":float(errors[best]),"oracle":float(errors.min()),
                               "avg_profile":float(average),"selected_index":best,
                               "silhouette_views":len(obs),
                               "silhouette_scores":scores,"candidate_errors":errors.tolist(),
                               "empirical_90pct_coverage":float(np.mean((truth >= lower) & (truth <= upper))),
                               "spread_error_spearman":float(rho) if np.isfinite(rho) else None}
                entries[name] = rows
                print(f"{split} {len(entries)}/{len(names)}: w=8", rows["8"]["image_selected"], rows["8"]["oracle"], flush=True)
            if not entries:
                raise RuntimeError(f"No available renders for {split}")
            totals = {}
            rng=np.random.default_rng(260823206)
            for w in ("1","8"):
                rows=[x[w] for x in entries.values()]
                metrics=("first","seed_mean","image_selected","oracle","avg_profile","empirical_90pct_coverage","spread_error_spearman","silhouette_views")
                totals[w]={key:float(np.median([r[key] for r in rows if r[key] is not None])) for key in metrics}
                delta=np.array([row["image_selected"]-row["first"] for row in rows])
                idx=rng.integers(0,len(delta),size=(30000,len(delta)))
                totals[w]["median_paired_vs_first"]=float(np.median(delta))
                totals[w]["ci95_vs_first"]=np.quantile(np.median(delta[idx],axis=1),[.025,.975]).tolist()
            result[split]={"n_expected":len(names),"n_evaluated":len(entries),"source_render_directory":args.renders,
                           "n_samples":8,"cfg_checkpoint":"m3a_cond","input_provenance":archive.source_counts(entries),"median":totals,"per_object":entries}
    write_json(HERE/args.output,result)
    print({split:row["median"] for split,row in result.items()}, flush=True)

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--renders")
    p.add_argument("--originals")
    p.add_argument("--output",default="image_reranking_results.json")
    p.add_argument("--require-complete", action="store_true")
    p.add_argument("--splits", nargs="+", choices=("val","test"), default=("val","test"))
    run(p.parse_args())
