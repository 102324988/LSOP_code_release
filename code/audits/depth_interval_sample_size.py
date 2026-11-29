
"""Compare empirical depth intervals for 8 and 64 draws on original GSO views."""
import hashlib

import numpy as np
import torch

from archive_inputs import E0, HERE, Renders, encoding, load_encoder, read_json, read_weights, splits, teacher, write_json
from audit_paths import diffusion_file
from image_reranking import BINS
from m1_train_vae import VAE, ray_encodings
from m2_train import get_beta_schedule
from m3a_cfg import ddim_sample_cfg
from m3a_train_cond import CondTimeMLP


def interval(depths, target):
    lower, upper = np.quantile(depths, [.05,.95], axis=0)
    return {
        "covered_fraction": float(np.mean((target >= lower) & (target <= upper))),
        "median_width": float(np.median(upper - lower)),
        "outside_sample_range": float(np.mean((target < depths.min(0)) | (target > depths.max(0)))),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    config = read_json(diffusion_file("m3a_cond","meta.json"))
    dim = config["dim_g"]
    encoder = load_encoder(device)
    vae = read_weights(VAE(dim_g=dim), E0 / config["m1_ckpt"] / "model.pt", device)
    den = read_weights(CondTimeMLP(dim,config["cond_dim"]), E0 / "m3a_cond" / "denoiser.pt",device)
    mean = torch.from_numpy(np.load(diffusion_file("m3a_cond","z_mean.npy"))).to(device)
    std = torch.from_numpy(np.load(diffusion_file("m3a_cond","z_std.npy"))).to(device)
    _,_,alpha = get_beta_schedule(config["T"])
    pe,_ = ray_encodings()
    pe=pe.to(device)
    names = splits()["test"]
    rows = {}
    with Renders() as archive, torch.inference_mode():
        if not set(names) <= archive.names or archive.source_counts(names)["rerendered"]:
            raise RuntimeError("The 90 original held-out render sets are required")
        provenance = archive.source_counts(names)
        for i,name in enumerate(names,1):
            _, poses, images = archive.views(name)
            c = encoding(encoder, images, poses, device).expand(8,-1)
            seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4],"little")
            torch.manual_seed(seed)
            all_depths = []
            for _ in range(8):
                z=ddim_sample_cfg(den,alpha,c,dim,8.,50,device)
                p=torch.sigmoid(vae.decode(z * std + mean,pe)).cpu().numpy()
                all_depths.append((p @ BINS) / np.maximum(p.sum(-1),1e-8) / 95)
            depth = np.concatenate(all_depths)
            _,coverage,peak,rmax = teacher(name)
            mask = coverage >= .02
            target = peak[mask] / rmax
            rows[name] = {str(n):interval(depth[:n,mask],target) for n in (8,64)}
            if i % 15 == 0:
                print(i,flush=True)
    summary = {str(n):{metric:float(np.median([r[str(n)][metric] for r in rows.values()]))
                       for metric in next(iter(rows.values()))[str(n)]} for n in (8,64)}
    delta = np.array([v["64"]["covered_fraction"]-v["8"]["covered_fraction"] for v in rows.values()])
    idx = np.random.default_rng(260823206).integers(0,len(rows),size=(30000,len(rows)))
    report = {"n":len(rows),"guidance":8.,"input_provenance":provenance,"ranked_checkpoint":"m3a_cond",
              "summary":summary,"median_paired_coverage_change":float(np.median(delta)),
              "ci95":np.quantile(np.median(delta[idx],axis=1),[.025,.975]).tolist(),"per_object":rows}
    print(summary,flush=True)
    write_json(HERE/"depth_interval_sample_size.json",report)


if __name__ == "__main__":
    main()
