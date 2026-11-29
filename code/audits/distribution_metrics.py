
"""Evaluate unconditional M2 against original held-out GSO scan surfaces."""
import argparse
import hashlib

import numpy as np
from scipy.spatial import cKDTree
import torch
import trimesh

from audit_paths import diffusion_file, splits
from archive_inputs import E0, HERE, read_json, read_weights, write_json
from independent_geometry import D5, MESHES, surface
from m1_train_vae import VAE, ray_encodings
from m2_gen import ddim_sample
from m2_train import get_beta_schedule, TimeMLP

AXIS=np.arange(96,dtype=np.float32)
RMAX=float(np.sqrt(3)*1.3)

def scan_references():
    names = splits()["test"]
    out=[]
    for name in names:
        mesh = trimesh.load(MESHES/f"{name}.glb",force="mesh")
        coord=read_json(D5/name/"meta.json")
        seed=int.from_bytes(hashlib.sha256(name.encode()).digest()[:8],"little")
        sampled=surface(mesh,np.random.default_rng(seed),1024)
        out.append((sampled-np.array(coord["bbox_center"]))*coord["scale"])
    return names,out

@torch.inference_mode()
def clouds(latents, vae, pe, dirs, seed):
    weights=np.sqrt(np.maximum(1-dirs[:,2]**2,1e-8))
    rng=np.random.default_rng(seed)
    result=[]
    for start in range(0,len(latents),8):
        profiles=torch.sigmoid(vae.decode(latents[start:start+8],pe)).cpu().numpy()
        for p in profiles:
            radius=(p@AXIS) / np.maximum(p.sum(-1),1e-8) / 95 * RMAX
            valid=np.flatnonzero((p.max(-1)>=.15)&(radius>=.02)&(radius<RMAX))
            if not len(valid):
                continue
            n=min(len(valid),1024)
            pr=weights[valid]/weights[valid].sum()
            idx=rng.choice(valid,n,replace=False,p=pr)
            result.append(dirs[idx]*radius[idx,None])
    return result

def metrics(samples, refs):
    if not samples:
        return {"mmd":None,"coverage":0.0,"nonempty":0}
    ref_trees=[cKDTree(x) for x in refs]
    out=np.empty((len(samples),len(refs)))
    for i,pc in enumerate(samples):
        p_tree=cKDTree(pc)
        for j,(r,r_tree) in enumerate(zip(refs,ref_trees)):
            out[i,j]=(r_tree.query(pc)[0].mean()+p_tree.query(r)[0].mean())/2
    return {"mmd":float(out.min(0).mean()),"coverage":float(np.unique(out.argmin(1)).size/len(refs)),
            "nonempty":len(samples),"median_sample_to_nearest_scan":float(np.median(out.min(1)))}

def main(args):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    meta=read_json(diffusion_file("m2_latent_diff", "meta.json"))
    dim=meta["dim_g"]
    m2=read_weights(TimeMLP(dim),E0/"m2_latent_diff/denoiser.pt",device)
    vae=read_weights(VAE(dim_g=dim),E0/meta["m1_ckpt"]/"model.pt",device)
    _,_,ab=get_beta_schedule(meta["T"])
    mu=torch.from_numpy(np.load(diffusion_file("m2_latent_diff", "z_mean.npy"))).to(device)
    sd=torch.from_numpy(np.load(diffusion_file("m2_latent_diff", "z_std.npy"))).to(device)
    pe,dirs=ray_encodings()
    pe,dirs=pe.to(device),dirs.numpy()
    names,refs=scan_references()
    if len(names)!=90:
        raise ValueError(f"Expected 90 verified scan references; found {len(names)}")
    results={"reference_names":names,"n_generated_each":args.n,"runs":[]}
    for seed in args.seeds:
        torch.manual_seed(seed)
        z_diff=ddim_sample(m2,ab,args.n,dim,50,meta["target"],0.0,device)
        torch.manual_seed(seed)
        z_gauss=torch.randn(args.n,dim,device=device)
        for label,z_white in (("m2_ddim",z_diff),("matched_whitened_gaussian",z_gauss)):
            sample=clouds(z_white*sd+mu,vae,pe,dirs,seed)
            row={"seed":seed,"model":label,**metrics(sample,refs)}
            results["runs"].append(row)
            print(row,flush=True)
            write_json(HERE/"distribution_metrics.json",results)

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--n",type=int,default=90)
    parser.add_argument("--seeds",nargs="+",type=int,default=(7,19,42))
    main(parser.parse_args())
