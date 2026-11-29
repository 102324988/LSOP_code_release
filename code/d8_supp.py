#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""D8 supplementary deployment experiments.

pnoise  Pose-noise robustness of the paper's main D8 model (K=8, mean_pool):
        perturb the per-view az/el pose encoding with Gaussian std sigma
        (degrees), NSEEDS seeds averaged, independent test split (90 objects).
        Perturbs metadata with images and the ray grid held fixed.
k16     Protocol-consistent K=16 model: train with 16 random views per object,
        40 epochs, same hyperparams as exts_baseline, eval on fixed SEL16.
        Completes the K-sweep 1/2/8 -> 16.

Usage:
  python d8_supp.py pnoise [--sigmas 0 1 2 4 6] [--seeds 5]
  python d8_supp.py k16 [--epochs 40] [--batch 8]
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image

from d8_train_full import Model as D8Model, IMG_T, N_BINS, ray_encodings

REPO = Path(__file__).resolve().parent.parent
ROOT = os.environ.get("LSOP_DATA_ROOT", "/root/e0lab/e0")
D4 = os.path.join(ROOT, "output", "gso_d4")
RENDERS = os.environ.get("LSOP_GSO_RENDERS", "/root/gso/renders")
WORKSPACE_META = Path(ROOT) / "d8_mean_pool" / "meta.json"
WORKSPACE_CHECKPOINT = Path(ROOT) / "d8_mean_pool" / "model.pt"
META = os.environ.get(
    "LSOP_D8_META",
    str(WORKSPACE_META if WORKSPACE_META.is_file() else REPO / "data" / "gso_split_seed42.json"),
)
CHECKPOINT = os.environ.get(
    "LSOP_D8_CHECKPOINT",
    str(WORKSPACE_CHECKPOINT if WORKSPACE_CHECKPOINT.is_file() else REPO / "weights" / "d8_mean_pool_model.pt"),
)
SEL8 = np.arange(0, 48, 6)     # 8 fixed eval views (paper protocol)
SEL16 = np.arange(0, 48, 3)    # 16 fixed eval views


def load_views_imgs(name, idxs):
    rd = os.path.join(RENDERS, name)
    poses = json.load(open(os.path.join(rd, "poses.json")))
    views = poses["views"]
    imgs, feats = [], []
    for i in idxs:
        v = views[i]
        im = Image.open(os.path.join(rd, "images", "view_%04d.png" % i)).convert("RGB")
        imgs.append(IMG_T(im))
        az, el = float(v["az"]), float(v["el"])
        feats.append([np.sin(az), np.cos(az), np.sin(el), np.cos(el)])
    return torch.stack(imgs), torch.tensor(feats, dtype=torch.float32)


def load_profs(name):
    prof = os.path.join(D4, name, "profiles")
    p = np.load(os.path.join(prof, "profiles.npy")).astype(np.float32)
    p = p.reshape(-1, N_BINS)
    mx = p.max(-1, keepdims=True)
    sh = p / np.maximum(mx, 1e-6)
    cov = np.load(os.path.join(prof, "coverage.npy")).astype(np.float32)
    peak = np.load(os.path.join(prof, "depth_peak.npy")).astype(np.float32)
    rmax = float(json.load(open(os.path.join(prof, "meta.json")))["rmax"])
    return (torch.from_numpy(sh), torch.from_numpy(cov),
            torch.from_numpy(peak), rmax)


def perturb_feats(feats, sigma_deg, seed):
    """Gaussian pose noise: jitter az/el of the per-view pose encoding."""
    rng = np.random.RandomState(seed)
    f = feats.numpy()
    az = np.arctan2(f[:, 0], f[:, 1])
    el = np.arctan2(f[:, 2], f[:, 3])
    s = np.deg2rad(float(sigma_deg))
    az = az + rng.normal(0.0, s, az.shape)
    el = el + rng.normal(0.0, s, el.shape)
    return torch.tensor(np.stack([np.sin(az), np.cos(az), np.sin(el),
                                  np.cos(el)], -1), dtype=torch.float32)


def dmed_object(model, device, ray_pe, imgs, feats, sh, cov, peak, rmax):
    with torch.no_grad():
        out = torch.sigmoid(model(imgs[None].to(device),
                                  feats[None].to(device), ray_pe)[0].cpu())
    m = cov.numpy() >= 0.02
    gtn = peak.numpy()[m] / rmax
    pred = out.detach().numpy()[m]
    axis = np.arange(N_BINS)
    soft = (pred * axis[None, :]).sum(-1) / (pred.sum(-1) + 1e-6)
    return float(np.median(np.abs(soft / (N_BINS - 1) - gtn)))


def run_pnoise(args):
    meta = json.load(open(META))
    te = meta["test_names"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ray_pe, _ = ray_encodings()
    model = D8Model(fusion="mean_pool").to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.eval()
    print("pose-noise robustness | test=%d | %s" % (len(te), device), flush=True)
    pre = {}   # preload once
    for n in te:
        pre[n] = load_views_imgs(n, SEL8.tolist()) + load_profs(n)
    sigmas = [float(x) for x in args.sigmas]
    header = "sigma_deg  " + "  ".join("s%d" % s for s in sigmas)
    print(header, flush=True)
    row = {}
    for s in sigmas:
        obj_means = []
        for seed in range(args.seeds):
            errs = []
            for n in te:
                imgs, feats, sh, cov, peak, rmax = pre[n]
                feats = perturb_feats(feats, s, seed)
                errs.append(dmed_object(model, device, ray_pe, imgs, feats,
                                        sh, cov, peak, rmax))
            obj_means.append(np.array(errs))
        arr = np.stack(obj_means, 0)                 # (seeds, objects)
        med_over_objs = np.median(arr, 1)            # per-seed object-median
        row[s] = arr
        print("%9.1f  " % s + "  ".join("%.4f" % v for v in med_over_objs),
              " | obj-median %.4f +/- %.4f" % (med_over_objs.mean(),
                                               med_over_objs.std()),
              flush=True)
    out = {"sigmas": sigmas,
           "per_seed_obj_median": {str(s): float(np.median(row[s], 1).mean())
                                   for s in sigmas},
           "per_seed_obj_median_se": {str(s): float(np.median(row[s], 1).std())
                                      for s in sigmas},
           "seedwise": {str(s): [float(x) for x in np.median(row[s], 1)]
                        for s in sigmas}}
    with open(os.path.join(ROOT, "pnoise_results.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("-> pnoise_results.json", flush=True)


def run_k16(args):
    meta = json.load(open(META))
    tr, va, te = meta["train_names"], meta["val_names"], meta["test_names"]
    K = 16
    outdir = os.path.join(ROOT, "d8_mean_pool_v16")
    os.makedirs(outdir, exist_ok=True)

    torch.manual_seed(42)
    rng = np.random.RandomState(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("d8k16 | train=%d val=%d test=%d | %s" % (len(tr), len(va),
                                                    len(te), device), flush=True)

    ray_pe, _ = ray_encodings()
    model = D8Model(fusion="mean_pool").to(device)

    def load_train(n):
        sel = np.sort(rng.choice(48, K, replace=False))
        imgs, feats = load_views_imgs(n, sel.tolist())
        sh, cov, peak, rmax = load_profs(n)
        return n, imgs, feats, sh, cov, peak, rmax

    from multiprocessing.dummy import Pool
    with Pool(8) as pool:
        trd = dict((t[0], t[1:]) for t in pool.map(load_train, tr, chunksize=8))
    print("train preload done (819 objects, K=16)", flush=True)

    def eval_split(names):
        errs = []
        rng2 = np.random.RandomState(0)
        for n in names:
            imgs, feats = load_views_imgs(n, SEL16.tolist())
            sh, cov, peak, rmax = load_profs(n)
            errs.append(dmed_object(model, device, ray_pe, imgs, feats,
                                    sh, cov, peak, rmax))
        return float(np.median(errs))

    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, args.epochs // 2),
                                            gamma=0.3)
    n_batches = (len(tr) + args.batch - 1) // args.batch
    for ep in range(args.epochs):
        model.train()
        order = rng.permutation(len(tr))
        tot = 0.0
        for b0 in range(0, len(tr), args.batch):
            bn = [tr[i] for i in order[b0:b0 + args.batch]]
            imgs = torch.stack([trd[n][0] for n in bn]).to(device)
            feats = torch.stack([trd[n][1] for n in bn]).to(device)
            sh = torch.stack([trd[n][2] for n in bn]).to(device)
            cov = torch.stack([trd[n][3] for n in bn]).to(device)
            peak = torch.stack([trd[n][4] for n in bn]).to(device)
            rmax = torch.tensor([trd[n][5] for n in bn],
                                dtype=torch.float32, device=device)[:, None]
            pred = torch.sigmoid(model(imgs, feats, ray_pe))
            w = (cov + 0.05).clamp(max=1.0).unsqueeze(-1)
            loss = (w * (pred - sh).abs()).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        sched.step()
        model.eval()
        vmed = eval_split(va)
        print("epoch %2d loss=%.5f val dmed_s=%.4f" % (ep + 1, tot / n_batches,
                                                       vmed), flush=True)
    tmed = eval_split(te)
    vmed = eval_split(va)
    torch.save(model.state_dict(), os.path.join(outdir, "model.pt"))
    json.dump({"which": "d8k16", "K": 16, "kind": "d8_profile",
               "dmed_val": vmed, "dmed_test": tmed, "epochs": args.epochs},
              open(os.path.join(outdir, "meta.json"), "w"))
    print("FINAL val=%.4f test=%.4f -> %s/" % (vmed, tmed, outdir), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("pnoise")
    p.add_argument("--sigmas", nargs="+", type=float, default=[0, 1, 2, 4, 6])
    p.add_argument("--seeds", type=int, default=5)
    p.set_defaults(fn=run_pnoise)
    p = sub.add_parser("k16")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=8)
    p.set_defaults(fn=run_k16)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
