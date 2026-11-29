#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Image-space roll diagnostic for the frozen D8 model. Rotate each input
image about its center with the pose metadata and ray grid held fixed.

Usage: python d8_roll.py [--n 60] [--rolls 0 2 4 6 8]
"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image

from d8_supp import CHECKPOINT, RENDERS, SEL8, META, load_profs, \
    dmed_object
from d8_train_full import Model as D8Model, IMG_T, ray_encodings


def load_views_roll(name, idxs, roll_deg):
    rd = RENDERS
    poses = json.load(open(os.path.join(rd, name, "poses.json")))
    views = poses["views"]
    imgs, feats = [], []
    for i in idxs:
        v = views[i]
        im = Image.open(os.path.join(rd, name, "images",
                                     "view_%04d.png" % i)).convert("RGB")
        im.load()   # force pixel read now (Image.open is lazy)
        imgs.append(im)
        az, el = float(v["az"]), float(v["el"])
        feats.append([np.sin(az), np.cos(az), np.sin(el), np.cos(el)])
    return imgs, torch.tensor(feats, dtype=torch.float32)


def roll_tensor(imgs, roll_deg):
    """Rotate raw PIL views in memory, return normalized tensor (K,3,224,224)."""
    if roll_deg == 0.0:
        return torch.stack([IMG_T(im) for im in imgs])
    out = []
    for im in imgs:
        b = np.asarray(im)
        border = np.concatenate([b[0], b[-1], b[:, 0], b[:, -1]], 0)
        fill = tuple(int(np.median(border[..., c])) for c in range(3))
        out.append(IMG_T(im.rotate(roll_deg, resample=Image.BILINEAR,
                                   fillcolor=fill)))
    return torch.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--rolls", nargs="+", type=float, default=[0, 2, 4, 6, 8])
    args = ap.parse_args()
    meta = json.load(open(META))
    te = meta["test_names"][:args.n]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ray_pe, _ = ray_encodings()
    model = D8Model(fusion="mean_pool").to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.eval()
    print("image-roll pose-noise proxy | n=%d rolls=%s | %s"
          % (len(te), args.rolls, device), flush=True)
    prof = {n: load_profs(n) for n in te}
    print("profiles preloaded", flush=True)
    pre = {}
    for n in te:
        ims, fe = load_views_roll(n, SEL8.tolist(), 0.0)
        pre[n] = (ims, fe)
    print("views preloaded (raw PIL)", flush=True)
    for r in args.rolls:
        errs = []
        for n in te:
            ims, fe = pre[n]
            imgs = roll_tensor(ims, r)
            sh, cov, peak, rmax = prof[n]
            errs.append(dmed_object(model, device, ray_pe, imgs, fe,
                                    sh, cov, peak, rmax))
        print("roll=%-4.1f deg  dmed_s(med obj)=%.4f (mean %.4f)"
              % (r, np.median(errs), np.mean(errs)), flush=True)


if __name__ == "__main__":
    main()
