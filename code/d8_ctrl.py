#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Control for pose-noise robustness: does the az/el conditioning channel
actually matter? Perturb the pose encoding by LARGE amounts (90/180 deg)
and check whether dmed_s degrades. This diagnostic varies metadata with the images held fixed.
Uses the first N test objects (fast) and 1 seed per sigma.
Usage: python d8_ctrl.py [--n 30] [--sigmas 0 90 180]
"""
import argparse
import json

import numpy as np
import torch

from d8_supp import CHECKPOINT, SEL8, META, load_views_imgs, load_profs, \
    perturb_feats, dmed_object
from d8_train_full import Model as D8Model, ray_encodings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--sigmas", nargs="+", type=float, default=[0, 90, 180])
    args = ap.parse_args()
    meta = json.load(open(META))
    te = meta["test_names"][:args.n]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ray_pe, _ = ray_encodings()
    model = D8Model(fusion="mean_pool").to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.eval()
    print("pose-noise control | n=%d sigmas=%s | %s"
          % (len(te), args.sigmas, device), flush=True)
    pre = {}
    for n in te:
        pre[n] = load_views_imgs(n, SEL8.tolist()) + load_profs(n)
    print("preload done", flush=True)
    for s in args.sigmas:
        errs = []
        for n in te:
            imgs, feats, sh, cov, peak, rmax = pre[n]
            f = perturb_feats(feats, s, seed=0)
            errs.append(dmed_object(model, device, ray_pe, imgs, f,
                                    sh, cov, peak, rmax))
        print("sigma=%-5.1f dmed_s(med obj)=%.4f (mean %.4f)"
              % (s, np.median(errs), np.mean(errs)), flush=True)


if __name__ == "__main__":
    main()
