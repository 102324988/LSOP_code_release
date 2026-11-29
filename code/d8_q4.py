#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Q4 supplementary: deployment sensitivity of the paper's main D8 model
(K=8, mean_pool) in ONE pass over the test split (single 16-view preload).

  kcurve  Same-model view-count scaling: evaluate the SAME trained model at
          K = {1, 2, 8, 16} fixed views (subsets of frames 0,3,...,45). This
          answers "if a deployment can afford more views, does the frozen
          model improve?" -- complements the trained-at-K table (1/2/8).
  pnoise  Extended pose-noise robustness: perturb the per-view az/el pose
          encoding with Gaussian std sigma in {6,10,15,20,30} deg, NSEEDS
          seeds averaged. (s0-6 showed zero degradation; extend to find the
          knee.) Uses the paper's 8 fixed views.

Usage: python d8_q4.py {both,kcurve,pnoise} [--help]
"""
import argparse
import json
import os

import numpy as np
import torch

from d8_supp import (CHECKPOINT, ROOT, SEL8, D4, META, load_views_imgs, load_profs,
                     perturb_feats, dmed_object)
from d8_train_full import Model as D8Model, ray_encodings

SEL16 = np.arange(0, 48, 3)                 # frames 0,3,...,45 (16 views)
SEL8_IDX_IN_SEL16 = [int(np.where(SEL16 == v)[0][0]) for v in SEL8]  # [0,2,...,14]
KS = [(1, [SEL8_IDX_IN_SEL16[0]]),
      (2, SEL8_IDX_IN_SEL16[:2]),
      (8, SEL8_IDX_IN_SEL16),
      (16, list(range(16)))]


def load_model(device):
    ray_pe, _ = ray_encodings()
    model = D8Model(fusion="mean_pool").to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.eval()
    return model, ray_pe


def run_kcurve(args):
    meta = json.load(open(META))
    te = meta["test_names"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ray_pe = load_model(device)
    print("view-count scaling (same model) | test=%d | %s"
          % (len(te), device), flush=True)
    pre = {}
    for n in te:
        im16, fe16 = load_views_imgs(n, SEL16.tolist())
        pre[n] = (im16, fe16) + load_profs(n)
    print("preload done", flush=True)
    res = {}
    for K, idx in KS:
        errs = []
        for n in te:
            im16, fe16, sh, cov, peak, rmax = pre[n]
            errs.append(dmed_object(model, device, ray_pe,
                                    im16[idx], fe16[idx], sh, cov, peak, rmax))
        res[K] = {"dmed_med": float(np.median(errs)),
                  "dmed_mean": float(np.mean(errs))}
        print("K=%-2d dmed_s=%.4f (mean %.4f)" % (K, res[K]["dmed_med"],
                                                  res[K]["dmed_mean"]),
              flush=True)
    json.dump({"kcurve": res}, open(os.path.join(ROOT, "kcurve_results.json"),
                                    "w"), indent=2)
    print("-> kcurve_results.json", flush=True)


def run_pnoise(args):
    meta = json.load(open(META))
    te = meta["test_names"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ray_pe = load_model(device)
    sigmas = [float(x) for x in args.sigmas]
    print("pose noise (extended) | test=%d sigmas=%s seeds=%d | %s"
          % (len(te), sigmas, args.seeds, device), flush=True)
    pre = {}
    for n in te:
        pre[n] = load_views_imgs(n, SEL8.tolist()) + load_profs(n)
    print("preload done", flush=True)
    row = {}
    for s in sigmas:
        seed_errs = []
        for seed in range(args.seeds):
            errs = []
            for n in te:
                imgs, feats, sh, cov, peak, rmax = pre[n]
                f = perturb_feats(feats, s, seed)
                errs.append(dmed_object(model, device, ray_pe, imgs, f,
                                        sh, cov, peak, rmax))
            seed_errs.append(np.array(errs))
        arr = np.stack(seed_errs, 0)
        med = np.median(arr, 1)
        row[s] = {"obj_median": float(med.mean()),
                  "obj_median_se": float(med.std()),
                  "per_seed": [float(x) for x in med]}
        print("sigma=%-5.1f dmed_s=%.4f +/- %.4f"
              % (s, row[s]["obj_median"], row[s]["obj_median_se"]), flush=True)
    json.dump({"sigmas": sigmas, "results": row},
              open(os.path.join(ROOT, "pnoise_ext_results.json"), "w"),
              indent=2)
    print("-> pnoise_ext_results.json", flush=True)


def run_all(args):
    """kcurve + pnoise in one pass: single 16-view preload, shared tensors."""
    meta = json.load(open(META))
    te = meta["test_names"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ray_pe = load_model(device)
    print("Q4 both | test=%d | %s" % (len(te), device), flush=True)
    pre = {}
    for n in te:
        im16, fe16 = load_views_imgs(n, SEL16.tolist())
        pre[n] = (im16, fe16) + load_profs(n)
    print("preload done (16 views/object)", flush=True)

    print("-- view-count scaling (same model) --", flush=True)
    res = {}
    for K, idx in KS:
        errs = []
        for n in te:
            im16, fe16, sh, cov, peak, rmax = pre[n]
            errs.append(dmed_object(model, device, ray_pe,
                                    im16[idx], fe16[idx], sh, cov, peak, rmax))
        res[K] = {"dmed_med": float(np.median(errs)),
                  "dmed_mean": float(np.mean(errs))}
        print("K=%-2d dmed_s=%.4f (mean %.4f)" % (K, res[K]["dmed_med"],
                                                  res[K]["dmed_mean"]),
              flush=True)

    print("-- pose noise (extended) --", flush=True)
    sigmas = [float(x) for x in args.sigmas]
    row = {}
    for s in sigmas:
        seed_errs = []
        for seed in range(args.seeds):
            errs = []
            for n in te:
                im16, fe16, sh, cov, peak, rmax = pre[n]
                f = perturb_feats(fe16[SEL8_IDX_IN_SEL16], s, seed)
                errs.append(dmed_object(model, device, ray_pe,
                                        im16[SEL8_IDX_IN_SEL16], f,
                                        sh, cov, peak, rmax))
            seed_errs.append(np.array(errs))
        arr = np.stack(seed_errs, 0)
        med = np.median(arr, 1)
        row[s] = {"obj_median": float(med.mean()),
                  "obj_median_se": float(med.std()),
                  "per_seed": [float(x) for x in med]}
        print("sigma=%-5.1f dmed_s=%.4f +/- %.4f"
              % (s, row[s]["obj_median"], row[s]["obj_median_se"]), flush=True)

    json.dump({"kcurve": res, "pnoise": row,
               "sigmas": sigmas, "seeds": args.seeds},
              open(os.path.join(ROOT, "q4_results.json"), "w"), indent=2)
    print("-> q4_results.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("kcurve")
    p.set_defaults(fn=run_kcurve)
    p = sub.add_parser("pnoise")
    p.add_argument("--sigmas", nargs="+", type=float,
                   default=[6, 10, 15, 20, 30])
    p.add_argument("--seeds", type=int, default=5)
    p.set_defaults(fn=run_pnoise)
    p = sub.add_parser("both")
    p.add_argument("--sigmas", nargs="+", type=float,
                   default=[6, 10, 15, 20, 30])
    p.add_argument("--seeds", type=int, default=5)
    p.set_defaults(fn=run_all)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
