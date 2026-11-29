# Supplementary reproduction material

The [revision audit suite](audits/README.md) contains the original-image candidate evaluation, independent scan checks, and matched representation results.

The [GSO split manifest](../data/gso_split_seed42.json) preserves the object
IDs and order from the archived D8 mean-pool training metadata (819/90/90).
The main checkpoint is `weights/d8_mean_pool_model.pt`. The four view-count
and ray-wise checkpoints are in the [v1.1.0 release](https://github.com/102324988/LSOP_code_release/releases/tag/v1.1.0).

Set `LSOP_DATA_ROOT` to the workspace containing
`output/gso_d4/<object>/profiles/` and `LSOP_GSO_RENDERS` to the directory
containing `<object>/poses.json` and `<object>/images/view_*.png`.
`LSOP_D8_META` and `LSOP_D8_CHECKPOINT` override the metadata and checkpoint.
The scripts that emit JSON write into `LSOP_DATA_ROOT`.

```sh
export LSOP_DATA_ROOT=/path/to/e0
export LSOP_GSO_RENDERS=/path/to/gso/renders
python code/d8_q4.py both
python code/d8_supp.py pnoise --sigmas 0 1 2 4 6 --seeds 5
python code/d8_ctrl.py --n 30 --sigmas 0 90 180
python code/d8_roll.py --n 60 --rolls 0 2 4 6 8
```

- `deployment/` contains the frozen D8 view-count and pose-metadata sweeps,
  plus the large-perturbation and image-roll logs (Table 5). The metadata
  sweeps hold images and ray geometry fixed. The legacy JSON keys ending
  in `_se` store the population standard deviation across five per-seed
  medians (`np.std`).
- `revision/` contains the center-shift and L20 timing outputs (Tables 2–3)
  and the four view-count and ray-wise training logs (Table 4).
- `generative/` contains the CFG selection sweep and the 90-object spread
  experiment (Tables 7–8). They are separate runs. The legacy CFG sweep is
  retained for provenance. The original evaluator mixed the object and
  sample axes, so that file cannot establish object-conditioned performance.
- `dtu/` contains the DTU front-end outputs. `cloud2gt_p50` is the median
  distance from the reconstructed points to the reference scan.
  `chamfer_mean` averages the mean nearest-neighbor distances in both directions.
