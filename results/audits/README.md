# Revision audit results

These runs supplement the [public arXiv v3 paper](https://arxiv.org/abs/2608.23206v3). The archived checkpoints and teacher profiles use the historical camera export. The corrected renderer emits square-pixel intrinsics for newly generated poses. The effect of rebuilding the teachers and retraining with those intrinsics remains to be measured.

## Verify the archived results

Run `python code/audits/summarize.py` from the repository root. It requires only Python and recomputes key summaries from the committed results. The JSON files include object IDs, test rows, finite-cloud counts, and input provenance.

| File | Comparison |
| --- | --- |
| [`camera_export_audit.json`](camera_export_audit.json) | 16 test objects and 128 original images, renderer vs historical intrinsics |
| [`independent_scan_metrics.json`](independent_scan_metrics.json) | D8 vs M3b on 90 original GSO scans, with teacher and predicted support |
| [`distribution_metrics.json`](distribution_metrics.json) | M2 vs a matched whitened Gaussian, three seeds, 90 draws each |
| [`generation_nearest_reference.json`](generation_nearest_reference.json) | CPU draw with equally sized train and test scan pools |
| [`image_reranking_all_originals.json`](image_reranking_all_originals.json) | Eight candidates per test or validation object, first sample, silhouette selection, and reference oracle |
| [`matched_representation_full_originals.json`](matched_representation_full_originals.json) | Matched output heads with a frozen D8 conditioner on 819/90/90 original eight-view inputs, three seeds |
| [`matched_representation_peak_strata.json`](matched_representation_peak_strata.json) | Repeat training with a teacher-peak stratification, fixed seeds, and GPU variability in the three-layer head |
| [`representation_oracle_metrics.json`](representation_oracle_metrics.json) | Direct compression of 90 test teacher profiles |
| [`latent_variance_audit.json`](latent_variance_audit.json) | Mean between-object variance of archived VAE means and variance of their augmented training latents |

The archived M2 and 10%-dropout M3a latent recipes retain each posterior mean and add eight draws with fixed standard deviation 0.5. The between-object variance averaged across coordinates is approximately 0.00370. It is 1.64% of the measured average augmented variance before whitening. The ratio describes second moments of the training latents.

## Rerun with the matching inputs

The repository contains the checkpoints, M2 and M3a latent normalization arrays, and the ordered split. Reruns also require the experiment inputs below. A reconstruction with newly exported intrinsics is a separate experiment.

- `LSOP_DATA_ROOT` points to the archived workspace. Teacher arrays and profile metadata are read from `output/gso_d4/<object>/profiles/`. Scan comparisons also require the per-object normalization record at `output/gso_d5/<object>/meta.json`. The independent geometry run expects D8 predictions in `d8_mean_pool_test/<object>_prof.npy` and M3b γ=1.5 predictions in `m3b_preray_sg15_test/profiles/<object>_prof.npy`.
- `LSOP_GSO_RENDERS` points to original object directories with `poses.json` and `images/view_NNNN.png`. Optional `LSOP_GSO_RENDER_ARCHIVES` points to `renders-*.tar` files with the same structure under `renders/`. The original fixed frames are 0, 6, 12, 18, 24, 30, 36 and 42. The `server_original` count refers to loose original files supplied to the run.
- `LSOP_GSO_TEST_MESHES` and `LSOP_GSO_TRAIN_MESHES` can override the GLB directories for scan experiments. Independent geometry's `--download` pulls the pinned test meshes and records the hashes. See the [test mesh manifest](mesh_sources.json). The nearest-reference check reads the training IDs and SHA-256 values from its released JSON and expects those GLBs from the same pinned collection.
- The numeric scripts use NumPy, SciPy, Pillow, PyTorch and Torchvision as applicable. Independent mesh evaluation also uses Requests and Trimesh. The camera audit uses Pyrender with an OpenGL backend. Set `PYOPENGL_PLATFORM=egl` on a compatible headless Linux setup.
- Outputs go to `./audit_outputs` by default. Set `LSOP_AUDIT_OUTPUT` to change the destination. The archived public JSON files stay available for comparison.

```sh
export LSOP_DATA_ROOT=/path/to/archived/experiment
export LSOP_GSO_RENDERS=/path/to/original/renders
python code/audits/independent_geometry.py --download
python code/audits/independent_geometry.py
python code/audits/camera_export_audit.py
python code/audits/distribution_metrics.py
python code/audits/image_reranking.py --require-complete --output image_reranking_all_originals.json
python code/audits/representation_oracle.py
python code/audits/matched_representation.py --require-complete --train-ray-cap 3072 --output matched_representation_full_originals.json
python code/audits/matched_representation.py --require-complete --train-ray-cap 3072 --stratify-peaks --output matched_representation_peak_strata.json
python code/audits/generation_nearest_reference.py
```

When `LSOP_DATA_ROOT` contains the original checkpoint or diffusion sidecar file, the corresponding audit reads it first. Otherwise it reads the copy under `weights/` or `data/audit_configs/`. The image-only audit uses `m3a_cond` (condition dropout 0.1). The `m3a_cond_dd0` checkpoint uses zero condition dropout. The legacy CFG sweep mixed object and sample axes. Use the original-image reranking file for the corrected object-level procedure.
