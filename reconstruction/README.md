# Reconstruction from calibrated RGB

The default command uses joint visibility-aware stereo to export a PLY in the input camera coordinate system and a JSON run record. It requires calibrated, undistorted photographs and foreground masks. Reference geometry is only read by the separate scoring command.

## Install

Use Python 3.11 and a PyTorch wheel compatible with your GPU. The verified CUDA configuration uses PyTorch 2.8.0 and torchvision 0.23.0 with CUDA 12.9.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu129
python -m pip install -r reconstruction/requirements.txt
git clone https://github.com/jzhangbs/Vis-MVSNet.git vis-mvsnet
git -C vis-mvsnet checkout 0eb1074416da44341bf859ca7f2b51c01044329d
```

Use `vis-mvsnet/pretrained_model/vis/20000.tar` from the [upstream Vis-MVSNet repository](https://github.com/jzhangbs/Vis-MVSNet). Its SHA-256 is `4e172887e429e77759c56df2201f2b3c8978cca656992107947c6987a97be05a`. The source and weights remain with the upstream project.

## Run the packaged calibrated example

```bash
python -m benchmarks.make_example example
python -m reconstruction example/scene.json example_joint --source vis-mvsnet --stereo-weights vis-mvsnet/pretrained_model/vis/20000.tar
python -m benchmarks.score example/scene.json example_joint example/reference.ply example_score.json
```

The example generates an analytic ellipsoid, 16 RGB images, masks and camera poses. The reference PLY is excluded from the reconstruction command. This example verifies installation and coordinate units. Benchmark results use scanned objects. On CPU, pass `--device cpu`; learned stereo runs more slowly.

## Run your own scene

Use a schema-1 JSON like the generated `example/scene.json`. Image paths resolve relative to the manifest. Supply:

- `world_units` in metres (`m`) or millimetres (`mm`). All translations, the object center, and the object scale use these units.
- `object_center` and a positive `object_scale` approximating the object's radius. The unit of output geometry uses this unchanged coordinate frame.
- At least four spatially distinct views. Each view has an RGB path, a nonempty matching mask, a 3-by-3 pinhole intrinsic matrix in original pixel units, and a 4-by-4 OpenCV-style world-to-camera pose with positive camera Z.
- For witness-based arms, put the four anchor views first and give `supplemental_pairs` as disjoint pairs of zero-based view indices from the other images. For radial arms, give the unit `world_up` vector.

Run each method in a new output directory. `--arm guarded` uses geometry-only witness swaps with coverage protection. `--arm sop` and `--arm six_layer` use matched experimental profile heads. Run `--arm comparison` with the paths below to get all four outputs from the same stereo inference, common anchor and candidate pool. The three guarded arms use the same number of swaps per object. Timing in their run records includes generating all four outputs.

Use `--arm geometry_pair`, without radial checkpoints, to obtain joint stereo and geometry-only coverage protection from the same inference and final point budget.

```text
--encoder weights/d8_mean_pool_model.pt
--sop-head weights/matched/sop-7.pt
--six-layer-head weights/matched/six_layer-7.pt
```

| Matched checkpoint | SHA-256 |
| --- | --- |
| D8 encoder | `7aac2686903e0e1b134daeb27cf08980e5f59fa0d9b5d63778059e8704594de8` |
| SOP head, seed 7 | `1c3d2f7935c216a868966ea84db62f270eaa12c814c1f716c4b4e556e354a3b6` |
| Six-layer head, seed 7 | `eae300c640c9466073be4089a1f8c724123493cc9d1def16d7f1995275d83e19` |

## External comparisons

For GeoMVSNet, use commit `8ee8fd2cb06989f589e201cc9d15ad3189e4c563` and the DTU checkpoint from the [official repository](https://github.com/doubleZ0108/GeoMVSNet). Pass `--arm geomvsnet`, the checkout as `--source`, and the checkpoint as `--stereo-weights`. This adapter uses the fixed calibrated crops and common depth-fusion rules. It generates its own point cloud from the images.

For [COLMAP](https://colmap.github.io/faq.html#reconstruct-sparse-dense-model-from-known-camera-poses), install a CUDA-enabled release and run:

```bash
python -m benchmarks.colmap_known_poses example/scene.json example_colmap --colmap /path/to/colmap
```

Use `python -m benchmarks.score --help` for the observation mask, reference units and thresholds. With the official DTU scanner point cloud, observation mask and ground plane, the score is the fixed-view project protocol, using a common object region, a 20 mm distance cap and 4 mm F-score. Dataset access follows the [DTU](https://roboimagedata.compute.dtu.dk/?page_id=36) and [Skoltech3D](https://skoltech3d.appliedai.tech/) terms.
