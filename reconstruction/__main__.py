"""Reconstruct a calibrated object from RGB and foreground masks."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import torch

from .fusion import reconstruct
from .scene import digest, load_scene, write_ply
from .stereo import GeoMVS, VisMVS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--arm", choices=("joint", "guarded", "sop", "six_layer", "geomvsnet", "comparison", "geometry_pair"),
                        default="joint")
    parser.add_argument("--source", type=Path, required=True, help="Checkout of the upstream stereo network")
    parser.add_argument("--stereo-weights", type=Path, required=True)
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--sop-head", type=Path)
    parser.add_argument("--six-layer-head", type=Path)
    parser.add_argument("--match-swap-counts", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    artifact = {"stereo": args.stereo_weights}
    needs_heads = args.arm in ("sop", "six_layer", "comparison") or args.match_swap_counts
    if needs_heads:
        if not all((args.encoder, args.sop_head, args.six_layer_head)):
            parser.error("Radial and matched-count modes require the encoder and both heads")
        artifact.update(encoder=args.encoder, sop=args.sop_head, six_layer=args.six_layer_head)
    data, views, center, scale, inputs = load_scene(args.manifest)
    pairs = data.get("supplemental_pairs", [])
    if args.arm in ("guarded", "sop", "six_layer", "comparison", "geometry_pair"):
        indices = [i for pair in pairs for i in pair]
        if (len(pairs) < 2 or any(len(pair) != 2 for pair in pairs)
                or len(set(indices)) != len(indices) or any(type(i) is not int or i < 4 or i >= len(views) for i in indices)):
            parser.error("Witness selection requires at least two disjoint pairs among views after the first four")
    torch.set_num_threads(4)
    torch.manual_seed(260823206)
    cv2.setNumThreads(2)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    stereo_type = GeoMVS if args.arm == "geomvsnet" else VisMVS
    stereo = stereo_type(args.source, args.stereo_weights, device)
    radial = None
    if needs_heads:
        from .radial import Radial

        radial = Radial(args.encoder, {"sop": args.sop_head, "six_layer": args.six_layer_head},
                        data["world_up"], device)
    output = reconstruct(views, stereo, args.arm, pairs, radial, args.match_swap_counts)
    if device.type == "cuda":
        torch.cuda.synchronize()
    combined = args.arm in ("comparison", "geometry_pair")
    records = output.items() if combined else ((args.arm, output),)
    common = {"world_units": data["world_units"], "elapsed_seconds": perf_counter() - start,
              "timing_scope": "joint_and_guarded" if args.arm == "geometry_pair" else
              "all_comparison_arms" if combined else "one_arm",
              "device": str(device), "torch": torch.__version__, "peak_torch_cuda_bytes":
              torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
              "input_sha256": digest(args.manifest), "images": inputs,
              "weights": {key: digest(path) for key, path in artifact.items()}}
    for name, (points, metadata) in records:
        if not len(points):
            raise ValueError("No points survived calibrated stereo fusion")
        directory = args.output / name if combined else args.output
        directory.mkdir(parents=True, exist_ok=False)
        cloud = directory / "cloud.ply"
        write_ply(cloud, points * scale + center, data["world_units"])
        record = {"method": name, "point_count": len(points), "cloud_sha256": digest(cloud), **common, **metadata}
        (directory / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(f"{name}: {len(points)} vertices in {cloud}", flush=True)


if __name__ == "__main__":
    main()
