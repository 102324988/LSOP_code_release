"""Frozen Vis-MVSNet and GeoMVSNet inference on calibrated crops."""
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch.nn.functional import pad


def angular_links(views, count, low, high, preferred, strict):
    centers = np.stack([view.position for view in views])
    directions = centers / np.linalg.norm(centers, axis=1, keepdims=True)
    angles = np.degrees(np.arccos(np.clip(directions @ directions.T, -1, 1)))
    links = {}
    for i, row in enumerate(angles):
        ids = [j for j in range(len(row)) if j != i and (not strict or low <= row[j] <= high)]
        links[i] = sorted(ids, key=lambda j: (not low <= row[j] <= high, abs(row[j] - preferred), j))[:count]
        if len(links[i]) < count:
            raise ValueError(f"View {i} has too few overlapping source views")
    return links


def camera_matrices(views, vertical_pad, scale, offset):
    matrices = np.zeros((len(views), 2, 4, 4), dtype=np.float32)
    bounds = np.zeros((len(views), 2), dtype=np.float32)
    for i, view in enumerate(views):
        matrices[i, 0] = np.eye(4)
        matrices[i, 0, :3, :3] = view.rotation
        matrices[i, 0, :3, 3] = -view.rotation @ view.position * scale
        intrinsics = np.diag([2., 2., 1.]) @ view.intrinsic
        intrinsics[:2, 2] += [offset, offset + vertical_pad]
        matrices[i, 1, :3, :3] = intrinsics
        distance = matrices[i, 0, 2, 3] / scale
        bounds[i] = [max(.07, distance - 1.28) * scale, (distance + 1.28) * scale]
        near, far = bounds[i]
        matrices[i, 1, 3] = [near, (far - near) / (4 * 63), 256, far]
    return matrices, bounds


class VisMVS:
    def __init__(self, source: Path, weights: Path, device):
        sys.path.insert(0, str(source.resolve()))
        from core.model_cas import Model

        model = Model()
        state = torch.load(weights, map_location="cpu", weights_only=True)["state_dict"]
        model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
        self.model = model.to(device).eval()
        self.device = device

    @torch.inference_mode()
    def depths(self, views, links):
        from utils.preproc import image_net_center

        arrays = [image_net_center(np.ascontiguousarray(v.rgb[..., ::-1])).transpose(2, 0, 1) for v in views]
        images = pad(torch.as_tensor(np.stack(arrays), device=self.device), (0, 0, 8, 8), mode="replicate")
        cameras, _ = camera_matrices(views, vertical_pad=8, scale=1., offset=0.)
        cameras = torch.as_tensor(cameras, device=self.device)
        output = {}
        for i, sources in links.items():
            query = {"ref": images[i:i + 1], "ref_cam": cameras[i:i + 1],
                     "srcs": images[sources][None], "srcs_cam": cameras[sources][None]}
            _, raw, confidence = self.model(query, (64, 32, 16), (4, 2, 1), mode="soft")
            depth = raw[0, 0, 4:-4].cpu().numpy()
            quality = confidence[-1][0, 0, 4:-4].cpu().numpy()
            output[i] = filtered(views[i], depth, quality)
        return output


class GeoMVS:
    def __init__(self, source: Path, weights: Path, device):
        os.environ.setdefault("MPLBACKEND", "Agg")
        sys.path.insert(0, str(source.resolve()))
        from models.geomvsnet import GeoMVSNet

        model = GeoMVSNet(4, [8, 8, 4, 4], [.5, .5, .5, 1], 8, 8, [8, 8, 4, 4])
        state = torch.load(weights, map_location="cpu", weights_only=True)["model"]
        model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
        self.model = model.to(device).eval()
        self.device = device

    @torch.inference_mode()
    def depths(self, views, links):
        photos = []
        height, width = views[0].rgb.shape[:2]
        for view in views:
            raw = cv2.copyMakeBorder(view.rgb, 0, (-height) % 64, 0, (-width) % 64, cv2.BORDER_REPLICATE)
            photos.append(torch.as_tensor(np.ascontiguousarray(raw.transpose(2, 0, 1)[None]),
                                         device=self.device, dtype=torch.float32) / 255.)
        cameras, bounds = camera_matrices(views, vertical_pad=0, scale=200., offset=-.5)
        output = {}
        for i, sources in links.items():
            ids = [i, *sources]
            stages, intrinsic = {}, {}
            for stage, factor in enumerate((.125, .25, .5, 1.), 1):
                matrices = cameras[ids].copy()
                matrices[:, 1, :2] *= factor
                key = f"stage{stage}"
                stages[key] = torch.as_tensor(matrices[None], device=self.device)
                intrinsic[key] = torch.as_tensor(matrices[0:1, 1, :3, :3], device=self.device)
            prediction = self.model([photos[j] for j in ids], stages, intrinsic,
                                    torch.as_tensor(bounds[i:i + 1], device=self.device))
            depth = prediction["depth"][0, :height, :width].cpu().numpy() / 200.
            confidence = prediction["photometric_confidence"][0, :height, :width].cpu().numpy()
            destination = views[i].mask.shape[::-1]
            depth = cv2.resize(depth, destination, interpolation=cv2.INTER_AREA)
            confidence = cv2.resize(confidence, destination, interpolation=cv2.INTER_AREA)
            output[i] = filtered(views[i], depth, confidence)
        return output


def filtered(view, depth, quality):
    valid = view.mask & np.isfinite(depth) & (depth > 0)
    depth = np.where(valid, depth, np.nan)
    points, y, x = view.backproject(depth)
    distant = np.linalg.norm(points, axis=1) > 1.60
    depth[y[distant], x[distant]] = np.nan
    return depth, np.where(np.isfinite(depth), np.nan_to_num(quality, nan=0).clip(0, 1), 0.)
