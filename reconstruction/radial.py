"""Matched profile and six-layer heads over the released D8 conditioner."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.nn.functional import silu


ROOT = Path(__file__).resolve().parents[1]
BINS = 96
RMAX = 2.2516660690307617


class MatchedHead(nn.Module):
    def __init__(self, mode, features):
        super().__init__()
        self.mode = mode
        self.ray = nn.Linear(features, 128)
        self.layers = nn.ModuleList([nn.Linear(128, 128) for _ in range(3)])
        self.modulations = nn.ModuleList([nn.Linear(512, 256) for _ in range(3)])
        self.out = nn.Linear(128, BINS if mode == "sop" else 12)

    def forward(self, context, rays):
        x = self.ray(rays)
        for layer, affine in zip(self.layers, self.modulations, strict=True):
            scale, bias = affine(context).chunk(2, dim=-1)
            x = silu(layer(x) * (1 + scale[:, None]) + bias[:, None])
        result = self.out(x)
        if self.mode == "sop":
            return result.softmax(-1)
        centers, logits = result.chunk(2, dim=-1)
        centers = centers.sigmoid() * (BINS - 1)
        weights = logits.softmax(-1)
        lower = centers.floor().long().clamp(0, BINS - 2)
        share = centers - lower
        mass = x.new_zeros((*x.shape[:-1], BINS))
        return mass.scatter_add(-1, lower, (1 - share) * weights).scatter_add(-1, lower + 1, share * weights)


class Radial:
    def __init__(self, encoder, checkpoints, up, device):
        sys.path.insert(0, str(ROOT / "code"))
        from d8_train_full import IMG_T, Model, ray_encodings
        from m3a_train_cond import encode_cond

        up = np.asarray(up, dtype=np.float64)
        if up.shape != (3,) or not np.isfinite(up).all() or not np.isclose(np.linalg.norm(up), 1.):
            raise ValueError("Expected a unit world_up vector for radial inference")
        axis = np.eye(3)[np.argmin(np.abs(up))]
        x = axis - up * (up @ axis)
        x /= np.linalg.norm(x)
        self.basis = np.stack((x, np.cross(up, x), up))
        self.device, self.transform, self.condition = device, IMG_T, encode_cond
        self.encoder = Model(fusion="mean_pool").to(device).eval()
        self.encoder.load_state_dict(torch.load(encoder, map_location="cpu", weights_only=True))
        pe, directions = ray_encodings()
        self.rays = pe.to(device)
        self.angular = cKDTree(np.asarray(directions, dtype=np.float64))
        self.heads = {}
        for mode, path in checkpoints.items():
            model = MatchedHead(mode, pe.shape[-1])
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            self.heads[mode] = model.to(device).eval()

    @torch.inference_mode()
    def __call__(self, views, points, anchor):
        photos, poses = [], []
        for view in views:
            mask = view.mask.repeat(2, 0).repeat(2, 1)
            photos.append(self.transform(Image.fromarray(np.where(mask[..., None], view.rgb, 200))))
            a, b, c = self.basis @ view.position
            az, el = np.arctan2(b, a), np.arctan2(c, np.hypot(a, b))
            poses.append([np.sin(az), np.cos(az), np.sin(el), np.cos(el)])
        images = torch.stack(photos)[None].to(self.device)
        features = torch.as_tensor(np.asarray(poses), dtype=torch.float32, device=self.device)[None]
        context = self.condition(self.encoder, images, features)
        radii = np.linalg.norm(points, axis=1)
        unit = points @ self.basis.T / np.maximum(radii, 1e-8)[:, None]
        distance, rays = self.angular.query(unit, k=4)
        weights = 1. / np.maximum(distance, 1e-6)**2
        weights /= weights.sum(axis=1, keepdims=True)
        scale = max(np.quantile(np.linalg.norm(anchor, axis=1), .95), 1e-4)
        centers = radii / (scale * RMAX) * (BINS - 1)
        output = {}
        for mode, head in self.heads.items():
            profile = np.concatenate([head(context, chunk[None])[0].cpu().numpy()
                                      for chunk in self.rays.split(1024)])
            result = []
            for start in range(0, len(points), 4096):
                part = slice(start, start + 4096)
                mass = (profile[rays[part]] * weights[part, :, None]).sum(axis=1)
                mass /= np.maximum(mass.sum(axis=1, keepdims=True), 1e-8)
                offsets = np.arange(BINS) - centers[part, None]
                result.append((mass * np.exp(-.5 * offsets**2)).sum(axis=1))
            output[mode] = np.concatenate(result).astype(np.float32)
        return output
