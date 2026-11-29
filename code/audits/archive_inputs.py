
"""Use archived turntable images, split IDs, and the released D8 conditioner."""
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import tarfile

import numpy as np
from PIL import Image
import torch

from audit_paths import E0, HERE, REPO, read_json, splits, write_json

sys.path.insert(0, str(REPO / "code"))

from d8_train_full import IMG_T, Model as D8Model, ray_encodings
from m3a_train_cond import encode_cond

FRAMES = tuple(range(0, 48, 6))


def read_weights(module, path, device):
    path = Path(path)
    if not path.is_file():
        path = REPO / "weights" / (path.parent.name + "_" + path.name)
    module.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return module.to(device).eval()


class Renders:
    def __init__(self, directory=None, originals=None):
        self.directory = Path(directory) if directory else None
        originals = originals or os.environ.get("LSOP_GSO_RENDERS")
        self.originals = Path(originals) if originals else None
        archives = os.environ.get("LSOP_GSO_RENDER_ARCHIVES")
        paths = sorted(Path(archives).glob("renders-*.tar")) if archives else ()
        self.archives = []
        self.owner = {}
        derived = set()
        if self.directory:
            derived = {p.name for p in self.directory.iterdir() if (p / "poses.json").is_file()}
        for path in paths:
            arc = tarfile.open(path, "r:")
            self.archives.append(arc)
            for member in arc.getmembers():
                parts = member.name.split("/")
                if len(parts) == 3 and parts[0] == "renders" and parts[2] == "poses.json":
                    if parts[1] in self.owner:
                        raise ValueError(f"Duplicate original renders: {parts[1]}")
                    self.owner[parts[1]] = arc
        self.server_names = set()
        if self.originals:
            self.server_names = {p.name for p in self.originals.iterdir() if (p / "poses.json").is_file()}
        self.names = set(self.owner) | self.server_names | derived

    def source_counts(self, names):
        return {
            "archive_original": sum(n in self.owner for n in names),
            "server_original": sum(n not in self.owner and n in self.server_names for n in names),
            "rerendered": sum(n not in self.owner and n not in self.server_names for n in names),
        }

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for arc in self.archives:
            arc.close()

    def read(self, name, relative):
        if name in self.server_names and name not in self.owner:
            return (self.originals / name / relative).read_bytes()
        if name not in self.owner and self.directory is not None:
            return (self.directory / name / relative).read_bytes()
        member = self.owner[name].extractfile(f"renders/{name}/{relative}")
        if member is None:
            raise FileNotFoundError(f"{name}/{relative}")
        with member:
            return member.read()

    def views(self, name, frames=FRAMES):
        meta = json.loads(self.read(name, "poses.json"))
        source = [meta["views"][i] for i in frames]
        pics = []
        for i in frames:
            with Image.open(BytesIO(self.read(name, f"images/view_{i:04d}.png"))) as photo:
                pics.append(photo.convert("RGB"))
        return meta, source, pics

def encoding(encoder, photos, views, device):
    imgs = torch.stack([IMG_T(im) for im in photos])[None].to(device)
    az = np.asarray([v["az"] for v in views])
    el = np.asarray([v["el"] for v in views])
    encoded = np.stack((np.sin(az), np.cos(az), np.sin(el), np.cos(el)), axis=1)
    feats = torch.tensor(encoded, dtype=torch.float32, device=device)[None]
    return encode_cond(encoder, imgs, feats)

def load_encoder(device):
    return read_weights(D8Model(fusion="mean_pool"), E0 / "d8_mean_pool/model.pt", device)

def teacher(name):
    path = E0 / "output" / "gso_d4" / name / "profiles"
    return (
        np.load(path / "profiles.npy").reshape(8192, 96).astype(np.float32),
        np.load(path / "coverage.npy").reshape(-1).astype(np.float32),
        np.load(path / "depth_peak.npy").reshape(-1).astype(np.float32),
        float(read_json(path / "meta.json")["rmax"]),
    )
