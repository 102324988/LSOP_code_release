"""Input layout shared by the revision audit entry points."""
import hashlib
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
E0 = Path(os.environ.get("LSOP_DATA_ROOT", "/root/e0lab/e0"))
HERE = Path(os.environ.get("LSOP_AUDIT_OUTPUT", Path.cwd() / "audit_outputs"))
RESULTS = REPO / "results" / "audits"
TEST_MESHES = Path(os.environ.get("LSOP_GSO_TEST_MESHES", HERE / "meshes_test"))
TRAIN_MESHES = Path(os.environ.get("LSOP_GSO_TRAIN_MESHES", HERE / "meshes_train"))


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def splits():
    info = read_json(REPO / "data" / "gso_split_seed42.json")
    return {key: info[f"{key}_names"] for key in ("train", "val", "test")}


def diffusion_file(model, filename):
    archived = E0 / model / filename
    if archived.is_file():
        return archived
    return REPO / "data" / "audit_configs" / model / filename
