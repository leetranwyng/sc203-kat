"""Grounding DINO, Depth Pro, and Qwen assets for the B/C runtime."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

QWEN_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
QWEN_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
BERT_ID = "google-bert/bert-base-uncased"
BERT_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
SNAPSHOTS = {
    "qwen_model": {"repo": QWEN_ID, "sha": QWEN_REVISION},
    "bert_base_uncased": {"repo": BERT_ID, "sha": BERT_REVISION},
}
CHECKPOINTS = {
    "groundingdino_swint_ogc.pth": {
        "url": "https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth",
        "bytes": 693997677,
        "sha256": "3b3ca2563c77c69f651d7bd133e97139c186df06231157a64c507099c52bc799",
    },
    "depth_pro.pt": {
        "url": "https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt",
        "bytes": 1904446787,
        "sha256": "3eb35ca68168ad3d14cb150f8947a4edf85589941661fdb2686259c80685c0ce",
    },
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def fetch_checkpoint(path, spec):
    path = Path(path)
    if path.is_file():
        if path.stat().st_size == spec["bytes"] and sha256(path) == spec["sha256"]:
            return
        raise ValueError(f"Checkpoint size or checksum mismatch: {path}. Use a verified asset root.")
    partial = path.with_suffix(".partial")
    for attempt in range(6):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset >= spec["bytes"]:
                if offset == spec["bytes"] and sha256(partial) == spec["sha256"]:
                    os.replace(partial, path)
                    return
                raise ValueError(f"Existing partial checkpoint is invalid: {partial}")
            if shutil.disk_usage(path.parent).free < spec["bytes"] - offset + 3 * 2**30:
                raise ValueError(f"Insufficient disk space to download {path.name}. Use model_input.")
            headers = {"Accept-Encoding": "identity"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            print(f"Download {path.name}, attempt {attempt + 1}/6 at {offset / 2**20:.0f} MiB", flush=True)
            with urlopen(Request(spec["url"], headers=headers), timeout=180) as response:
                resumed = response.status == 206
                if resumed and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise OSError("Unexpected Content-Range")
                with partial.open("ab" if resumed else "wb") as writer:
                    shutil.copyfileobj(response, writer, length=2**20)
            if partial.stat().st_size != spec["bytes"]:
                raise OSError(f"Truncated checkpoint: {partial}")
            if sha256(partial) != spec["sha256"]:
                raise ValueError(f"Downloaded checkpoint checksum mismatch: {partial}")
            os.replace(partial, path)
            return
        except OSError:
            if attempt == 5:
                raise
            time.sleep(min(2**attempt, 20))


def prepare_assets(cfg, output):
    from huggingface_hub import HfApi, hf_hub_download

    root = Path(cfg["asset_input"] or cfg["asset_root"]).resolve()
    manifest_path = root / "assets_manifest.json"
    if cfg["asset_input"]:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if any(existing["snapshots"].get(key) != spec for key, spec in SNAPSHOTS.items()):
            raise ValueError("model_input does not match the pinned Qwen and BERT revisions")
        for key in SNAPSHOTS:
            if not (root / key / "config.json").is_file() or not list((root / key).glob("*.safetensors")):
                raise ValueError(f"model_input is missing model files for {key}")
        for name, spec in CHECKPOINTS.items():
            path = root / "checkpoints" / name
            if not path.is_file() or path.stat().st_size != spec["bytes"] or sha256(path) != spec["sha256"]:
                raise ValueError(f"model_input is missing the verified {name}")
    else:
        root.mkdir(parents=True, exist_ok=True)
        api = HfApi()
        for key, spec in SNAPSHOTS.items():
            info = api.model_info(spec["repo"], revision=spec["sha"], files_metadata=True)
            if info.sha != spec["sha"]:
                raise ValueError(f"Unexpected revision for {spec['repo']}")
            file_types = (".json", ".safetensors", ".txt", ".model", ".jinja")
            files = [f for f in info.siblings if "/" not in f.rfilename and f.rfilename.endswith(file_types)]
            target = root / key
            to_fetch = [
                f for f in files
                if not (target / f.rfilename).is_file()
                or f.size != (target / f.rfilename).stat().st_size
            ]
            if shutil.disk_usage(root).free < sum(f.size or 0 for f in to_fetch) + 3 * 2**30:
                raise ValueError(f"Insufficient disk space for {spec['repo']}. Use model_input.")
            for f in files:
                path = Path(hf_hub_download(spec["repo"], f.rfilename, revision=spec["sha"], local_dir=str(target)))
                if f.size is not None and path.stat().st_size != f.size:
                    raise ValueError(f"Unexpected file size: {path}")
            if not list(target.glob("*.safetensors")):
                raise ValueError(f"Missing safetensors checkpoint: {spec['repo']}")
        ckpt_dir = root / "checkpoints"
        ckpt_dir.mkdir(exist_ok=True)
        for name, spec in CHECKPOINTS.items():
            fetch_checkpoint(ckpt_dir / name, spec)
        atomic_json(manifest_path, {
            "model_id": QWEN_ID, "snapshots": SNAPSHOTS, "files": CHECKPOINTS, "root": str(root),
        })
    atomic_json(output, {
        "model_id": QWEN_ID, "snapshots": SNAPSHOTS, "files": CHECKPOINTS, "root": str(root),
    })


if __name__ == "__main__":
    config_path, output_path = map(Path, sys.argv[1:])
    prepare_assets(json.loads(config_path.read_text(encoding="utf-8")), output_path)
