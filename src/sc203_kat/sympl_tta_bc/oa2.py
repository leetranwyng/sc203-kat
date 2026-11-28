"""Pinned OA2 model server and its native SymPL orientation adapter."""
from __future__ import annotations

from contextlib import redirect_stdout
import hashlib
import json
import math
import os
from pathlib import Path
import selectors
import shutil
import subprocess
import sys
import traceback

from .assets import atomic_json

OA2_REPO = "https://github.com/SpatialVision/Orient-Anything-V2.git"
OA2_COMMIT = "73b11c9dc83e84daeb563d0c766831f2c66b0a18"
OA2_ID = "Viglong/OriAnyV2_ckpt"
OA2_REVISION = "34fe2ecbdb987a0fb98437af00600f22a0fdfb99"
OA2_FILENAME = "demo_ckpts/rotmod_realrotaug_best.pt"
OA2_SHA256 = "7b6b7f258d32b95123b9d023005ecca357d8ab944fb83476f532d3cf7a2295eb"


def crop_hash(image):
    """Match the historical adapter's RGB size + pixel digest."""
    return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


def front_vector(azimuth, elevation, roll):
    az, el, roll = map(math.radians, (azimuth, elevation, roll))
    return [
        -math.cos(roll) * math.sin(az) + math.sin(roll) * math.sin(el) * math.cos(az),
        math.sin(roll) * math.sin(az) + math.cos(roll) * math.sin(el) * math.cos(az),
        -math.cos(el) * math.cos(az),
    ]


def _infer(cfg, folder, model, preprocess, fit_alpha):
    import numpy as np
    from PIL import Image
    import torch

    torch.cuda.reset_peak_memory_stats()
    model.to("cuda:0")
    try:
        with Image.open(folder / "input.png") as source, torch.inference_mode():
            image = source.convert("RGB")
            if crop_hash(image) != folder.name:
                raise ValueError("OA2 cache crop hash does not match RGB input")
            batch = preprocess([image], mode="pad").to("cuda:0")[None]
            logits = model(batch).reshape(-1).float().cpu()
            del batch
        peak_gib = torch.cuda.max_memory_allocated() / 2**30
    finally:
        # GPU 1 also hosts a decoder tail and vision stages in the parent.
        model.to("cpu")
        torch.cuda.empty_cache()
    if logits.numel() != 900 or not torch.isfinite(logits).all():
        raise ValueError(f"Invalid orientation logits for {folder.name}")
    angles = [
        int(logits[:360].argmax()),
        int(logits[360:540].argmax()) - 90,
        int(logits[540:].argmax()) - 180,
    ]
    direction = front_vector(*angles)
    if not np.isclose(np.linalg.norm(direction), 1):
        raise ValueError("OA2 front vector is not a unit vector")
    alpha = float(fit_alpha(logits[:360].sigmoid().numpy()[None].copy())[0])
    result = {
        "identity": cfg["identity"], "model": OA2_ID, "revision": OA2_REVISION,
        "angles": angles, "direction_vector": direction, "symmetry_alpha": alpha,
        "crop_hash": folder.name, "frame": "SymPL camera: x right, y down, z away",
        "crop_policy": "RGB tight box + official pad", "peak_worker_allocated_gib": peak_gib,
    }
    with (folder / "logits.part").open("wb") as handle:
        np.save(handle, logits.numpy())
    os.replace(folder / "logits.part", folder / "logits.npy")
    atomic_json(folder / "result.json", result)


def serve(cfg):
    """Read one cache directory per line, reply only after its GPU memory is released."""
    import torch

    sys.path.insert(0, cfg["repo"])
    from vision_tower import VGGT_OriAny_Ref
    from utils.app_utils import preprocess_images, val_fit_alpha

    model = VGGT_OriAny_Ref(out_dim=900, dtype=torch.float16, nopretrain=True)
    state = torch.load(cfg["weights"], map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    del state
    model.eval().requires_grad_(False)
    wire = sys.stdout
    for line in sys.stdin:
        with redirect_stdout(sys.stderr):
            try:
                folder = Path(json.loads(line)["folder"])
                _infer(cfg, folder, model, preprocess_images, val_fit_alpha)
                reply = {"ok": True}
            except Exception as error:
                traceback.print_exc()
                reply = {"ok": False, "error": repr(error)}
        print(json.dumps(reply), file=wire, flush=True)


class OA2Orientation:
    """Run the pinned implementation in a persistent, isolated Python process."""

    def __init__(self, config):
        self.config = config
        self.process = None
        self.cache_misses = 0

    def _prune_cache(self, folder):
        """Bound ephemeral crop evidence LRUs without touching copied run outputs."""
        self.cache_misses += 1
        if self.cache_misses % 64:
            return
        entries = []
        for path in folder.parent.iterdir():
            if len(path.name) != 64 or not path.is_dir() or path.is_symlink():
                continue
            result = path / "result.json"
            if result.is_file():
                entries.append((result.stat().st_mtime, path))
        limit = int(self.config.get("cache_entries", 768))
        for _, stale in sorted(entries, reverse=True)[limit:]:
            if stale == folder:
                continue
            for name in ("input.png", "logits.npy", "result.json"):
                (stale / name).unlink(missing_ok=True)
            try:
                stale.rmdir()
            except OSError:
                pass

    def _ensure_server(self):
        if self.process is not None and self.process.poll() is None:
            return
        cfg = self.config
        env = os.environ.copy()
        env.update(
            CUDA_VISIBLE_DEVICES=cfg["gpu_uuid"],
            PYTHONPATH=cfg["source_dir"],
            PYTHONNOUSERSITE="1",
            PYTHONUNBUFFERED="1",
        )
        for key in ("VIRTUAL_ENV", "PYTHONHOME"):
            env.pop(key, None)
        with open(cfg["log"], "ab") as log:
            self.process = subprocess.Popen(
                [cfg["python"], "-u", "-m", __name__, cfg["config_path"]],
                cwd=cfg["repo"],
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
            )

    def close(self):
        process, self.process = self.process, None
        if process is None:
            return
        try:
            process.stdin.close()
            process.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            process.kill()
            process.wait()
        finally:
            process.stdout.close()

    def _request(self, folder):
        self._ensure_server()
        process = self.process
        try:
            process.stdin.write((json.dumps({"folder": str(folder)}) + "\n").encode())
            process.stdin.flush()
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                if not selector.select(timeout=900):
                    raise TimeoutError("OA2 worker did not respond for 900 seconds")
            payload = process.stdout.readline()
            if not payload:
                raise RuntimeError("OA2 worker exited during inference")
            reply = json.loads(payload)
            if not reply["ok"]:
                raise RuntimeError(reply["error"])
        except Exception as error:
            self.close()
            raise RuntimeError(f"OA2 inference failed; inspect {self.config['log']}") from error

    def run_orientation_estimation(self, image, category=None, bbox=None, **sympl_args):
        import numpy as np
        import torch

        source = image.convert("RGB")
        crop = source if bbox is None else source.crop(tuple(bbox))
        if min(crop.size) <= 0:
            raise ValueError(f"Invalid OA2 viewer crop: {bbox!r}")
        key = crop_hash(crop)
        cfg = self.config
        folder = Path(cfg["cache"]) / cfg["identity"] / key
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "result.json"
        evidence = json.loads(path.read_text()) if path.is_file() else {}
        cached = (
            evidence.get("identity") == cfg["identity"]
            and evidence.get("crop_hash") == key
            and (folder / "input.png").is_file()
            and (folder / "logits.npy").is_file()
        )
        if not cached:
            crop.save(folder / "input.part", format="PNG")
            os.replace(folder / "input.part", folder / "input.png")
            with torch.cuda.device(1):
                torch.cuda.empty_cache()
            self._request(folder)
            evidence = json.loads(path.read_text(encoding="utf-8"))
            self._prune_cache(folder)
        else:
            os.utime(path, None)
        vector = np.array(evidence["direction_vector"], dtype=float)
        if (
            evidence.get("identity") != cfg["identity"] or evidence.get("crop_hash") != key
            or vector.shape != (3,) or not np.isfinite(vector).all() or not np.isclose(np.linalg.norm(vector), 1)
        ):
            raise ValueError("Invalid cached OA2 result")
        self.last_evidence = dict(
            evidence, viewer=category, bbox=None if bbox is None else list(map(float, bbox)),
            cache_hit=cached,
        )
        if sympl_args.get("trace_save_dir"):
            destination = Path(sympl_args["trace_save_dir"]) / "oa2"
            destination.mkdir(parents=True, exist_ok=True)
            if cfg.get("keep_images", True):
                for name in ("input.png", "logits.npy"):
                    shutil.copyfile(folder / name, destination / name)
            atomic_json(destination / "orientation.json", self.last_evidence)
        azimuth, elevation, _ = evidence["angles"]
        return vector, float(azimuth), float(elevation)


if __name__ == "__main__":
    serve(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
