"""Launch the independent SymPL + Orient Anything V2 B/C Kaggle runtime."""
from __future__ import annotations

import argparse
import ast
import functools
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from .assets import QWEN_ID, QWEN_REVISION, atomic_json, sha256
from .oa2 import OA2_COMMIT, OA2_FILENAME, OA2_ID, OA2_REPO, OA2_REVISION, OA2_SHA256, OA2Orientation

ROOT = Path(__file__).resolve().parents[3]
PROFILE = ROOT / "profiles" / "sympl"
HISTORICAL_BASE_COMMIT = "cc722ce3ba68264e34dd7c640ecd6029009629b1"
OA2_PACKAGES = (
    "numpy==1.26.4", "Pillow==11.3.0", "einops==0.8.1", "huggingface-hub==0.36.0",
    "timm==1.0.22", "scipy==1.15.3", "rembg==2.0.67", "onnxruntime==1.22.1",
    "opencv-python-headless==4.11.0.86", "safetensors==0.6.2",
)


def _stage(name, ns):
    path = PROFILE / name
    print(f"SymPL runtime stage: {name}", flush=True)
    ns["__file__"] = str(path)
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ns)


def _check_output(*args, cwd=None, env=None):
    return subprocess.check_output(list(map(str, args)), cwd=cwd, env=env, text=True).strip()


def _run(*args, cwd=None, env=None):
    return subprocess.run(list(map(str, args)), cwd=cwd, env=env, check=True)


def _patch_depth_device(repo):
    """Apply the same device correction as the previously executed OA2 notebook."""
    path = repo / "sympl" / "vision_modules" / "depth.py"
    old = "        image = self.depth_transform(image)"
    new = (
        old + "\n"
        "        # Match Depth Pro weights after CPU/GPU offload.\n"
        "        depth_parameter = next(self.depth_model.parameters())\n"
        "        image = image.to(device=depth_parameter.device, dtype=depth_parameter.dtype)"
    )
    text = path.read_text(encoding="utf-8")
    if text.count(new) == 2:
        return
    if text.count(old) != 2 or new in text:
        raise RuntimeError("Pinned Depth Pro device patch target changed")
    updated = text.replace(old, new)
    ast.parse(updated)
    path.write_text(updated, encoding="utf-8")


def _oa2_setup(ns, keep_images):
    work = ns["WORK"] / "oa2"
    out = ns["OUT"]
    work.mkdir(parents=True, exist_ok=True)
    repo = work / "repo"
    if not (repo / ".git").is_dir():
        _run("git", "init", str(repo))
        _run("git", "remote", "add", "origin", OA2_REPO, cwd=repo)
    if _check_output("git", "remote", "get-url", "origin", cwd=repo) != OA2_REPO:
        raise RuntimeError("Unexpected OA2 repository in runtime cache")
    if subprocess.run(
        ["git", "cat-file", "-e", f"{OA2_COMMIT}^{{commit}}"], cwd=repo,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    ).returncode:
        _run("git", "fetch", "--depth", "1", "origin", OA2_COMMIT, cwd=repo)
    _run("git", "checkout", "--detach", OA2_COMMIT, cwd=repo)
    if _check_output("git", "rev-parse", "HEAD", cwd=repo) != OA2_COMMIT:
        raise RuntimeError("OA2 checkout does not match pinned implementation")

    env = ns["BOOT_ENV"].copy()
    env.pop("PYTHONPATH", None)
    env.update(HF_HUB_DISABLE_XET="1", PYTHONNOUSERSITE="1")
    uv = ns["UV"]
    venv = work / "venv"
    python = venv / "bin" / "python"
    _run(uv, "python", "install", "3.11", env=env)
    if not python.is_file():
        _run(uv, "venv", "--python", "3.11", "--managed-python", venv, env=env)
    _run(python, "-c", "import sys; assert sys.version_info[:2] == (3,11)", env=env)
    _run(uv, "pip", "install", "--python", python, "--no-cache", "--index-url",
         "https://download.pytorch.org/whl/cu124", "torch==2.4.1", "torchvision==0.19.1", env=env)
    _run(uv, "pip", "install", "--python", python, "--no-cache", *OA2_PACKAGES, env=env)
    probe = (
        "import torch,torchvision; "
        "from vision_tower import VGGT_OriAny_Ref; "
        "from utils.app_utils import preprocess_images,val_fit_alpha; "
        "assert torch.cuda.device_count()==1; "
        "assert (torch.ones(1,device='cuda:0')+1).item()==2; "
        "print('OA2 imports and GPU compute passed',torch.__version__,torchvision.__version__)"
    )
    _run(python, "-c", probe, cwd=repo, env=dict(env, CUDA_VISIBLE_DEVICES=ns["GPU_IDS"][1]))
    fetch = (
        "from huggingface_hub import hf_hub_download;"
        "import sys;"
        "print(hf_hub_download(sys.argv[1],sys.argv[2],revision=sys.argv[3],local_dir=sys.argv[4]))"
    )
    weights = Path(_check_output(
        python, "-c", fetch, OA2_ID, OA2_FILENAME, OA2_REVISION, work / "weights", env=env,
    ).splitlines()[-1])
    if sha256(weights) != OA2_SHA256:
        raise RuntimeError("OA2 checkpoint SHA-256 mismatch")
    (out / "oa2_environment.txt").write_text(
        _check_output(uv, "pip", "freeze", "--python", python, env=env) + "\n", encoding="utf-8",
    )
    signature = dict(
        code_revision=OA2_COMMIT, checkpoint_revision=OA2_REVISION, checkpoint_sha256=OA2_SHA256,
        adapter_sha256=sha256(Path(__file__).with_name("oa2.py")), preprocessing="official pad 518",
        precision="FP32 weights with FP16 autocast (historical OA2 runtime)", crop="tight RGB",
    )
    identity = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    ready_path = work / "config.json"
    result = dict(
        signature, repo=str(repo), python=str(python), weights=str(weights), identity=identity,
        cache=str(work / "cache"), source_dir=str(ROOT / "src"), gpu_uuid=ns["GPU_IDS"][1],
        config_path=str(ready_path), log=str(out / "oa2_worker.log"),
        keep_images=keep_images, cache_entries=768,
    )
    atomic_json(ready_path, result)
    return result


def source_preflight():
    """Resolve all B/C Python runtime inputs without a GPU or any weights."""
    files = [
        PROFILE / "01_prepare.py", PROFILE / "02_environment.py", PROFILE / "03_native_assets.py",
        PROFILE / "overlay/scripts/native.py", PROFILE / "overlay/scripts/patch.py",
        PROFILE / "overlay/scripts/sympl7b_device_map.py",
        PROFILE / "overlay/repo/sympl/configs/qwenvl2_5_7b_instruct.yaml",
        ROOT / "src/sc203_kat/sympl_trace/scripts/qwen120.py",
        ROOT / "src/sc203_kat/sympl_trace/scripts/trace_runtime.py",
        ROOT / "src/sc203_kat/runtime/kaggle.py", Path(__file__).with_name("assets.py"),
        Path(__file__).with_name("oa2.py"),
    ]
    for path in files:
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return {path.relative_to(ROOT).as_posix(): sha256(path) for path in files}


def setup_runtime(config):
    """Install pinned environments and return JSON config, Python and subprocess env."""
    checked_sources = source_preflight()
    if platform.system() != "Linux":
        raise RuntimeError("This runtime expects Kaggle Linux with T4 ×2. Use --preflight locally.")
    work = Path(config["runtime_dir"]).resolve()
    out = Path(config["output_dir"]).resolve()
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    from sc203_kat.runtime.kaggle import ensure_submodule, source_metadata

    ensure_submodule(ROOT, "sympl")
    submodule = source_metadata(ROOT, "sympl")
    ns = dict(
        __name__="__sympl_tta_bc_setup__", PROFILE_DIR=PROFILE, REPOSITORY_ROOT=ROOT,
        UPSTREAM_KEY="sympl", METHOD="sympl", RUNTIME_DIR=str(work), OUTPUT_DIR=str(out),
        METHOD_OPTIONS={}, SCOPE="paper_tasks_visibility", SANITY=config["mode"] == "sanity",
        MODEL_INPUT=config.get("model_input"), DATASET_INPUT=None, RESUME_INPUT=None,
    )
    _stage("01_prepare.py", ns)
    scripts = ns["SCRIPTS"]
    for name in ("qwen120.py", "trace_runtime.py"):
        shutil.copy2(ROOT / "src/sc203_kat/sympl_trace/scripts" / name, scripts / name)
    # Keep 03_native_assets and its compatibility patches, replacing only downloads
    # with a B/C inventory that does not need OA1 weights.
    (scripts / "assets.py").write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "from sc203_kat.sympl_tta_bc.assets import prepare_assets\n"
        "prepare_assets(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))\n",
        encoding="utf-8",
    )
    _stage("02_environment.py", ns)
    ns["ENV"]["PYTHONPATH"] += os.pathsep + str(ROOT / "src")
    _stage("03_native_assets.py", ns)
    _patch_depth_device(ns["REPO"])
    if ns["CFG"]["model_sha"] != QWEN_REVISION:
        raise RuntimeError("Qwen model revision mismatch")
    oa2 = _oa2_setup(ns, keep_images=config.get("keep_images", config["mode"] == "sanity"))
    env = ns["ENV"]
    env.update(HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="1")
    (out / "sympl_environment.txt").write_text(
        _check_output(ns["UV"], "pip", "freeze", "--python", ns["PY"], env=env) + "\n",
        encoding="utf-8",
    )
    atomic_json(out / "source_checkout.json", submodule)
    runtime = dict(
        base_commit=HISTORICAL_BASE_COMMIT, code_commit=_check_output("git", "rev-parse", "HEAD", cwd=ROOT),
        qwen_id=QWEN_ID, qwen_revision=QWEN_REVISION, oa2_id=OA2_ID, oa2_revision=OA2_REVISION,
        oa2_code_commit=OA2_COMMIT, oa2_sha256=OA2_SHA256, oa2_precision=oa2["precision"],
        oa2_identity=oa2["identity"], precision="fp16", placement={
            "qwen": "vision and early decoder layers GPU 0, remaining layers GPU 1",
            "orientation": "GPU 1 during OA2 inference, CPU between requests",
            "detector_depth": "GPU 1 during native calls, CPU between calls",
        },
        native_source_pins=json.loads((out / "source_lock.json").read_text(encoding="utf-8")),
        runtime_source_hashes=checked_sources, sympl_revision=submodule["commit"], gpu_uuids=ns["GPU_IDS"],
        hardware=_check_output("nvidia-smi", "--query-gpu=uuid,name,driver_version,memory.total",
                               "--format=csv,noheader,nounits"),
        oa2_export_images=oa2["keep_images"],
    )
    runtime["assets"] = json.loads((out / "assets_ready.json").read_text(encoding="utf-8"))
    ready = dict(
        config, runtime_dir=str(work), output_dir=str(out), repo=str(ns["REPO"]), scripts=str(scripts),
        weights=ns["CFG"]["weights"], assets=ns["CFG"]["assets"], oa2=oa2, runtime=runtime,
    )
    return ready, str(ns["PY"]), env


def load_model(ready, output_dir):
    """Build native SymPL and reader with an OA2 replacement and shared GPU placement."""
    import torch
    import yaml
    from box import Box
    from qwen120 import KaggleQwen
    import sympl.sympl_pipeline as pipeline

    repo = Path(ready["repo"])
    assets = Path(ready["assets"])
    model_cfg = Box(yaml.safe_load(
        (repo / "sympl/configs/qwenvl2_5_7b_instruct.yaml").read_text(encoding="utf-8"),
    ))
    model_cfg.vlm.update(
        pretrained_model=ready["weights"], quantization=None, max_pixels=None, max_new_tokens=1024,
    )
    model_cfg.detection.ckpt_path = str(assets / "checkpoints/groundingdino_swint_ogc.pth")
    model_cfg.depth.ckpt_path = str(assets / "checkpoints/depth_pro.pt")

    orientation_factory = pipeline.OrientationModule
    vlm_factory = pipeline.get_vlm_model_class
    pipeline.OrientationModule = lambda config, device: OA2Orientation(ready["oa2"])
    pipeline.get_vlm_model_class = lambda model_type: KaggleQwen
    try:
        model = pipeline.SymPL(model_cfg, device_vlm="cuda:0", device_vision="cpu")
    finally:
        pipeline.OrientationModule = orientation_factory
        pipeline.get_vlm_model_class = vlm_factory
    model.device_vision = "cuda:1"
    model.vlm_model.model = model.vlm_model.vlm_model
    model.vlm_model.model.requires_grad_(False)
    model.vlm_model.model.eval()

    def install_offload(owner, method, model_attr):
        original = getattr(owner, method)

        @functools.wraps(original)
        def execute(*args, **kwargs):
            module = getattr(owner, model_attr)
            owner.device = "cuda:1"
            try:
                module.to("cuda:1")
                with torch.cuda.device(1), torch.no_grad():
                    return original(*args, **kwargs)
            finally:
                module.to("cpu")
                owner.device = "cpu"
                gc.collect()
                with torch.cuda.device(1):
                    torch.cuda.empty_cache()

        setattr(owner, method, execute)

    install_offload(model.detection_module, "run_detection", "detection_model")
    install_offload(model.depth_module, "run_depth_intrinsic_estimation", "depth_model")
    actual = dict(ready["runtime"])
    actual["placement"] = dict(actual["placement"], qwen=model.vlm_model.model.hf_device_map)
    actual["processor"] = model.vlm_model.processor.image_processor.to_dict()
    model.tta_bc_runtime = actual
    atomic_json(Path(output_dir) / "runtime_environment.json", actual)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", type=Path, help="B/C experiment config")
    mode.add_argument("--preflight", action="store_true", help="Validate source-only runtime paths")
    args = parser.parse_args()
    if args.preflight:
        print(json.dumps(source_preflight(), indent=2))
        return
    config = json.loads(args.config.read_text(encoding="utf-8"))
    ready, python, env = setup_runtime(config)
    path = Path(ready["runtime_dir"]) / "bc_worker_ready.json"
    atomic_json(path, ready)
    _run(python, "-u", "-m", "sc203_kat.sympl_tta_bc.worker", "--config", path,
         cwd=ready["repo"], env=env)


if __name__ == "__main__":
    main()
