"""Pinned fresh Kaggle setup; no VQA smoke, scoring, gallery or sanity gating."""
import ast
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from . import OA2_CODE,OA2_REVISION,OA2_WEIGHT_HASH
from .storage import atomic,digest,file_hash

PACKAGE=Path(__file__).resolve().parent
ROOT=PACKAGE.parents[2]


def stage(name,ns):
    p=ROOT/'profiles/sympl'/name
    ns['__file__']=str(p);exec(compile(p.read_text(encoding='utf-8'),str(p),'exec'),ns)


def run(config):
    from sc203_kat.runtime.kaggle import ensure_submodule
    pipeline=config['pipeline']
    if pipeline not in ('apc_vis','sympl') or config['mode'] not in ('sanity','full'):raise ValueError('Invalid pipeline/mode')
    if sys.platform!='linux':raise RuntimeError('Inference setup targets Kaggle Linux T4 x2')
    ensure_submodule(ROOT,'sympl' if pipeline=='sympl' else 'apc_vis')
    work=Path(config['runtime_dir']);out=Path(config['output_dir'])
    ns=dict(__name__='__oa2_fullbench_setup__',PROFILE_DIR=ROOT/'profiles/sympl',REPOSITORY_ROOT=ROOT,
        UPSTREAM_KEY='sympl' if pipeline=='sympl' else 'apc_vlm',RUNTIME_DIR=str(work),OUTPUT_DIR=str(out),
        METHOD='sympl',SCOPE='paper_tasks_visibility',SANITY=False,METHOD_OPTIONS={},
        MODEL_INPUT=config.get('model_input'),DATASET_INPUT=None,RESUME_INPUT=None)
    # Reuse the proved Python3.10/uv bootstrap, CUDA12.4 tooling and native install.
    stage('01_prepare.py',ns)
    cfg=ns['CFG'];cfg.update(config,legacy_assets_source=str(ROOT/'profiles/sympl/overlay/scripts/assets.py'))
    if pipeline=='apc_vis':
        shutil.copytree(ROOT/'profiles/apc_vis/overlay/repo',ns['REPO'],dirs_exist_ok=True)
    scripts=work/'scripts'
    for p in (ROOT/'profiles/apc_vis/sources').glob('*.py'):
        if p.name in ('apc_qwen_adapter.py','apc_kaggle_memory.py','apc_kaggle_patches.py','apc_full_reference.py'):
            shutil.copy2(p,scripts/p.name)
    shutil.copy2(ROOT/'src/sc203_kat/sympl_trace/scripts/qwen120.py',scripts/'qwen120.py')
    # qwen120's optional tracer stays inactive; this run records all calls itself.
    shutil.copy2(ROOT/'src/sc203_kat/sympl_trace/scripts/trace_runtime.py',scripts/'trace_runtime.py')
    native=(ROOT/'profiles/sympl/overlay/scripts/native.py').read_text(encoding='utf-8')
    if pipeline=='apc_vis':
        native=native.replace("repo/'sympl/vision_modules/src'","repo/'apc/vision_modules/src'")
        native=native.replace("('GroundingDINO','ml-depth-pro','orient_anything','pytorch3d','segment-anything')", "('GroundingDINO','ml-depth-pro','orient_anything','omni3d','detectron2','pytorch3d','segment-anything')")
        native=native.replace("('segment-anything','ml-depth-pro','pytorch3d','GroundingDINO')", "('segment-anything','ml-depth-pro','detectron2','pytorch3d','GroundingDINO')")
    (scripts/'native.py').write_text(native)
    (scripts/'assets.py').write_text('from sc203_kat.oa2_fullbench.assets import run\nimport json,sys\nfrom pathlib import Path\nrun(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")),sys.argv[2])\n')
    (scripts/'patch.py').write_text('from sc203_kat.oa2_fullbench.patches import patch\nimport sys,json\nfrom pathlib import Path\nPath(sys.argv[3]).write_text(json.dumps(patch(Path(sys.argv[1]),Path(sys.argv[2]))))\n')
    ns['CONFIG'].write_text(json.dumps(cfg))
    stage('02_environment.py',ns)
    ns['ENV']['PYTHONPATH']+=os.pathsep+str(ROOT/'src')
    stage('03_native_assets.py',ns)
    env=ns['ENV'];uv=str(ns['UV']);aux=work/'oa2';aux.mkdir(exist_ok=True);repo=aux/'repo'
    def command(args):subprocess.run(args,env=env,check=True)
    if not (repo/'.git').exists():command(['git','clone','--no-checkout','--depth','1','https://github.com/SpatialVision/Orient-Anything-V2.git',str(repo)])
    command(['git','-C',str(repo),'fetch','--depth','1','origin',OA2_CODE]);command(['git','-C',str(repo),'checkout','--detach',OA2_CODE])
    py=aux/'venv/bin/python';command([uv,'python','install','3.11'])
    if not py.exists():command([uv,'venv','--python','3.11','--managed-python',str(py.parents[1])])
    def install(*args):command([uv,'pip','install','--python',str(py),'--no-cache',*args])
    install('--index-url','https://download.pytorch.org/whl/cu124','torch==2.4.1','torchvision==0.19.1')
    install('numpy==1.26.4','Pillow==11.3.0','einops==0.8.1','huggingface-hub==0.36.0','timm==1.0.22',
        'scipy==1.15.3','rembg==2.0.67','onnxruntime==1.22.1','opencv-python-headless==4.11.0.86','safetensors==0.6.2')
    fetch="from huggingface_hub import hf_hub_download; import sys; print(hf_hub_download('Viglong/OriAnyV2_ckpt','demo_ckpts/rotmod_realrotaug_best.pt',revision=sys.argv[1],cache_dir=sys.argv[2]))"
    weights=subprocess.check_output([str(py),'-c',fetch,OA2_REVISION,str(aux/'weights')],env=env,text=True).strip().splitlines()[-1]
    if file_hash(weights)!=OA2_WEIGHT_HASH:raise RuntimeError('Truncated or mismatched OA2 checkpoint')
    oa=dict(repo=str(repo),weights=weights,python=str(py),worker=str(PACKAGE/'oa2_worker.py'),gpu_uuid=ns['GPU_IDS'][1],
        repo_sha=OA2_CODE,weight_revision=OA2_REVISION,weight_sha256=OA2_WEIGHT_HASH,
        identity=digest([OA2_CODE,OA2_WEIGHT_HASH,file_hash(PACKAGE/'oa2_worker.py')]))
    atomic(aux/'config.json',oa)
    cfg.update(oa2=oa,seed=42,precision='Qwen FP16 SDPA, no quantization; native vision precision; official OA2 constructor dtype=float16',
        source_hash=digest({p.relative_to(ROOT).as_posix():file_hash(p) for base in [PACKAGE,ROOT/'profiles/apc_vis',ROOT/'profiles/sympl'] for p in sorted(base.rglob('*.py'))}),
        root=str(ROOT),code_commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        native_sources=json.loads((work/'source_lock.json').read_text(encoding='utf-8')),
        assets_manifest=json.loads((out/'assets_ready.json').read_text(encoding='utf-8')))
    atomic(work/'fullbench.json',cfg)
    env['PYTHONPATH']=os.pathsep.join([str(ROOT/'src'),str(scripts),str(ns['REPO']),
                                     str(ns['REPO']/('apc' if pipeline=='apc_vis' else 'sympl')/'vision_modules/src/orient_anything')])
    atomic(out/'environment_provenance.json',dict(gpu_uuid=ns['GPU_IDS'],python=ns['PY'],cuda=str(env.get('CUDA_HOME')),
          freezes=subprocess.check_output([uv,'pip','freeze','--python',ns['PY']],env=env,text=True)))
    # Exactly one independent inference session. No smoke or evaluator is called.
    args=['xvfb-run','-a','-s','-screen 0 1280x1024x24',ns['PY'],'-u','-m','sc203_kat.oa2_fullbench.run',str(work/'fullbench.json')]
    with (out/'worker.log').open('a',encoding='utf-8') as log:
        child=subprocess.Popen(args,env=env,cwd=ns['REPO'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        try:
            for line in child.stdout:print(line,end='',flush=True);log.write(line);log.flush()
            rc=child.wait()
        finally:
            if child.poll() is None:child.terminate();child.wait(timeout=30)
    if rc:raise RuntimeError(f'Worker exited {rc}; saved records and errors remain in {out}')


if __name__=='__main__':run(json.loads(Path(sys.argv[1]).read_text(encoding='utf-8')))
