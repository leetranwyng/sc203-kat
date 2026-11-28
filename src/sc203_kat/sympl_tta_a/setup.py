"""Reuse the validated environment/profile, with A-owned assets and OA2 worker."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .common import atomic, file_sha, sha, source_hash
from .assets import OA2_REPO_SHA, OA2_WEIGHT_SHA, OA2_FILE_SHA

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[2]


def run_stage(name, namespace):
    path = ROOT/'profiles/sympl'/name
    namespace['__file__'] = str(path)
    exec(compile(path.read_text(encoding='utf-8'),str(path),'exec'),namespace)


def prepare(config):
    from sc203_kat.runtime.kaggle import ensure_submodule
    if sys.platform != 'linux':
        raise RuntimeError('GPU execution requires Kaggle Linux; local fixtures use --fixtures')
    ensure_submodule(ROOT,'sympl')
    work,out = Path(config['runtime_dir']),Path(config['output_dir'])
    ns = dict(__name__='__A_setup__',PROFILE_DIR=ROOT/'profiles/sympl',REPOSITORY_ROOT=ROOT,
              UPSTREAM_KEY='sympl',RUNTIME_DIR=str(work),OUTPUT_DIR=str(out),METHOD='sympl',
              SCOPE='paper_tasks_visibility',SANITY=config['mode']=='sanity',METHOD_OPTIONS={},
              MODEL_INPUT=config.get('model_input'),DATASET_INPUT=None,RESUME_INPUT=None)
    run_stage('01_prepare.py',ns)
    cfg = ns['CFG']
    cfg.update(legacy_assets_source=str(ROOT/'profiles/sympl/overlay/scripts/assets.py'))
    ns['CONFIG'].write_text(json.dumps(cfg))
    # The native setup launches this copied asset entry; it imports only A code.
    (work/'scripts/assets.py').write_text('from sc203_kat.sympl_tta_a.assets import run\nimport sys,json\nfrom pathlib import Path\nrun(json.loads(Path(sys.argv[1]).read_text()),sys.argv[2])\n')
    run_stage('02_environment.py',ns)
    ns['ENV']['PYTHONPATH'] += os.pathsep+str(ROOT/'src')
    run_stage('03_native_assets.py',ns)
    # Shared read-only Python utilities, not shared agents or pending commits.
    for name in ('trace_runtime.py','qwen120.py','shared_trace_input.py'):
        shutil.copy2(ROOT/'src/sc203_kat/sympl_trace/scripts'/name,work/'scripts'/name)
    # Restore the validated Depth Pro device alignment fix in the private copy.
    depth = work/'repo/sympl/vision_modules/depth.py'
    text = depth.read_text()
    old = '        image = self.depth_transform(image)'
    new = old+'\n        depth_parameter = next(self.depth_model.parameters())\n        image = image.to(device=depth_parameter.device, dtype=depth_parameter.dtype)'
    if text.count(old)!=2:
        raise RuntimeError('Unexpected native Depth Pro source')
    depth.write_text(text.replace(old,new))
    aux = work/'oa2'
    aux.mkdir(exist_ok=True)
    repo = aux/'repo'
    def git(*args):
        subprocess.run(['git',*args],env=ns['ENV'],check=True)
    if not (repo/'.git').exists():
        git('clone','--no-checkout','--depth','1','https://github.com/SpatialVision/Orient-Anything-V2.git',str(repo))
    git('-C',str(repo),'fetch','--depth','1','origin',OA2_REPO_SHA)
    git('-C',str(repo),'checkout','--detach',OA2_REPO_SHA)
    uv = str(ns['UV'])
    env = ns['ENV']
    py = aux/'venv/bin/python'
    subprocess.run([uv,'python','install','3.11'],env=env,check=True)
    if not py.exists():
        subprocess.run([uv,'venv','--python','3.11','--managed-python',str(py.parents[1])],env=env,check=True)
    def install(*args):
        subprocess.run([uv,'pip','install','--python',str(py),'--no-cache',*args],env=env,check=True)
    install('--index-url','https://download.pytorch.org/whl/cu124','torch==2.4.1','torchvision==0.19.1')
    install('numpy==1.26.4','Pillow==11.3.0','einops==0.8.1','huggingface-hub==0.36.0','timm==1.0.22',
            'scipy==1.15.3','rembg==2.0.67','onnxruntime==1.22.1','opencv-python-headless==4.11.0.86','safetensors==0.6.2')
    fetch = "from huggingface_hub import hf_hub_download; import sys; print(hf_hub_download('Viglong/OriAnyV2_ckpt','demo_ckpts/rotmod_realrotaug_best.pt',revision=sys.argv[1],cache_dir=sys.argv[2]))"
    weights = subprocess.check_output([str(py),'-c',fetch,OA2_WEIGHT_SHA,str(aux/'weights')],env=env,text=True).strip().splitlines()[-1]
    if file_sha(weights)!=OA2_FILE_SHA:
        raise RuntimeError('OA2 checkpoint checksum mismatch')
    oa = dict(repo=str(repo),weights=weights,python=str(py),worker=str(PACKAGE/'oa2_worker.py'),
              repo_sha=OA2_REPO_SHA,weight_revision=OA2_WEIGHT_SHA,weight_sha256=OA2_FILE_SHA,
              identity=sha([OA2_REPO_SHA,OA2_FILE_SHA,file_sha(PACKAGE/'oa2_worker.py')]),
              gpu_uuid=ns['GPU_IDS'][1])
    atomic(aux/'config.json',oa)
    cfg.update(config,oa2=oa,source_sha=source_hash(PACKAGE),precision='FP16 Qwen/OA2; FP32 soft prompt; no quantization',
               assets=str(Path(cfg['assets'])),weights=str(Path(cfg['assets'])/'qwen_model'),
               max_pixels=None,max_new_tokens=1024,quantization=None)
    atomic(work/'run_A.json',cfg)
    atomic(out/'setup_manifest.json',dict(oa2=oa,assets=json.loads((out/'assets_ready.json').read_text()),
          gpu_uuids=ns['GPU_IDS'],environment='Python 3.10/Torch 2.4.1/Transformers 4.57.1 + isolated OA2 Python 3.11'))
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT/'src'),str(work/'scripts'),str(work/'repo'),
                                       str(work/'repo/sympl/vision_modules/src/orient_anything')])
    env['SC203_A_CODE_ROOT'] = str(ROOT)
    # HF online remains available until official dataset preparation completes.
    command = [ns['PY'],'-u','-m','sc203_kat.sympl_tta_a.run','--config',str(work/'run_A.json')]
    with (out/'worker_A.log').open('a',encoding='utf-8') as log:
        child = subprocess.Popen(command,cwd=work/'repo',env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        try:
            for line in child.stdout:
                print(line,end='',flush=True);log.write(line);log.flush()
            code = child.wait()
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=30)
    if code:
        raise RuntimeError(f'A worker exited {code}; inspect worker_A.log and run_state.json; completed IDs are resumable')


if __name__=='__main__':
    prepare(json.loads(Path(sys.argv[1]).read_text()))
