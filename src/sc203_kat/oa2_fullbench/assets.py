"""Fullbench assets: OA1 is unused; SAM ViT-H is needed only by APC."""
import json
import shutil
import sys
from pathlib import Path
import urllib.request

from .storage import atomic, file_hash as file_sha

QWEN_SHA = 'cc594898137f460bfe9f0759e9844b3ce807cfb5'
OA2_REPO_SHA = '73b11c9dc83e84daeb563d0c766831f2c66b0a18'
OA2_WEIGHT_SHA = '34fe2ecbdb987a0fb98437af00600f22a0fdfb99'
OA2_FILE_SHA = '7b6b7f258d32b95123b9d023005ecca357d8ab944fb83476f532d3cf7a2295eb'


def run(cfg, dest):
    from huggingface_hub import HfApi, hf_hub_download
    root = Path(cfg.get('asset_input') or cfg['asset_root'])
    if cfg.get('asset_input'):
        old = json.loads((root/'assets_manifest.json').read_text(encoding='utf-8'))
        assert old['snapshots']['qwen_model']['sha'] == QWEN_SHA
        for path in ['qwen_model/config.json','bert_base_uncased/config.json',
                     'checkpoints/depth_pro.pt','checkpoints/groundingdino_swint_ogc.pth']:
            assert (root/path).is_file(), path
        
        if cfg['pipeline']=='apc_vis' and not (root/'checkpoints/sam_vit_h_4b8939.pth').is_file():
            raise FileNotFoundError('APC MODEL_INPUT requires SAM ViT-H checkpoint')
        atomic(dest,dict(old,root=str(root)))
        return
    root.mkdir(parents=True,exist_ok=True)
    api = HfApi()
    snapshots = {}
    repositories = [('qwen_model','Qwen/Qwen2.5-VL-7B-Instruct',QWEN_SHA),
                    ('bert_base_uncased','google-bert/bert-base-uncased','86b5e0934494bd15c9632b12f734a8a67f723594')]
    for name, repo, revision in repositories:
        info = api.model_info(repo, revision=revision, files_metadata=True)
        wanted = [f for f in info.siblings if '/' not in f.rfilename and
                  f.rfilename.endswith(('.json','.safetensors','.txt','.model','.jinja'))]
        remaining = sum(f.size or 0 for f in wanted if not (root/name/f.rfilename).is_file())
        if shutil.disk_usage(root).free < remaining + 2*2**30:
            raise RuntimeError('Insufficient temporary asset space; attach a prepared MODEL_INPUT')
        for f in wanted:
            hf_hub_download(repo,f.rfilename,revision=info.sha,local_dir=str(root/name))
        snapshots[name] = dict(repo=repo,sha=info.sha)
    checkpoints = root/'checkpoints'
    checkpoints.mkdir(exist_ok=True)
    sources = {
        'groundingdino_swint_ogc.pth':'https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth',
        'depth_pro.pt':'https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt'}
    if cfg['pipeline']=='apc_vis':
        sources['sam_vit_h_4b8939.pth']='https://huggingface.co/HCMUE-Research/SAM-vit-h/resolve/c9367b194bfe0113baa1e11b2dde6a801fbfe012/sam_vit_h_4b8939.pth'
    # Reuse the proven resumable downloader, not its OA1 asset selection.
    import ast
    source = Path(cfg['legacy_assets_source']).read_text(encoding='utf-8')
    tree = ast.parse(source)
    fn = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='download_checkpoint')
    import time
    from http.client import HTTPException
    namespace = dict(urllib=__import__('urllib'),shutil=shutil,hashlib=__import__('hashlib'),time=time,HTTPException=HTTPException)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'<native resumable downloader>','exec'),namespace)
    metadata = {}
    manifest = root/'assets_manifest.json'
    previous = json.loads(manifest.read_text(encoding='utf-8')) if manifest.exists() else {}
    for name,url in sources.items():
        path = checkpoints/name
        record = previous.get('files',{}).get(name,{})
        if not path.exists() or record.get('sha256') != file_sha(path):
            namespace['download_checkpoint'](url,path)
        metadata[name] = dict(url=url,bytes=path.stat().st_size,sha256=file_sha(path))
        atomic(manifest,dict(root=str(root),snapshots=snapshots,files=metadata))
    value = dict(root=str(root),model_id=cfg['model_id'],snapshots=snapshots,files=metadata,
                 orientation_backend='OA2; separate pinned environment; no OA1 weights',sam_called=cfg['pipeline']=='apc_vis')
    atomic(manifest,value)
    atomic(dest,value)


if __name__ == '__main__':
    run(json.loads(Path(sys.argv[1]).read_text(encoding='utf-8')),sys.argv[2])
