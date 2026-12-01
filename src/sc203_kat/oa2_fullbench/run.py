"""A single independent inference session; predictions/traces/errors/counts only."""
import json
import os
import random
import shutil
import signal
import sys
import time
import traceback
from pathlib import Path
import numpy as np
from .storage import atomic,digest,Journal
from .data import prepare
from .trace import Trace
from .sympl_relations import POLICY as SYMPL_RELATION_POLICY
from . import QWEN_REVISION,OA2_REVISION,DATASET_REVISION


def inference_input(row):
    """Gold and historical outputs are not accessible to pipeline implementations."""
    return {k:row[k] for k in ('row_id','question','options','category','image_path','image_sha256')}


def execute(cfg):
    import torch
    from apc_common import parse_option
    from .pipeline import Pipeline
    out=Path(cfg['output_dir']);out.mkdir(parents=True,exist_ok=True)
    rows,dataset=prepare(cfg,out)
    identity=dict(dataset=dataset,source_hash=cfg['source_hash'],pipeline=cfg['pipeline'],mode=cfg['mode'],
        qwen=QWEN_REVISION,oa2=cfg['oa2']['identity'],precision=cfg['precision'],seed=42,
        input_rows=[(r['row_id'],r['input_hash']) for r in rows],native_sources=cfg['native_sources'])
    manifest=dict(fingerprint=digest(identity),identity=identity,pipeline=cfg['pipeline'],code_commit=cfg['code_commit'],
        dataset_revision=DATASET_REVISION,official_total=dataset['official_total'],selected_rows=len(rows),shard=dataset['shard'],
        model_revisions=dict(qwen=QWEN_REVISION,oa2=OA2_REVISION,oa2_code=cfg['oa2']['repo_sha']),
        inference_config=dict(seed=42,qwen_dtype='float16',quantization=None,prompt_policy='native; original wording + ordered options',
            external_front_behind_reformulation=False,apc_orientation_scope='all native objects',sympl_orientation_scope='viewer only'),
        asset_manifest=cfg['assets_manifest'],native_sources=cfg['native_sources'],
        input_labels='labels.jsonl; not supplied to inference',
        changes_from_prior='official all-category manifest; original front/behind wording; exhaustive lossless traces; native selector unchanged; no historical crop precache')
    manifest['model_revisions'].update(grounding_dino=dict(source=cfg['native_sources']['GroundingDINO'],
        weights=cfg['assets_manifest'].get('files',{}).get('groundingdino_swint_ogc.pth')),
        depth_pro=dict(source=cfg['native_sources']['ml-depth-pro'],weights=cfg['assets_manifest'].get('files',{}).get('depth_pro.pt')))
    if cfg['pipeline']=='apc_vis':manifest['model_revisions']['sam']=dict(source=cfg['native_sources']['segment-anything'],
        weights=cfg['assets_manifest'].get('files',{}).get('sam_vit_h_4b8939.pth'))
    else:
        manifest['inference_config']['sympl_relation_adapter']=SYMPL_RELATION_POLICY
    journal=Journal(out,manifest,rows)
    if cfg.get('resume_input'):journal.restore(cfg['resume_input'])
    journal.restore(out) if (out/'run_manifest.json').exists() else None
    atomic(out/'run_manifest.json',manifest);journal.flush()
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    pipeline=None
    try:
        pipeline=Pipeline(cfg,out)
        manifest['effective_runtime']=json.loads((out/'effective_runtime.json').read_text(encoding='utf-8'));atomic(out/'run_manifest.json',manifest)
        for i,row in enumerate(rows):
            sid=row['row_id']
            if sid in journal.results:continue
            if shutil.disk_usage(out).free<float(cfg.get('disk_reserve_gib',1.5))*2**30:
                journal.status='stopped_disk_reserve';break
            folder=out/'evidence'/sid
            if folder.exists():
                # Retain an incomplete attempt instead of mixing its stale artifacts.
                archive=out/'incomplete_attempts'/sid;archive.parent.mkdir(exist_ok=True)
                n=0
                while archive.exists():n+=1;archive=archive.with_name(sid+'_'+str(n))
                folder.rename(archive)
            trace=Trace(out,row,manifest['model_revisions']);start=time.perf_counter()
            result=dict(row_id=sid,model=cfg['pipeline']+'_oa2',prediction=None,status='error',stage='input',
                reason=None,category=row['category'],question_id=row['question_id'],circular_group=row['circular_group'],
                is_flip=row['is_flip'],input_hash=row['input_hash'])
            def timeout(*_):raise TimeoutError('Row exceeded configured inference time limit')
            previous=signal.signal(signal.SIGALRM,timeout);signal.alarm(int(cfg.get('row_timeout_s',900)))
            for gpu in (0,1):torch.cuda.reset_peak_memory_stats(gpu)
            fatal=False
            try:
                raw=pipeline.run(inference_input(row),trace)
                value=str(raw or '').strip()
                if value.casefold() in ('left','right'):value='on the '+value.casefold()
                parsed=parse_option(value,row['options'])
                result.update(raw_output=raw,prediction=parsed,
                    status='method_failure' if value.lower().startswith('fail') else 'ok' if parsed else 'invalid',stage='reader')
                if 'reasoning category detection fail' in value.lower():result.update(status='unsupported',stage='category')
                if result['status']!='ok':result['reason']=value or 'No unambiguous answer option parsed'
            except Exception as exc:
                result.update(status='error',stage=trace.failed_stage or 'pipeline',reason=repr(exc),traceback=traceback.format_exc())
                fatal='CUDA error' in str(exc) or isinstance(exc,OSError)
                print(traceback.format_exc(),flush=True)
            finally:
                signal.alarm(0);signal.signal(signal.SIGALRM,previous)
                result.update(elapsed_s=time.perf_counter()-start,peak_vram_gib=[torch.cuda.max_memory_allocated(g)/2**30 for g in (0,1)])
                trace.event(phase='row_end',stage=result['stage'],status=result['status'])
                journal.save(row,result,trace)
            print(f"{cfg['pipeline']} {i+1}/{len(rows)} row={sid} {result['status']} {result['elapsed_s']:.1f}s",flush=True)
            if fatal:journal.status='stopped_runtime_error';break
        else:journal.status='complete'
    except BaseException:
        journal.status='interrupted';atomic(out/'session_error.json',dict(traceback=traceback.format_exc()));raise
    finally:
        if pipeline:pipeline.oa.close()
        journal.flush()
    print(json.dumps(json.loads((out/'run_summary.json').read_text(encoding='utf-8')),indent=2),flush=True)


if __name__=='__main__':execute(json.loads(Path(sys.argv[1]).read_text(encoding='utf-8')))
