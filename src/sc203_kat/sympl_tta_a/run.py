"""Independent checkpointed VQA runner for A. No baseline replay."""
import argparse
import json
import os
import shutil
import subprocess
import time
import traceback
from pathlib import Path
from .common import atomic,sha,source_hash
from .data import prepare
from . import BASE_COMMIT


def summarize(rows,results,out):
    groups={};tasks={}
    with (out/'predictions_A.jsonl.tmp').open('w',encoding='utf-8') as f:
        for r in rows:
            v=results.get(str(r['sample_id']),dict(sample_id=str(r['sample_id']),mode='A',prediction=None,
                status='pending',task=r['task'],optimizer_steps=0,elapsed_s=0))
            f.write(json.dumps(v,ensure_ascii=False,allow_nan=False)+'\n')
            correct=v['status']=='ok' and v['prediction']==r['answer']
            score=tasks.setdefault(r['task'],dict(n=0,correct=0));score['n']+=1;score['correct']+=int(correct)
            groups.setdefault((r['task'],r.get('circular_group',r.get('question_id',r['sample_id']))),[]).append(correct)
    os.replace(out/'predictions_A.jsonl.tmp',out/'predictions_A.jsonl')
    for task,score in tasks.items():
        g=[v for (t,k),v in groups.items() if t==task]
        score.update(accuracy=score['correct']/score['n'],groups=len(g),
            circular_accuracy=sum(all(v) for v in g)/len(g) if len(g) and all(len(v)==2 for v in g) else None)
    atomic(out/'summary_A.json',dict(tasks=tasks,n=len(rows),completed=len(results),
        protocol='Official circular TSV, flips/permutations retained; Visibility reformulation disclosed',
        error_policy='All non-ok, invalid, pending and error predictions count as wrong; no removed IDs'))


def main(cfg):
    import torch
    from PIL import Image
    from apc_common import parse_option
    from .pipeline import Pipeline
    from .math import equivalence_fixture
    out=Path(cfg['output_dir']);out.mkdir(parents=True,exist_ok=True)
    atomic(out/'gradient_equivalence_fixture.json',equivalence_fixture())
    from .fixtures import run as edge_fixtures
    edge_fixtures(out)
    rows,revision=prepare(cfg)
    identity=dict(source_sha=cfg['source_sha'],dataset_revision=revision,model_sha=cfg['model_sha'],
        oa2=cfg['oa2']['identity'],mode=cfg['mode'],seed=17,lr=1e-3,weight_decay=0,soft_tokens=4,
        row_inputs=[(r['sample_id'],r['input_hash'],r['image_sha256']) for r in rows])
    fingerprint=sha(identity);results={}
    if cfg.get('resume_input'):
        source=Path(cfg['resume_input']);old=json.loads((source/'run_manifest.json').read_text())
        if old['fingerprint']!=fingerprint:raise ValueError('Resume dataset/code/model/recipe mismatch')
        if source.resolve()!=out.resolve():
            shutil.copytree(source/'rows',out/'rows',dirs_exist_ok=True)
    for path in (out/'rows').glob('*/result.json'):
        v=json.loads(path.read_text())
        if v['fingerprint']!=fingerprint:raise ValueError('Mixed result identity')
        results[str(v['sample_id'])]=v
    manifest=dict(identity=identity,fingerprint=fingerprint,base_commit=BASE_COMMIT,
        code_commit=subprocess.check_output(['git','-C',os.environ['SC203_A_CODE_ROOT'],'rev-parse','HEAD'],text=True).strip(),
        precision=cfg['precision'],dataset_source='ccvl/3DSRBench' if cfg['mode']=='full' else 'ltrnnguyn/sc203-apc-trace-for-ablation',
        dataset_revision=revision,dataset_rows=len(rows),scope='all rows in official circular TSV' if cfg['mode']=='full' else 'ten lexical unique IDs',
        orientation='OA2 tight RGB viewer crop, native pad and SymPL camera axes',
        baseline_replay=False,optimizer=dict(name='AdamW',lr=1e-3,weight_decay=0,steps=1,seed=17),
        placement='FP16 Qwen split GPU0/GPU1; vision/OA2 offloaded between calls',
        execution_hardware=[torch.cuda.get_device_name(g) for g in range(torch.cuda.device_count())])
    atomic(out/'run_manifest.json',manifest);summarize(rows,results,out)
    model=Pipeline(cfg,out)
    manifest.update(prompt_init=model.selector.contract,placement=json.loads((out/'placement.json').read_text()))
    atomic(out/'run_manifest.json',manifest)
    processed_this_run=0
    max_rows_per_run=int(cfg.get('max_rows_per_run') or 0)
    run_paused=False
    try:
        for i,row in enumerate(rows):
            sid=str(row['sample_id'])
            if sid in results:continue
            if shutil.disk_usage(out).free<.5*2**30:
                atomic(out/'run_state.json',dict(status='stopped_disk_reserve',completed=len(results),total=len(rows)))
                raise RuntimeError('Disk reserve reached; attach output and resume in a fresh session')
            folder=out/'rows'/sid;folder.mkdir(parents=True,exist_ok=True)
            for g in range(2):torch.cuda.reset_peak_memory_stats(g)
            started=time.perf_counter()
            v=dict(sample_id=sid,mode='A',task=row['task'],prediction=None,status='started',optimizer_steps=0,
                fingerprint=fingerprint,answer=row['answer'],question=row['question'],choices=row['choices'],
                source_question=row.get('source_question',row['question']),source_choices=row.get('source_choices',row['choices']),
                question_id=row.get('question_id'),circular_group=row.get('circular_group'),input_hash=row['input_hash'])
            fatal=False
            try:
                raw=model.run(Image.open(row['image_path']).convert('RGB'),row,folder)
                value=str(raw or '').strip()
                if row['task']=='left_right':value={'left':'on the left','right':'on the right'}.get(value.lower(),value)
                if row['task']=='visibility':value={'yes, visible':'yes','not':'no'}.get(value.lower(),value)
                pred=parse_option(value,row['choices'])
                v.update(raw_output=raw,prediction=pred,status='method_failure' if value.lower().startswith('fail') else 'ok' if pred else 'invalid')
            except Exception as exc:
                v.update(status='error',error=repr(exc),traceback=traceback.format_exc(),failed_phase=model.phase)
                fatal='CUDA error' in str(exc)
                print(traceback.format_exc(),flush=True)
            finally:
                model.selector.reset()
                v.update(elapsed_s=time.perf_counter()-started,optimizer_steps=model.adaptation.get('optimizer_steps',0),
                    adaptation=model.adaptation,peak_vram_gib=[torch.cuda.max_memory_allocated(g)/2**30 for g in range(2)],
                    reset_verified=True)
                atomic(folder/'result.json',v);results[sid]=v;summarize(rows,results,out)
                print(f"A {i+1}/{len(rows)} ID={sid} {v['status']} steps={v['optimizer_steps']} {v['elapsed_s']:.1f}s",flush=True)
                from .gallery import build
                build(out,results)
            if fatal:raise RuntimeError('CUDA context failed; results checkpointed, restart session and resume')
            processed_this_run+=1
            if max_rows_per_run>0 and processed_this_run>=max_rows_per_run and len(results)<len(rows):
                atomic(out/'run_state.json',dict(status='paused_row_limit',completed=len(results),total=len(rows)))
                print(f'PAUSED after {processed_this_run} rows; attach this output and resume in a fresh session',flush=True)
                run_paused=True
                break
        if not run_paused:
            atomic(out/'run_state.json',dict(status='complete',completed=len(results),total=len(rows)))
        optimized=[v for v in results.values() if v['optimizer_steps']==1]
        if cfg['mode']=='sanity':
            if not optimized:raise RuntimeError('Sanity has no real Qwen 7B gradient update; inspect traces')
            assert all(v['adaptation']['gradient_norm']>0 and v['adaptation']['prompt_delta_l2']>0 for v in optimized)
            atomic(out/'sanity_gate.json',dict(status='PASS',rows=len(rows),real_qwen_backward_rows=len(optimized),
                hardware=[torch.cuda.get_device_name(g) for g in range(2)],torch=torch.__version__,base_frozen=True,
                fixture_report='edge_fixtures.json',gradient_fixture='gradient_equivalence_fixture.json'))
    finally:
        model.oa.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);args=p.parse_args()
    main(json.loads(Path(args.config).read_text()))
