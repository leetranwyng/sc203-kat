"""Official circular TSV (all IDs) or the ten lexical shared-trace IDs."""
import base64
import csv
import io
import json
import re
from pathlib import Path
from .common import atomic, file_sha, sha

REVISION='5c90e422b68d0484d50a3ff06b3096ea7d288026'


def prepare(cfg):
    from PIL import Image
    work=Path(cfg['work']);out=Path(cfg['output_dir']);images=work/'images';images.mkdir(exist_ok=True)
    if cfg['mode']=='sanity':
        from shared_trace_input import TraceBundle,find_bundle
        with TraceBundle(find_bundle(cfg.get('trace_input'))) as bundle:
            ids=sorted({str(r['sample_id']) for r in bundle.rows})[:10]
            rows=[]
            for r in bundle.rows:
                if str(r['sample_id']) not in ids:continue
                r=dict(r);r['task']=r['paper_task'];r['image_path']=str(bundle.image_path(r,work))
                rows.append(r)
            rows.sort(key=lambda r:str(r['sample_id']))
            revision=bundle.metadata_sha
        atomic(out/'sanity_ids.json',ids);print('Ten lexical sample IDs:',ids,flush=True)
    else:
        from huggingface_hub import hf_hub_download
        tsv=hf_hub_download('ccvl/3DSRBench','3dsrbench_v1_vlmevalkit_circular.tsv',repo_type='dataset',revision=REVISION)
        # This pinned dataset revision uploaded the helper under this misspelled filename.
        scorer=hf_hub_download('ccvl/3DSRBench','compute_3drbench_results_circular.py',repo_type='dataset',revision=REVISION)
        import shutil
        shutil.copy2(scorer,out/'compute_3drbench_results_circular.py')
        csv.field_size_limit(2**31-1);refs={};rows=[]
        with open(tsv,encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f,delimiter='\t'):
                sid=str(r['index']);value=r['image'].strip()
                if value.isdigit():refs[sid]=value
                else:
                    raw=base64.b64decode(value.split(',')[-1]);p=images/(sha(raw)+'.img')
                    if not p.exists():p.write_bytes(raw)
                    refs[sid]=str(p)
                choices={k:r[k] for k in 'ABCD' if r.get(k,'').strip().lower() not in ('','nan')}
                task={'orientation_on_the_left':'left_right','orientation_in_front_of':'visibility','multi_object_facing':'facing'}.get(r['category'],r['category'])
                row=dict(sample_id=sid,question_id=r['qid'],circular_group=re.sub(r'-[0-3]$','',r['qid']),
                    category=r['category'],task=task,paper_task=task,question=r['question'],choices=choices,answer=r['answer'],
                    source_question=r['question'],source_choices=choices.copy(),question_transform='unchanged')
                if task=='visibility':
                    m=re.fullmatch(r'(.*?facing where it is facing, )is (.+?) in front of me or behind me\?',row['question'],re.I)
                    if not m:raise ValueError('Unrecognized Visibility conversion '+sid)
                    row['question']=m[1]+'is '+m[2]+' visible or not?'
                    row['choices']={k:{'in front of':'yes','behind':'no'}[v] for k,v in choices.items()}
                    row['question_transform']='front_behind_to_visibility_yes_no_v1'
                rows.append(row)
        for r in rows:
            key=r['sample_id'];seen=set()
            while key in refs:
                if key in seen:raise ValueError('Cyclic image references')
                seen.add(key);key=refs[key]
            if not Path(key).is_file():raise ValueError('Missing image '+key)
            r['image_path']=key
        revision=REVISION
        atomic(out/'dataset_files.json',dict(revision=REVISION,tsv_sha256=file_sha(tsv),evaluator_sha256=file_sha(scorer)))
    assert len({str(r['sample_id']) for r in rows})==len(rows)
    for r in rows:
        r['input_hash']=sha({k:v for k,v in r.items() if k not in ('image_path','historical_prediction','historical_correct')})
        r['image_sha256']=file_sha(r['image_path'])
    return rows,revision
