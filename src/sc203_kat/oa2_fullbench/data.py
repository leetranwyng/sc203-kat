"""One official manifest for both pipelines. Gold labels never enter inference rows."""
import base64
import csv
import io
import json
import re
from pathlib import Path
from PIL import Image
from . import DATASET_REVISION
from .storage import atomic,digest,file_hash

FILE='3dsrbench_v1_vlmevalkit_circular.tsv'


def pixel_hash(data):
    im=Image.open(io.BytesIO(data)).convert('RGB')
    return digest(str(im.size).encode()+im.tobytes())


def load(path,images):
    images=Path(images);images.mkdir(parents=True,exist_ok=True)
    csv.field_size_limit(2**31-1);refs={};rows=[];labels=[];seen=set()
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        for raw in csv.DictReader(f,delimiter='\t'):
            sid=str(raw['index']);value=raw['image'].strip()
            if not re.fullmatch(r'[\w-]+',sid) or sid in seen:raise ValueError('Unsafe/duplicate official row ID '+sid)
            seen.add(sid)
            if value.isdigit():refs[sid]=value
            else:
                data=base64.b64decode(value.split(',')[-1],validate=True);h=digest(data);p=images/(h+'.img')
                if not p.exists():p.write_bytes(data)
                refs[sid]=str(p.resolve())
            opts={k:raw[k] for k in 'ABCD' if raw.get(k,'').strip().lower() not in ('','nan')}
            qid=raw['qid'];group=re.sub(r'-[0-3]$','',qid)
            rows.append(dict(row_id=sid,sample_id=sid,question=raw['question'],options=opts,category=raw['category'],
                question_id=qid,circular_group=group,source_group=re.sub(r'-flip(?:-\d+)?$','',group),
                is_flip=bool(re.search(r'(?:^|-)flip(?:-|$)',qid)),
                source_fields={k:v for k,v in raw.items() if k not in ('image','answer')},image_path=None))
            labels.append(dict(row_id=sid,answer=raw['answer']))
    for row in rows:
        key=row['row_id'];seen=set()
        while key in refs:
            if key in seen:raise ValueError('Cyclic image reference')
            seen.add(key);key=refs[key]
        if not Path(key).is_file():raise ValueError('Unresolved image '+row['row_id'])
        row['image_path']=key;row['image_sha256']=Path(key).stem
        row['input_hash']=digest({k:v for k,v in row.items() if k!='image_path'})
    return rows,labels


def select_sanity(rows,history):
    """Six historically comparable IDs plus four outside 120, including a flip pair."""
    by_id={r['row_id']:r for r in rows};refs={str(r['sample_id']):r for r in history}
    candidates=[]
    for sid,h in refs.items():
        if sid not in by_id:continue
        r=by_id[sid];pixel=pixel_hash(Path(r['image_path']).read_bytes())==h.get('pixel_sha256')
        q=r['question']==h.get('source_question',h.get('question'))
        opts=r['options']==h.get('source_choices',h.get('choices'))
        r['historical_comparison']=dict(row_id=sid,image_pixels_match=pixel,source_question_match=q,
            source_options_match=opts,historical_run_question=h['question'],historical_run_options=h['choices'],
            same_run_wording=r['question']==h['question'],source='repository paired_manifest.jsonl; metadata only')
        candidates.append((not(pixel and q and opts),r['category'],sid))
    chosen=[]
    for category in ('orientation_on_the_left','orientation_in_front_of','multi_object_facing'):
        chosen += [sid for _,cat,sid in sorted(candidates) if cat==category][:2]
    if len(chosen)<6:
        chosen += [sid for _,_,sid in sorted(candidates) if sid not in chosen][:6-len(chosen)]
    outside=[r for r in rows if r['row_id'] not in refs];pairs={}
    pair=None
    for r in outside:
        previous=pairs.setdefault(r['source_group'],{})
        previous.setdefault(r['is_flip'],r['row_id'])
        if len(previous)==2:
            pair=[previous[False],previous[True]];break
    if pair:chosen+=pair
    chosen += [r['row_id'] for r in outside if r['row_id'] not in chosen][:10-len(chosen)]
    if len(chosen)!=10 or len(set(chosen))!=10:raise ValueError('Cannot construct ten distinct official sanity IDs')
    return [by_id[sid] for sid in chosen],dict(row_ids=chosen,historical_requested=6,historical_selected=sum(s in refs for s in chosen),
        outside_cohort=sum(s not in refs for s in chosen),original_flip_pair=pair,
        comparisons=[by_id[s]['historical_comparison'] for s in chosen if s in refs])


def prepare(cfg,out):
    from huggingface_hub import hf_hub_download
    root=Path(__file__).resolve().parents[3]
    path=cfg.get('dataset_input') or hf_hub_download('ccvl/3DSRBench',FILE,repo_type='dataset',revision=DATASET_REVISION)
    if cfg.get('dataset_input'):
        from huggingface_hub import HfApi
        info=HfApi().dataset_info('ccvl/3DSRBench',revision=DATASET_REVISION,files_metadata=True)
        entry=next(x for x in info.siblings if x.rfilename==FILE)
        expected=getattr(entry.lfs,'sha256',None) if entry.lfs else None
        if expected is None:
            expected=file_hash(hf_hub_download('ccvl/3DSRBench',FILE,repo_type='dataset',revision=DATASET_REVISION))
        if file_hash(path)!=expected:raise ValueError('DATASET_INPUT differs from pinned official circular TSV')
    rows,labels=load(path,Path(cfg['work'])/'data/images');total=len(rows)
    official_identity=digest([(r['row_id'],r['input_hash']) for r in rows])
    if cfg['mode']=='sanity':
        history=[json.loads(x) for x in (root/'src/sc203_kat/sympl_trace/paired_manifest.jsonl').read_text(encoding='utf-8').splitlines() if x]
        rows,selection=select_sanity(rows,history);atomic(out/'sanity_ids.json',selection)
    count,index=int(cfg.get('num_shards',1)),int(cfg.get('shard_index',0))
    if not 0<=index<count:raise ValueError('Require 0 <= shard_index < num_shards')
    rows=[r for i,r in enumerate(rows) if i%count==index]
    ids={r['row_id'] for r in rows}
    def jsonl(name,values):
        (out/name).write_text(''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in values),encoding='utf-8')
    jsonl('manifest.jsonl',[dict({k:v for k,v in r.items() if k!='image_path'},
        input_artifact_reference=f"evidence/{r['row_id']}/input.json") for r in rows])
    jsonl('labels.jsonl',[l for l in labels if l['row_id'] in ids])
    return rows,dict(repo='ccvl/3DSRBench',revision=DATASET_REVISION,file=FILE,tsv_sha256=file_hash(path),
                     manifest_identity=official_identity,official_total=total,shard=dict(count=count,index=index))
