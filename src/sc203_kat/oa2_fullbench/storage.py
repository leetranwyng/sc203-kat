"""Portable content-addressed artifacts, lossless arrays and atomic per-ID journals."""
import hashlib
import json
import os
from pathlib import Path


def digest(value):
    if not isinstance(value,bytes):value=json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
    return hashlib.sha256(value).hexdigest()


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024**2),b''):h.update(chunk)
    return h.hexdigest()


def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def append(path,value):
    with Path(path).open('a',encoding='utf-8') as f:
        f.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())


def inside(root,relative):
    target=(Path(root)/relative).resolve();target.relative_to(Path(root).resolve());return target


class Journal:
    def __init__(self,out,manifest,rows):
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        self.manifest=manifest;self.rows=rows;self.results={}
        self.row_inputs={r['row_id']:r['input_hash'] for r in rows}
        self.fingerprint=manifest['fingerprint']
        self.status='running'

    def valid(self,result,source=None):
        source=Path(source or self.out)
        if not result.get('complete') or result.get('fingerprint')!=self.fingerprint:return False
        if result.get('input_hash')!=self.row_inputs.get(result.get('row_id')):return False
        if not result.get('artifact_hashes'):return False
        try:
            for p,h in result['artifact_hashes'].items():
                if file_hash(inside(source,p))!=h:return False
        except (OSError,ValueError):return False
        return True

    def restore(self,source):
        import shutil
        source=Path(source)
        old=json.loads((source/'run_manifest.json').read_text(encoding='utf-8'))
        if old['fingerprint']!=self.fingerprint:raise ValueError('Resume dataset/code/model/precision/config differ')
        wanted={r['row_id'] for r in self.rows}
        for path in sorted((source/'evidence').glob('*/result.json')):
            try:r=json.loads(path.read_text(encoding='utf-8'))
            except (OSError,ValueError):continue
            if r['row_id'] not in wanted or not self.valid(r,source):continue
            if source.resolve()!=self.out.resolve():
                for relative in r['artifact_hashes']:
                    dest=inside(self.out,relative);dest.parent.mkdir(parents=True,exist_ok=True)
                    if not dest.exists() or file_hash(dest)!=r['artifact_hashes'][relative]:
                        shutil.copy2(inside(source,relative),dest)
                dest=self.out/'evidence'/r['row_id'];dest.mkdir(parents=True,exist_ok=True)
                shutil.copy2(path,dest/'result.json')
            self.results[r['row_id']]=r

    def save(self,row,result,trace):
        hashes=dict(trace.artifacts)
        for p in trace.folder.rglob('*'):
            if p.is_file() and p.name not in ('result.json','result.json.tmp'):
                hashes[p.relative_to(self.out).as_posix()]=file_hash(p)
        result.update(row_id=row['row_id'],sample_id=row['row_id'],fingerprint=self.fingerprint,
                      complete=True,trace=f"evidence/{row['row_id']}/calls.jsonl",artifact_hashes=hashes,
                      stages=trace.stages)
        atomic(trace.folder/'result.json',result)
        self.results[row['row_id']]=result
        self.flush()

    def flush(self):
        for filename in ['predictions.jsonl','trace_index.jsonl','errors.jsonl']:
            path=self.out/filename;tmp=path.with_suffix('.tmp')
            with tmp.open('w',encoding='utf-8') as f:
                for row in self.rows:
                    r=self.results.get(row['row_id'])
                    if r is None:continue
                    if filename=='predictions.jsonl':v={k:v for k,v in r.items() if k not in ('artifact_hashes','stages')}
                    elif filename=='errors.jsonl':
                        if r['status']=='ok':continue
                        v={k:r.get(k) for k in ['row_id','status','stage','reason','traceback','trace']}
                    else:v=dict(row_id=r['row_id'],trace=r['trace'],stages=r['stages'],artifacts=r['artifact_hashes'])
                    f.write(json.dumps(v,ensure_ascii=False,allow_nan=False)+'\n')
                f.flush();os.fsync(f.fileno())
            os.replace(tmp,path)
        good=sum(r['status']=='ok' for r in self.results.values())
        missing=[r['row_id'] for r in self.rows if r['row_id'] not in self.results]
        atomic(self.out/'run_summary.json',dict(state=self.status,manifest_rows=len(self.rows),processed=len(self.results),
            successful=good,errors=len(self.results)-good,missing=len(missing),missing_row_ids=missing,
            official_total=self.manifest['official_total'],shard=self.manifest['shard'],
            output_files=['run_manifest.json','manifest.jsonl','labels.jsonl','predictions.jsonl','trace_index.jsonl',
                          'errors.jsonl','run_summary.json','evidence/','artifacts/']))
