"""Portable relative-file gallery of all available A evidence."""
import html
import json
from pathlib import Path


def build(out,results):
    chunks=['<!doctype html><meta charset="utf-8"><title>SymPL OA2 TTA A</title>',
        '<style>body{font:16px system-ui;margin:30px;background:#f5f7fa}article{padding:20px;background:white;margin:20px 0}img{max-width:48%;max-height:400px}pre{white-space:pre-wrap}details{padding:8px}</style><h1>SymPL + OA2 — configuration A</h1>']
    for sid,v in results.items():
        base=Path('rows')/sid
        chunks.append('<article><h2>'+html.escape(sid+' | '+v['task']+' | '+v['status'])+'</h2><p>'+html.escape(v.get('question',''))+'</p>')
        for name in ['input.png','oa2/input.png','layout.png']:
            if (out/base/name).exists():chunks.append(f'<img src="{(base/name).as_posix()}">')
        for path in sorted((out/base).glob('object_*/object.json')):
            obj=json.loads(path.read_text());chunks.append('<details open><summary>'+html.escape(obj['expression'])+'</summary>')
            for name in ['original_grid.png','flip_grid.png']:
                image=path.parent/name
                if image.exists():chunks.append(f'<img src="{image.relative_to(out).as_posix()}">')
            chunks.append('<pre>'+html.escape(json.dumps(obj,indent=2))+'</pre></details>')
        chunks.append('<pre>'+html.escape(json.dumps(v,indent=2))+'</pre></article>')
    (out/'index.html').write_text(''.join(chunks),encoding='utf-8')
