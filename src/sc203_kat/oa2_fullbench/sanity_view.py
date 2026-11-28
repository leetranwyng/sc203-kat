"""Notebook-only image sequence display; never imported by full inference."""
import json
from pathlib import Path


def refs(value):
    if isinstance(value,dict):
        if value.get('artifact','').endswith('.png'):yield value['artifact'],value.get('kind','native_output')
        for k,v in value.items():
            if k!='artifact':yield from refs(v)
    elif isinstance(value,list):
        for v in value:yield from refs(v)


def show(out):
    from IPython.display import display,Image,Markdown
    out=Path(out)
    selection=json.loads((out/'sanity_ids.json').read_text(encoding='utf-8'));display(Markdown('### Shared official sanity IDs\n'+', '.join(selection['row_ids'])))
    print(json.dumps(selection,indent=2,ensure_ascii=False))
    for sid in selection['row_ids']:
        folder=out/'evidence'/sid
        display(Markdown('### Row '+sid))
        p=folder/'result.json'
        if p.exists():print(p.read_text(encoding='utf-8'))
        events=folder/'calls.jsonl'
        seen=set()
        if events.exists():
            for line in events.read_text(encoding='utf-8').splitlines():
                event=json.loads(line)
                for image,kind in refs(event):
                    if image in seen:continue
                    seen.add(image);print(event.get('stage'),kind,image)
                    display(Image(filename=str(out/image),width=650))
        for p in sorted(folder.glob('*arrow*.json'))+sorted(folder.glob('*boxes.json')):
            for image,kind in refs(json.loads(p.read_text(encoding='utf-8'))):
                print('Additional illustration',kind);display(Image(filename=str(out/image),width=650))
        p=folder/'objects.json'
        if p.exists():print(p.read_text(encoding='utf-8'))
