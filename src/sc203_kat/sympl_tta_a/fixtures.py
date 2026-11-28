"""CPU edge fixtures are labeled separately from benchmark rows."""
import tempfile
from pathlib import Path
from .common import atomic


def run(out):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    from .grid import prepare_object,flip_expression,reflect_box
    from .math import equivalence_fixture
    # Same native function loaded without importing CUDA/native geometry modules.
    import ast
    source=Path(__file__).resolve().parents[3]/'profiles/sympl/overlay/repo/sympl/vision_modules/vision_utils.py'
    if not source.exists():raise FileNotFoundError(source)
    fn=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='visualize_crops')
    ns=dict(plt=plt,np=np);exec(compile(ast.Module(body=[fn],type_ignores=[]),'<native visualize_crops>','exec'),ns)
    im=Image.fromarray(np.arange(96*80*3,dtype=np.uint8).reshape(80,96,3))
    folder=Path(out)/'fixtures';folder.mkdir(parents=True,exist_ok=True)
    records={}
    for name,expr,boxes in [('multi','red thing',[[.3,.5,.3,.6],[.7,.5,.25,.5]]),
        ('singleton','thing',[[.5,.5,.3,.3]]),('empty','thing',[]),
        ('ambiguous','left hand',[[.3,.5,.3,.6],[.7,.5,.25,.5]]),
        ('explicit','person on the left of the image',[[.3,.5,.3,.6],[.7,.5,.25,.5]])]:
        value=prepare_object(im,expr,'viewer',boxes,name,folder/name,ns['visualize_crops'])
        records[name]={k:value[k] for k in ('eligible','flip_policy','original_grid_hash','flip_grid_hash')}
    assert records['multi']['eligible'] and records['explicit']['eligible']
    assert not any(records[n]['eligible'] for n in ['empty','singleton','ambiguous'])
    assert flip_expression('left hand')[2] is False
    assert reflect_box(reflect_box([2,3,18,22],96),96)==[2,3,18,22]
    result=dict(status='PASS',synthetic_only=True,edges=records,gradient=equivalence_fixture())
    atomic(Path(out)/'edge_fixtures.json',result)
    return result


if __name__=='__main__':
    import sys
    print(run(sys.argv[1]))
