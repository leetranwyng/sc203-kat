"""Generate the two pinned T4 x2 notebook entry points."""
import argparse
import json
from pathlib import Path
import pprint
import re

from build_notebooks import BOOTSTRAP, REPO_URL, cell

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT/'notebooks/sympl_tta_bc'
BOOT = BOOTSTRAP.replace(
    "git('-C', str(CODE_ROOT), 'checkout', '--detach', commit)",
    "if commit != CODE_REF:\n    raise RuntimeError(f'Expected pinned code {CODE_REF}, got {commit}')\n"
    "git('-C', str(CODE_ROOT), 'checkout', '--detach', commit)",
).replace(
    "CONFIG_PATH.write_text(json.dumps(RUN_CONFIG, ensure_ascii=False, indent=2), encoding='utf-8')",
    "RUN_CONFIG['experiment_commit'] = commit\n"
    "CONFIG_PATH.write_text(json.dumps(RUN_CONFIG, ensure_ascii=False, indent=2), encoding='utf-8')",
)

FIXTURE = '''fixture = subprocess.check_output(
    [sys.executable, '-c',
     'import json; from sc203_kat.sympl_tta_bc.selector import alignment_fixture; print(json.dumps(alignment_fixture()))'],
    cwd=CODE_ROOT, env=ENV, text=True,
)
print('Fixture: proposal 0 moves from slot 0 to slot 2 and is counted under proposal 0')
print(json.dumps(json.loads(fixture), indent=2))
'''

RUN = '''output = Path(RUN_CONFIG['output_dir'])
output.mkdir(parents=True, exist_ok=True)
run = subprocess.run(
    [sys.executable, '-u', '-m', 'sc203_kat.sympl_tta_bc.runtime', '--config', str(CONFIG_PATH)],
    cwd=CODE_ROOT, env=ENV,
)
if run.returncode:
    print(f'Worker exit {run.returncode}. The report cell can read existing checkpoints.')
'''

REPORT = '''from IPython.display import FileLink, display
report_code = """
import json, sys
from pathlib import Path
from sc203_kat.sympl_tta_bc.report import build_report
cfg = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
out = Path(cfg['output_dir'])
rows_path = out / 'benchmark_rows.jsonl'
if not rows_path.is_file():
    raise SystemExit('Benchmark rows unavailable. Inspect the launch log.')
rows = [json.loads(line) for line in rows_path.read_text(encoding='utf-8').splitlines()]
build_report(out, rows, optional_a=cfg.get('optional_a'))
"""
report = subprocess.run([sys.executable, '-c', report_code, str(CONFIG_PATH)],
                        cwd=CODE_ROOT, env=ENV)
for name in ('report.html', 'report.json', 'run_manifest.json', 'predictions_B.jsonl', 'predictions_C.jsonl'):
    path = output / name
    if path.is_file():
        display(FileLink(str(path)))
report.check_returncode()
if run.returncode:
    run.check_returncode()
'''

SHOW = '''from IPython.display import Image as NotebookImage, Markdown, display
import pandas as pd
from PIL import Image, ImageDraw

def load_mode(mode):
    path = output / f'predictions_{mode}.jsonl'
    return {str(row['sample_id']): row for row in map(json.loads, path.read_text(encoding='utf-8').splitlines())} if path.is_file() else {}

b, c = load_mode('B'), load_mode('C')
paired = [(b[sid], c[sid]) for sid in sorted(b.keys() & c.keys())]
def evidence_exists(row, field):
    return row.get(field) and (output / row[field]).is_file()

def example_score(pair):
    lhs, rhs = pair
    has_grids = any(obj.get('route') == 'tta' for obj in lhs.get('object_trace', []))
    return (has_grids and all(evidence_exists(row, field)
           for row in pair for field in ('viewer_crop', 'layout')), has_grids)

if paired:
    lhs, rhs = max(paired, key=example_score)
    display(Markdown(f"### B/C example {lhs['sample_id']}"))
    for obj in lhs.get('object_trace', []):
        if obj.get('route') != 'tta':
            continue
        display(Markdown(f"**{obj['expression']}** · {obj['role']}"))
        mapping = []
        for view, data in obj['views'].items():
            if data.get('grid_path') and (output / data['grid_path']).is_file():
                display(Markdown(view))
                display(NotebookImage(filename=str(output / data['grid_path'])))
            for slot, (proposal, probability) in enumerate(zip(
                data['displayed_to_original'], data.get('displayed_probabilities', []))):
                mapping.append(dict(grid=view, displayed_slot=slot, original_proposal=proposal,
                                    probability=probability))
        display(pd.DataFrame(mapping))
        break
    for row in (lhs, rhs):
        display(Markdown(f"**{row['mode']}** · answer {row['prediction']} · {row['status']}"))
        print('Selected boxes (xyxy):', row.get('box_selection'))
        if row['mode'] == 'C':
            print('C answer before update, original grid:', row.get('pre_update_prediction'))
        if evidence_exists(row, 'original_image'):
            with Image.open(output / row['original_image']) as source:
                marked = source.convert('RGB')
            painter = ImageDraw.Draw(marked)
            for name, box in row.get('box_selection', {}).items():
                if box:
                    painter.rectangle(box, outline='lime' if name == row.get('viewer') else 'cyan', width=4)
            display(marked)
        for field in ('viewer_crop', 'layout'):
            if evidence_exists(row, field):
                display(Markdown(field.replace('_', ' ')))
                display(NotebookImage(filename=str(output / row[field])))
    if not example_score((lhs, rhs))[0]:
        print('Sanity has no paired case with all requested grid/crop/layout evidence yet. Inspect branch statuses.')
else:
    print('No completed B/C pair yet.')
'''

DESCRIPTION = """Use the Kaggle notebook settings to enable **GPU T4 x2** and **Internet**. Then select **Run All**.

{dataset}

Set **RESUME_INPUT** to the attached previous output folder containing run_manifest.json and predictions_B/C.jsonl. In an active session you can rerun with the same output directory. Each completed (sample ID, mode) is reused individually. The code checks the input and model identity before importing checkpoints.

Full runs stop between rows after HOURS_PER_RUN hours of inference so Kaggle can save the output. Set it to None to process until the cohort is exhausted.

To add Agent 1 results, use **Add Input** for its output and set **OPTIONAL_A** to the folder containing its manifest and predictions. The reporting cell also works with B/C alone.
"""


def build(ref):
    if not re.fullmatch('[0-9a-f]{40}', ref):
        raise ValueError('Use the full published runtime commit SHA')
    TARGET.mkdir(parents=True, exist_ok=True)
    for mode in ('sanity', 'full'):
        data = (
            'Use **Add Input** to attach **ltrnnguyn/sc203-apc-trace-for-ablation**. '
            'The worker sorts unique IDs as strings and uses the first 10.'
            if mode == 'sanity' else
            'The worker fetches the pinned official **ccvl/3DSRBench** circular TSV. '
            'You can add a Kaggle input containing that exact TSV and set **DATASET_INPUT** to its path.'
        )
        intro = '# SymPL + OA2 selector TTA B/C · '+mode+'\n\n'+DESCRIPTION.format(dataset=data)
        values = {
            'method':'sympl', 'mode':mode, 'modes':['B','C'],
            'output_dir':f'/kaggle/working/sympl_oa2_tta_BC_{mode}',
            'runtime_dir':f'/kaggle/temp/sc203-kat/sympl_oa2_tta_BC_{mode}',
        }
        config = f'''REPO_URL = {REPO_URL!r}
CODE_REF = {ref!r}
HF_SECRET_NAME = 'HF_token'
TRACE_INPUT = None
DATASET_INPUT = None
MODEL_INPUT = None
RESUME_INPUT = None
OPTIONAL_A = None
KEEP_IMAGES = {mode=='sanity'!r}
HOURS_PER_RUN = {None if mode=='sanity' else 8!r}

RUN_CONFIG = {pprint.pformat(values,sort_dicts=False)}
RUN_CONFIG.update(trace_input=TRACE_INPUT, dataset_input=DATASET_INPUT, model_input=MODEL_INPUT,
                  resume_input=RESUME_INPUT, optional_a=OPTIONAL_A, keep_images=KEEP_IMAGES, hours_per_run=HOURS_PER_RUN)
'''
        cells = [cell('markdown',intro),cell('code',config),cell('code',BOOT)]
        if mode=='sanity':
            cells.append(cell('code',FIXTURE))
        cells.append(cell('code',RUN))
        if mode=='sanity':
            cells.append(cell('code',SHOW))
        cells.append(cell('code',REPORT))
        notebook = {'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','name':'python3','language':'python'}},
                    'nbformat':4,'nbformat_minor':5}
        path = TARGET/f'sympl_oa2_tta_BC_{mode}.ipynb'
        path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
        print(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ref',required=True)
    build(parser.parse_args().ref)
