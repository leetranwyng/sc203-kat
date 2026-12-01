"""Build four thin launchers. Full has no sanity dependency or evaluation phase."""
import argparse
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def build(revision,pipelines=('apc_vis','sympl')):
    destination=ROOT/'notebooks/oa2_fullbench';destination.mkdir(parents=True,exist_ok=True)
    for pipeline in pipelines:
        for mode in ('sanity','full'):
            title=('APC-Vis' if pipeline=='apc_vis' else 'SymPL')+' + OA2'
            text=f'''# {title} — original full 3DSRBench ({mode})

**T4 ×2 · Internet ON · Run All.** Run this pipeline in its own Kaggle GPU session.

**Inputs:** none required. The official `ccvl/3DSRBench` circular TSV and pinned public model weights download automatically. Optional Secret **HF_token**. Optional `MODEL_INPUT` is a prepared weight bundle (see README); a folder containing only Qwen weights is insufficient.

Sanity uses the same ten official rows for both pipelines: six historical-cohort IDs where available plus four new IDs, including an original–flip pair when metadata identifies one. Historical comparisons disclose image/question/option differences. The optional Kaggle input **ltrnnguyn/sc203-apc-trace-for-ablation** is only for opening old traces; it is not an inference source.

Full starts a fresh independent inference run and reads no sanity output. It reads all original categories and wording, including Front/Behind, with existing flips and circular options preserved. Native unsupported/failed cases are saved with their ID and cause. No outer Front/Behind-to-Visibility conversion is applied.

Output: **/kaggle/working/{pipeline}_oa2_{mode}/**. Download the entire folder (including `artifacts/` and `evidence/`), not predictions alone. It contains run_manifest.json, manifest.jsonl, labels.jsonl, predictions.jsonl, trace_index.jsonl, errors.jsonl and run_summary.json. No model/runtime caches are saved as Output.

Resume is optional: attach the previous full output and set `RESUME_INPUT` to its root. Completed IDs are skipped only after verifying their input/config identity and artifact hashes. Default `NUM_SHARDS=1` covers the entire manifest. For long sessions, choose a fixed shard count and run every shard index in separate sessions. Trace detail is never reduced automatically; a storage reserve stops and reports missing IDs for resume.

When rerunning after a code update, start a fresh session or choose a new `OUTPUT` directory and leave `RESUME_INPUT=None`. Verify the runtime revision in `run_manifest.json`.

Same inference and trace functions are used by sanity and full. This revision has been checked locally on CPU; GPU verification requires running sanity on Kaggle T4 ×2.
'''
            if pipeline=='sympl':
                text+='\nThis SymPL variant supports single-target Front/Behind layouts and uses two complete answer-option phrases for the official Height comparison. Sanity includes the four regression rows (4798, 4802, 1, 3). Check their status and trace before running full.\n'
            config=f'''REPO_URL = 'https://github.com/leetranwyng/sc203-kat.git'
CODE_REF = '{revision}'  # exact runtime commit
PIPELINE = '{pipeline}'
MODE = '{mode}'
MODEL_INPUT = None  # optional complete prepared asset bundle, see README
RESUME_INPUT = None  # optional previous full output root containing run_manifest.json
DATASET_INPUT = None  # optional exact official circular TSV; its checksum is recorded
NUM_SHARDS = 1
SHARD_INDEX = 0  # 0 .. NUM_SHARDS-1
OUTPUT = '/kaggle/working/{pipeline}_oa2_{mode}'
'''
            bootstrap='''import os, sys, json, subprocess
from pathlib import Path
try:
    from kaggle_secrets import UserSecretsClient
    token = os.environ.get('HF_TOKEN') or UserSecretsClient().get_secret('HF_token')
    if token: os.environ['HF_TOKEN'] = token.strip()
except Exception:
    pass
os.environ.update(HF_HUB_DISABLE_XET='1',TOKENIZERS_PARALLELISM='false')
assert len(CODE_REF)==40 and all(c in '0123456789abcdef' for c in CODE_REF)
CODE_ROOT=Path('/kaggle/temp/sc203-fullbench-code')/CODE_REF
CODE_ROOT.parent.mkdir(parents=True,exist_ok=True)
git_env=dict(os.environ,GIT_TERMINAL_PROMPT='0',GCM_INTERACTIVE='Never')
def git(*args):
    return subprocess.check_output(['git',*args],env=git_env,text=True).strip()
if not (CODE_ROOT/'.git').exists():
    git('clone','--no-checkout','--depth','1',REPO_URL,str(CODE_ROOT))
assert git('-C',str(CODE_ROOT),'remote','get-url','origin')==REPO_URL
git('-C',str(CODE_ROOT),'fetch','--depth','1','origin',CODE_REF)
git('-C',str(CODE_ROOT),'checkout','--detach',CODE_REF)
assert git('-C',str(CODE_ROOT),'rev-parse','HEAD')==CODE_REF
cfg=dict(pipeline=PIPELINE,mode=MODE,model_input=MODEL_INPUT,resume_input=RESUME_INPUT,
    dataset_input=DATASET_INPUT,num_shards=NUM_SHARDS,shard_index=SHARD_INDEX,
    runtime_dir='/kaggle/temp/'+PIPELINE+'_oa2_runtime',output_dir=OUTPUT,
    disk_reserve_gib=1.5,row_timeout_s=900)
config_file=Path('/kaggle/temp')/(PIPELINE+'_oa2_launcher.json')
config_file.write_text(json.dumps(cfg))
env=dict(os.environ,PYTHONPATH=str(CODE_ROOT/'src'))
subprocess.run([sys.executable,'-u','-m','sc203_kat.oa2_fullbench.setup',str(config_file)],
               cwd=CODE_ROOT,env=env,check=True)
'''
            final='''from IPython.display import display, FileLink
out=Path(OUTPUT)
print((out/'run_summary.json').read_text())
for name in ('run_manifest.json','manifest.jsonl','predictions.jsonl','trace_index.jsonl','errors.jsonl','run_summary.json'):
    display(FileLink(str((out/name).relative_to('/kaggle/working'))))
print('Download the entire output folder to keep all referenced trace images and arrays.')
'''
            if mode=='sanity':
                final+='''sys.path.insert(0,str(CODE_ROOT/'src'))
from sc203_kat.oa2_fullbench.sanity_view import show
show(out)
'''
            cells=[dict(cell_type='markdown',metadata={},source=text.splitlines(True))]
            for source in (config,bootstrap,final):
                cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=source.splitlines(True)))
            notebook=dict(cells=cells,nbformat=4,nbformat_minor=5,metadata=dict(
                kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python'),
                kaggle=dict(isInternetEnabled=True,isGpuEnabled=True,accelerator='nvidiaTeslaT4')))
            (destination/f'{pipeline}_oa2_{mode}.ipynb').write_text(json.dumps(notebook,indent=1,ensure_ascii=False),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--revision',required=True)
    p.add_argument('--pipeline',choices=('apc_vis','sympl'))
    args=p.parse_args()
    build(args.revision,(args.pipeline,) if args.pipeline else ('apc_vis','sympl'))
