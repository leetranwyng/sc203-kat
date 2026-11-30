"""Replay native SymPL with paired B/C selector decisions and resumable output."""
import argparse
from collections import OrderedDict
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time
import traceback
from unittest.mock import patch

SEED = 17
BASE_COMMIT = 'cc722ce3ba68264e34dd7c640ecd6029009629b1'
CATEGORY = {
    'orientation_on_the_left': 'left_right',
    'orientation_in_front_of': 'visibility',
    'multi_object_facing': 'facing',
    'height_higher': 'above_below',
    'location_closer_to_camera': 'closer',
    'multi_object_closer_to': 'closer',
}
MANIFEST_KEYS = (
    'dataset_id', 'dataset_revision', 'dataset_rows_sha256', 'qwen_id', 'qwen_revision',
    'oa2_id', 'oa2_revision', 'base_commit', 'experiment_commit', 'precision',
    'placement', 'seed', 'optimizer', 'index_scoring', 'category_policy',
)


def atomic(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def records(path):
    data = []
    if path.is_file():
        with path.open('rb') as stream:
            for line in stream:
                try:
                    data.append(json.loads(line))
                except (ValueError, UnicodeDecodeError):
                    if line.endswith(b'\n'):
                        raise
                    break
    return data


def fingerprint(rows):
    fields = ('sample_id', 'qid', 'category', 'task', 'question', 'choices', 'answer',
              'circular_group', 'flip_pair', 'image_sha256', 'image_id')
    payload = [{key: row.get(key) for key in fields} for row in rows]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class Checkpoints:
    def __init__(self, output, manifest, ids, resume=None):
        self.output = Path(output)
        self.ids = set(ids)
        old_manifests = []
        self.data = {mode: {} for mode in ('B', 'C')}
        for folder in dict.fromkeys([Path(resume) if resume else self.output, self.output]):
            prior = folder/'run_manifest.json'
            if prior.is_file():
                saved = json.loads(prior.read_text(encoding='utf-8'))
                mismatch = [key for key in MANIFEST_KEYS if saved.get(key) != manifest.get(key)]
                if mismatch:
                    raise ValueError(f'Cannot resume {folder}: manifest differs in {mismatch}')
                old_manifests.append(saved)
            for mode in self.data:
                predictions = folder/f'predictions_{mode}.jsonl'
                if predictions.is_file() and not prior.is_file():
                    raise ValueError(f'Missing run_manifest.json beside {predictions}')
                for row in records(predictions):
                    sid = str(row['sample_id'])
                    if row['mode'] != mode or sid not in self.ids:
                        raise ValueError(f'Invalid checkpoint key {sid}/{row["mode"]}')
                    previous = self.data[mode].get(sid)
                    if previous is not None and previous != row:
                        raise ValueError(f'Conflicting checkpoints for {sid}/{mode}')
                    self.data[mode][sid] = row
        for saved in old_manifests:
            prior_init = saved.get('prompt_init')
            if prior_init:
                if manifest.get('prompt_init') and manifest['prompt_init'] != prior_init:
                    raise ValueError('Prompt initialization differs between checkpoints')
                manifest['prompt_init'] = prior_init
        self.manifest = manifest
        atomic(self.output/'run_manifest.json', manifest)
        # Rebuild local logs atomically to merge input and repair any torn final record.
        for mode, saved in self.data.items():
            path = self.output/f'predictions_{mode}.jsonl'
            tmp = path.with_suffix('.tmp')
            with tmp.open('w', encoding='utf-8') as stream:
                for row in saved.values():
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
            tmp.replace(path)

    def update_init(self, init):
        if not init:
            return
        if self.manifest.get('prompt_init') and self.manifest['prompt_init'] != init:
            raise ValueError('Soft-prompt initialization drift across rows')
        if self.manifest.get('prompt_init') is None:
            self.manifest['prompt_init'] = init
            atomic(self.output/'run_manifest.json', self.manifest)

    def append(self, result):
        mode, sid = result['mode'], str(result['sample_id'])
        if sid in self.data[mode]:
            raise ValueError(f'Duplicate checkpoint {sid}/{mode}')
        with (self.output/f'predictions_{mode}.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False)+'\n')
            stream.flush()
            os.fsync(stream.fileno())
        self.data[mode][sid] = result


def native_category(row, run_mode):
    if run_mode == 'sanity':
        return {'visibility': 'visibility', 'left_right': 'left_right', 'facing': 'facing'}.get(
            row.get('paper_task') or row.get('task'), CATEGORY.get(row.get('category')))
    return CATEGORY.get(row.get('category'))


def parse_answer(raw, row, category):
    from apc_common import parse_option

    value = str(raw or '').strip()
    choices = row['choices']
    low = value.casefold()
    if category == 'visibility' and low in {'yes, visible', 'not'}:
        front_back = {x.strip().casefold() for x in choices.values()} == {'in front of', 'behind'}
        if front_back:
            value = 'in front of' if low == 'yes, visible' else 'behind'
        else:
            value = 'yes' if low == 'yes, visible' else 'no'
    if category == 'left_right' and low in {'left', 'right'}:
        value = f'on the {low}'
    answer = parse_option(value, choices)
    question = row['question'].casefold()
    # Native layouts expose the upper/nearer region. Invert only explicit binary prompts.
    invert = (
        category == 'above_below' and bool(re.search(r'which object (?:has a lower|is (?:lower|below))\b', question))
        or category == 'closer' and bool(re.search(r'\b(?:farther|further)\b', question))
    )
    if invert and answer and len(choices) == 2:
        return next(key for key in choices if key != answer)
    return answer


def seed_all():
    import numpy as np
    import torch
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)


class Images:
    """Small per-image cache shared by adjacent circular rows and both branches."""
    def __init__(self, model):
        self.model = model
        self.cache = OrderedDict()

    def get(self, path):
        from PIL import Image
        key = str(path)
        if key not in self.cache:
            with Image.open(path) as source:
                image = source.convert('RGB')
            self.cache[key] = dict(image=image, proposals={}, tensor=None, depth=None)
            if len(self.cache) > 2:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def boxes(self, entry, name):
        import torch

        detector = self.model.detection_module
        if entry['tensor'] is None:
            _, entry['tensor'] = detector.detection_process_image(entry['image'])
        if name not in entry['proposals']:
            proposals = detector.run_detection(entry['tensor'], name)
            # SymPL's score sorter returns a tensor when detections are already
            # ordered, but a Python list of tensor rows when it reorders them.
            # Normalize both paths before caching the boxes.
            if isinstance(proposals, (list, tuple)):
                if not proposals:
                    proposals = torch.empty((0, 4), dtype=torch.float32)
                elif all(torch.is_tensor(box) for box in proposals):
                    proposals = torch.stack(proposals)
                else:
                    proposals = torch.as_tensor(proposals)
            elif not torch.is_tensor(proposals):
                proposals = torch.as_tensor(proposals)
            if proposals.ndim != 2 or proposals.shape[1] != 4:
                raise ValueError(
                    f'Expected Grounding DINO boxes with shape [N, 4], got {tuple(proposals.shape)}'
                )
            entry['proposals'][name] = proposals.detach().float().cpu()
        return entry['proposals'][name]

    def depth(self, entry):
        if entry['depth'] is None:
            entry['depth'] = self.model.depth_module.run_depth_intrinsic_estimation(entry['image'])
        return entry['depth']


def prepare(row, entry, cache, model, grids, need_depth):
    import torch
    from sympl.sympl_pipeline import get_objects_of_interest, get_reference_viewer
    from .selector import prepare_object

    image, question = entry['image'], row['question']
    with torch.no_grad():
        entities, _ = get_objects_of_interest(model.vlm_model, model.prompt_parser, image, question)
        if entities is None:
            return None, 'fail : cannot find refered objects'
        viewer, objects, _ = get_reference_viewer(
            model.vlm_model, model.prompt_parser, image, question, objects_of_interest=list(entities),
        )
        if objects is None or viewer not in objects:
            return None, 'fail : reference viewer not in the list'
        proposals, prepared, native = {}, [], {}
        for name in dict.fromkeys(objects):
            if name == 'camera':
                continue
            box_tensor = cache.boxes(entry, name)
            proposals[name] = box_tensor
            item = prepare_object(
                image, name, box_tensor, sample_id=str(row['sample_id']),
                object_id=name, role='viewer' if name == viewer else 'target', trace_dir=grids,
            )
            prepared.append(item)
            if item.route == 'native':
                box, _ = model.detection_module.run_detection_refinement(
                    model.vlm_model, image, name, boxes_output=box_tensor,
                    trace_save_dir=None, visualize_trace=False,
                )
                native[name] = list(map(int, box))
        depth = cache.depth(entry) if need_depth else None
    return dict(entities=entities, viewer=viewer, objects=objects, proposals=proposals,
                prepared=prepared, native=native, depth=depth, image=image), None


def execute_reader(model, row, context, category, boxes, folder, keep_images):
    import torch
    import sympl.sympl_pipeline as pipeline

    folder.mkdir(parents=True, exist_ok=True)
    original_layout = pipeline.do_localization
    def save_layout(*args, **kwargs):
        layout = original_layout(*args, **kwargs)
        if keep_images:
            layout.save(folder/'layout.png')
        return layout

    def refine(_model, _image, category, boxes_output, conv_history=None, **_kwargs):
        if not torch.equal(boxes_output, context['proposals'][category]):
            raise RuntimeError(f'Proposal order changed before selection: {category}')
        return boxes[category], conv_history

    patches = (
        (pipeline, 'get_objects_of_interest', lambda *_a, **_k: (list(context['entities']), None)),
        (pipeline, 'get_reference_viewer', lambda *_a, **_k: (context['viewer'], list(context['objects']), None)),
        (pipeline, 'do_localization', save_layout),
        (model.detection_module, 'detection_process_image', lambda _image: (None, None)),
        (model.detection_module, 'run_detection', lambda _image, name: context['proposals'][name]),
        (model.detection_module, 'run_detection_refinement', refine),
        (model.depth_module, 'run_depth_intrinsic_estimation', lambda _image: tuple(value.copy() for value in context['depth'])),
    )
    seed_all()
    with ExitStack() as stack, torch.no_grad():
        for owner, name, function in patches:
            stack.enter_context(patch.object(owner, name, function))
        raw, _ = model.run_sympl(context['image'], row['question'], reasoning_category=category,
                                 trace_save_dir=str(folder), visualize_trace=False, return_conv_history=False)
    prediction = parse_answer(raw, row, category)
    status = 'ok' if prediction else 'method_failure' if str(raw or '').lower().startswith('fail') else 'invalid'
    return dict(prediction=prediction, status=status, raw_output=raw)


def portable(value, output):
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, dict):
        return {key: portable(item, output) for key,item in value.items()}
    if isinstance(value, (tuple,list)):
        return [portable(item, output) for item in value]
    if isinstance(value, str) and value.startswith(str(output)+os.sep):
        return Path(value).relative_to(output).as_posix()
    return value


def run_branch(model, selector, row, category, mode, context, output, keep_images):
    seed_all()
    result = selector.select(context['prepared'], mode)
    decisions = result['decisions']
    if len(decisions) != len(context['prepared']):
        raise ValueError('The selector returned a different object count')
    boxes, original_boxes = {}, {}
    for prepared, decision in zip(context['prepared'], decisions):
        name = prepared.object_id
        if decision['route'] == 'native':
            baseline = context['native'][name]
            index = next(i for i, box in enumerate(prepared.boxes) if list(box) == baseline)
            decision.update(selected_box=baseline, selected_index=index,
                            pre_update_original_index=index,pre_update_original_box=baseline)
        boxes[name] = decision.get('selected_box')
        original_boxes[name] = decision.get('pre_update_original_box',boxes[name])
    slug = hashlib.sha256(str(row['sample_id']).encode()).hexdigest()[:24]
    folder = output/'evidence'/slug/mode
    def read_selection(selection, location):
        if category is None:
            return dict(prediction=None, status='unsupported', raw_output=None,
                        error='No native SymPL reader for this official category')
        try:
            return execute_reader(model, row, context, category, selection, location, keep_images)
        except Exception as error:
            import torch
            if isinstance(error, torch.cuda.OutOfMemoryError):
                raise
            return dict(prediction=None, status='error', raw_output=None, error=repr(error),
                        traceback=traceback.format_exc())

    prediction = read_selection(boxes, folder)
    if mode == 'C':
        before = prediction
        control_start = time.perf_counter()
        if original_boxes != boxes:
            before = read_selection(original_boxes, output/'evidence'/slug/'C_pre_update')
        prediction['pre_update_elapsed_s'] = time.perf_counter()-control_start
        prediction.update(pre_update_prediction=before['prediction'], pre_update_status=before['status'],
                          pre_update_raw_output=before['raw_output'])
    prediction.update(object_trace=decisions, viewer=context['viewer'],
                      box_selection=boxes, original_image=folder.parent/'original.png' if keep_images else None,
                      layout=folder/'layout.png' if (folder/'layout.png').is_file() else None,
                      viewer_crop=folder/'oa2/input.png' if (folder/'oa2/input.png').is_file() else None)
    prediction.update({key: value for key,value in result.items() if key != 'decisions'})
    return portable(prediction, output)


def shared_trace_identity(row):
    return {
        item['object_id']: (
            item['proposal_hash'], item['permutation'],
            {name: (view['grid_hash'], view['prompt_hash'], view['displayed_to_original'])
             for name,view in item['views'].items()},
        ) for item in row['object_trace']
    }


def prepare_rows(config):
    from .protocol import prepare_full, prepare_sanity
    work = Path(config['runtime_dir'])
    if config['mode']=='sanity':
        return prepare_sanity(work, config.get('trace_input'))
    return prepare_full(work, tsv=config.get('dataset_input'))


def run(config):
    import torch
    from .runtime import load_model
    from .selector import BCSelector

    output = Path(config['output_dir']).resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows = prepare_rows(config)
    ids = [str(row['sample_id']) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Benchmark contains ambiguous sample IDs')
    projection = [{k:v for k,v in row.items() if k != 'image_path'} for row in rows]
    with (output/'benchmark_rows.jsonl').open('w', encoding='utf-8') as stream:
        for row in projection:
            stream.write(json.dumps(row, ensure_ascii=False, default=str)+'\n')
    model = load_model(config, output)
    runtime = model.tta_bc_runtime
    selector = BCSelector(model.vlm_model.model, model.vlm_model.processor)
    manifest = dict(runtime)
    manifest.update(
        dataset_id='ccvl/3DSRBench' if config['mode']=='full' else 'ltrnnguyn/sc203-apc-trace-for-ablation',
        dataset_revision=config.get('dataset_revision','5c90e422b68d0484d50a3ff06b3096ea7d288026') if config['mode']=='full' else fingerprint(rows),
        dataset_rows_sha256=fingerprint(rows),
        experiment_commit=config.get('experiment_commit') or runtime['code_commit'], base_commit=BASE_COMMIT,
        seed=SEED, optimizer={'class':'AdamW','lr':0.001,'weight_decay':0.0,'steps':1,'prompt_tokens':4},
        prompt_init=None, category_policy=CATEGORY,
        index_scoring='teacher-forced sum of token log-probabilities, normalized over valid indices',
        b_prediction_rule='argmax mean aligned distributions on four base grids',
        c_prediction_rule='argmax on original grid after one per-row AdamW step',
        pre_update_prediction_rule='original grid with initial embeddings, decoded by base reader',
        shared_preprocessing_cost='recorded on both rows; charge once per benchmark row',
        unsupported_policy='Ground and score B/C; native symbolic reader unavailable. These rows remain in the official denominator.',
        front_behind_policy='Native viewer-frame forward half-plane; map yes/no to original front/behind choices.',
    )
    state = Checkpoints(output, manifest, ids, config.get('resume_input'))
    cache = Images(model)
    modes = config.get('modes', ['B','C'])
    if not modes or not set(modes) <= {'B','C'}:
        raise ValueError('modes must contain B or C')
    keep_images = config['mode']=='sanity' or bool(config.get('keep_images'))
    hours = config.get('hours_per_run')
    if hours is not None and (not isinstance(hours,(int,float)) or hours <= 0):
        raise ValueError('hours_per_run must be positive or null')
    deadline = time.monotonic() + hours*3600 if hours else float('inf')
    try:
        # Neighboring circular variants use the same decoded RGB image and detector cache.
        processing_order = rows if config['mode']=='sanity' else sorted(rows,key=lambda r: str(r['image_path']))
        for position,row in enumerate(processing_order, 1):
            if time.monotonic() >= deadline:
                print('Session budget reached. Attach this output on the next run to resume.',flush=True)
                break
            sid = str(row['sample_id'])
            pending = [m for m in modes if sid not in state.data[m]]
            if not pending:
                continue
            category = native_category(row,config['mode'])
            context, fail, failure_traceback = None, None, None
            start = time.perf_counter()
            try:
                seed_all()
                slug = hashlib.sha256(sid.encode()).hexdigest()[:24]
                grids = output/'evidence'/slug/'grids' if keep_images else None
                entry = cache.get(row['image_path'])
                if keep_images:
                    grids.parent.mkdir(parents=True,exist_ok=True)
                    entry['image'].save(grids.parent/'original.png')
                context, fail = prepare(row, entry, cache, model, grids, need_depth=category is not None)
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as error:
                fail = repr(error)
                failure_traceback = traceback.format_exc()
            shared = time.perf_counter()-start
            for mode in pending:
                started = time.perf_counter()
                model.vlm_model.calls.clear()
                result = dict(sample_id=sid,mode=mode,task=row.get('task',row['category']),category=row.get('category'),
                              prediction=None,status='unsupported',optimizer_steps=0,object_trace=[],
                              shared_preprocess_elapsed_s=shared)
                try:
                    if fail:
                        result.update(status='method_failure' if fail.startswith('fail :') else 'error',error=fail)
                        if failure_traceback:
                            result['traceback'] = failure_traceback
                    elif context:
                        result.update(run_branch(model,selector,row,category,mode,context,output,keep_images))
                        state.update_init(result.get('prompt_init'))
                except torch.cuda.OutOfMemoryError:
                    raise
                except Exception as error:
                    result.update(status='error',error=repr(error),traceback=traceback.format_exc())
                result['elapsed_s'] = time.perf_counter()-started
                other = state.data['B' if mode == 'C' else 'C'].get(sid)
                if other and other.get('object_trace') and result.get('object_trace'):
                    if shared_trace_identity(other) != shared_trace_identity(result):
                        raise ValueError(f'B/C proposals, grid, prompt or mapping differ for {sid}')
                state.append(result)
                print(f'[{position}/{len(rows)}] {sid} {mode}: {result["status"]}/{result["prediction"]}, '
                      f'update={result["optimizer_steps"]}, {result["elapsed_s"]:.2f}s',flush=True)
    finally:
        close = getattr(model.orientation_module,'close',None)
        if close:
            close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    run(json.loads(args.config.read_text(encoding='utf-8')))


if __name__=='__main__':
    main()
