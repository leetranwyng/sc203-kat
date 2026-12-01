"""Native image-to-VQA execution, exhaustive hooks and viewer/target OA2 calls."""
import contextlib
import functools
import gc
import json
import os
import queue
import subprocess
import threading
import time
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw
from .storage import atomic,digest,file_hash
from .sympl_relations import POLICY as SYMPL_RELATION_POLICY,relation_overrides

ACTIVE=None


def native_snapshot(stage,value):
    if ACTIVE:ACTIVE.event(phase='native_output',stage=stage,output=ACTIVE.pack(value))


class OA2Client:
    def __init__(self,cfg,out):self.cfg=cfg;self.out=out;self.child=None;self.trace=None;self.calls=[]

    def run_orientation_estimation(self,image,category=None,bbox=None,**kwargs):
        trace=self.trace;object_id=trace.context.get('object_id','object_'+str(len(self.calls)))
        folder=trace.folder/'oa2'/f'{len(self.calls):03d}';folder.mkdir(parents=True,exist_ok=True)
        crop=image.convert('RGB')
        if bbox is not None:crop=crop.crop(tuple(bbox))
        input_record=trace.pack(crop,'model_input')
        key=digest([input_record['sha256'],self.cfg['identity'],'tight RGB + official pad'])
        cache=self.out/'oa2_cache'/key;cache.mkdir(parents=True,exist_ok=True)
        cached=False
        if (cache/'result.json').exists():
            value=json.loads((cache/'result.json').read_text(encoding='utf-8'))
            cached=all((self.out/p).is_file() and file_hash(self.out/p)==h for p,h in value['artifact_hashes'].items())
        if not cached:
            crop.save(cache/'input.png')
            if self.child is None:
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=self.cfg['gpu_uuid'],PYTHONNOUSERSITE='1');env.pop('PYTHONPATH',None)
                self.child=subprocess.Popen([self.cfg['python'],self.cfg['worker'],str(Path(self.cfg['repo']).parent/'config.json')],
                    cwd=self.cfg['repo'],env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                self.messages=queue.Queue();messages=self.messages;child=self.child
                def reader():
                    for line in child.stdout:
                        if line.startswith('SC203_OA2_RESULT '):messages.put(json.loads(line[len('SC203_OA2_RESULT '):]))
                        else:
                            with (self.out/'oa2_worker.log').open('a',encoding='utf-8') as log:log.write(line)
                    messages.put(dict(error='OA2 worker exited'))
                threading.Thread(target=reader,daemon=True).start()
            for gpu in range(torch.cuda.device_count()):
                with torch.cuda.device(gpu):torch.cuda.empty_cache()
            try:
                self.child.stdin.write(json.dumps(dict(request_id=key,folder=str(cache),artifact_root=str(self.out/'artifacts')))+'\n');self.child.stdin.flush()
                value=self.messages.get(timeout=600)
                if value.get('request_id')!=key:raise RuntimeError('OA2 response does not match this crop request')
            except BaseException:
                self.close();raise
            if 'error' in value:raise RuntimeError(value['error'])
            if value.get('identity')!=self.cfg['identity']:raise RuntimeError('OA2 runtime identity mismatch')
            logits=np.load(cache/'logits.npy',allow_pickle=False)
            value['logits']=trace.pack(logits)
            value['artifact_hashes']={value['logits']['artifact']:value['logits']['sha256'],value['processed_input']:value['processed_input_sha256']}
            atomic(cache/'result.json',value)
        trace.artifacts.update(value['artifact_hashes'])
        vector=np.asarray(value['direction_vector'],dtype=float)
        assert np.isfinite(vector).all() and np.isclose(np.linalg.norm(vector),1)
        record=dict(value,object_id=object_id,expression=category,bbox=None if bbox is None else list(map(float,bbox)),
            crop=input_record,cache_key=key,cache_hit=cached,role='viewer' if trace.viewer==category else 'scene_object_pending_viewer_resolution',
            pipeline=self.cfg['pipeline'],coordinate_convention=self.cfg['convention'])
        atomic(folder/'orientation.json',record)
        self.calls.append((folder,record))
        overlay=image.copy();draw=ImageDraw.Draw(overlay)
        b=list(bbox) if bbox is not None else [0,0,image.width,image.height]
        cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
        vy=-vector[1] if self.cfg['pipeline']=='apc_vis' else vector[1]
        ex,ey=cx+80*vector[0],cy+80*vy
        draw.rectangle(b,outline='cyan',width=3);draw.line([cx,cy,ex,ey],fill='magenta',width=5)
        dx,dy=ex-cx,ey-cy;norm=max(np.hypot(dx,dy),1e-9);ux,uy=dx/norm,dy/norm
        draw.polygon([(ex,ey),(ex-10*ux+5*uy,ey-10*uy-5*ux),(ex-10*ux-5*uy,ey-10*uy+5*ux)],fill='magenta')
        trace.preview(f'oa2_arrow_{len(self.calls):03d}',overlay,'illustration')
        trace.event(phase='oa2',stage='run_orientation_estimation',input=input_record,output=record,model_revision=self.cfg['weight_revision'])
        return vector if self.cfg['pipeline']=='apc_vis' else (vector,float(value['angles'][0]),float(value['angles'][1]))

    def close(self):
        if self.child:
            child=self.child;self.child=None
            try:child.stdin.close()
            except (BrokenPipeError,OSError):pass
            try:child.wait(timeout=20)
            except subprocess.TimeoutExpired:child.terminate();child.wait(timeout=20)


class Pipeline:
    def __init__(self,cfg,out):
        import yaml
        from box import Box
        self.cfg=cfg;self.out=out;self.kind=cfg['pipeline'];self.trace=None
        kind='apc' if self.kind=='apc_vis' else 'sympl'
        self.oa=OA2Client(dict(cfg['oa2'],pipeline=self.kind,
            convention='APC x right,y up,z towards camera; OA2 Rx(roll)Ry(elevation)Rz(-azimuth), semantic +X -> (y,-z,-x)' if kind=='apc' else 'SymPL x right,y down,z away; same validated OA2 vector adapter'),out)
        if kind=='apc':
            import apc.apc_pipeline as pipe
            from apc_qwen_adapter import KaggleQwen
        else:
            import sympl.sympl_pipeline as pipe
            from qwen120 import KaggleQwen
        self.pipe=pipe
        config=Box(yaml.safe_load(Path(f'{kind}/configs/qwenvl2_5_7b_instruct.yaml').read_text(encoding='utf-8')))
        config.vlm.pretrained_model=cfg['weights'];config.vlm.dtype='float16'
        config.vlm.min_pixels=None;config.vlm.max_pixels=None
        config.vlm.max_new_tokens=1024;config.vlm.final_max_new_tokens=512;config.vlm.max_input_tokens=32768
        config.vlm.quantization=None;config.vlm.memory_report_dir=str(out/'placement')
        config.vlm.activation_reserve_gib=[3.,2.];config.vlm.vision_reserve_gib=6.
        assets=Path(cfg['assets']);config.detection.ckpt_path=str(assets/'checkpoints/groundingdino_swint_ogc.pth')
        config.depth.ckpt_path=str(assets/'checkpoints/depth_pro.pt')
        if kind=='apc':
            config.detection.box_threshold=.05;config.detection.text_threshold=.05
            config.segmentation.ckpt_path=str(assets/'checkpoints/sam_vit_h_4b8939.pth')
        pipe.get_vlm_model_class=lambda _:KaggleQwen
        pipe.OrientationModule=lambda *a,**kw:self.oa
        self.model=(pipe.APC if kind=='apc' else pipe.SymPL)(config,device_vlm='cuda:0',device_vision='cpu')
        self.vlm=self.model.vlm_model;self.model.device_vision='cuda:1'
        # Capture the resized RGB inputs produced by qwen-vl-utils and the
        # actual first model forward after device/dtype conversion. Do not
        # serialize KV caches or change generation behavior.
        self.prefill_recorded=False
        original_processor=self.vlm.processor;outer=self
        class ProcessorRecorder:
            def __getattr__(self,name):return getattr(original_processor,name)
            def __call__(self,*args,**kwargs):
                outer.prefill_recorded=False
                value=original_processor(*args,**kwargs)
                if outer.trace:
                    outer.trace.event(phase='processor',stage='Qwen.image_text_processing',
                        resized_images=outer.trace.pack(kwargs.get('images'),'model_input'),
                        text=kwargs.get('text'),processor=original_processor.image_processor.to_dict())
                return value
        self.vlm.processor=ProcessorRecorder()
        def prefill(module,args,kwargs):
            if self.trace and not self.prefill_recorded:
                self.prefill_recorded=True
                actual={k:v for k,v in kwargs.items() if k in ('input_ids','inputs_embeds','attention_mask',
                    'pixel_values','pixel_values_videos','image_grid_thw','video_grid_thw','position_ids','cache_position')}
                self.trace.event(phase='model_forward',stage='Qwen.actual_prefill',
                    actual_model_inputs=self.trace.pack(actual,'model_input'),
                    dtype='actual tensor dtypes retained in artifacts',text_only=kwargs.get('pixel_values') is None)
        self.vlm.vlm_model.register_forward_pre_hook(prefill,with_kwargs=True)
        if kind=='apc':self.model.render_module.device='cuda:1'
        self._schedule_vision()
        self.depth_cache=None;self.sam_image_hash=None
        if kind=='apc':
            depth_call=self.model.depth_module.run_depth_estimation
            @functools.wraps(depth_call)
            def depth_once(image):
                hit=self.depth_cache is not None
                if not hit:self.depth_cache=depth_call(image)
                if self.trace:self.trace.event(phase='cache',stage='run_depth_estimation',cache_hit=hit,scope='current row only')
                return self.depth_cache
            self.model.depth_module.run_depth_estimation=depth_once
            predictor=self.model.detection_module.segmentation_predictor;set_image=predictor.set_image
            @functools.wraps(set_image)
            def sam_once(image,*a,**kw):
                h=digest(np.ascontiguousarray(image).tobytes())
                if h!=self.sam_image_hash:
                    result=set_image(image,*a,**kw);self.sam_image_hash=h;return result
                return None
            predictor.set_image=sam_once
        atomic(out/'effective_runtime.json',dict(config=config.to_dict(),qwen_device_map=self.vlm.vlm_model.hf_device_map,
            image_processor=self.vlm.processor.image_processor.to_dict(),
            segmentation_called=kind=='apc',oa2_scope='all native objects' if kind=='apc' else 'native viewer only'))

    def _schedule_vision(self):
        m=self.model
        def wrap(owner,name,model):
            original=getattr(owner,name)
            @functools.wraps(original)
            def call(*a,**kw):
                model.to('cuda:1');owner.device='cuda:1'
                try:
                    with torch.cuda.device(1):return original(*a,**kw)
                finally:
                    model.cpu();owner.device='cpu';gc.collect()
                    with torch.cuda.device(1):torch.cuda.empty_cache()
            setattr(owner,name,call)
        wrap(m.detection_module,'run_detection',m.detection_module.detection_model)
        wrap(m.depth_module,'run_depth_estimation' if self.kind=='apc_vis' else 'run_depth_intrinsic_estimation',m.depth_module.depth_model)
        if self.kind=='apc_vis':
            predictor=m.detection_module.segmentation_predictor
            original=m.detection_module.run_segmentation
            @functools.wraps(original)
            def segment(*a,**kw):
                net=m.detection_module.segmentation_model;net.to('cuda:1')
                if torch.is_tensor(predictor.features):predictor.features=predictor.features.to('cuda:1')
                try:
                    with torch.cuda.device(1):return original(*a,**kw)
                finally:
                    net.cpu()
                    if torch.is_tensor(predictor.features):predictor.features=predictor.features.cpu()
                    with torch.cuda.device(1):torch.cuda.empty_cache()
            m.detection_module.run_segmentation=segment

    @contextlib.contextmanager
    def recording(self,trace,image,row):
        global ACTIVE
        ACTIVE=trace;self.trace=trace;self.oa.trace=trace;self.oa.calls=[];undo=[]
        m=self.model
        def hook(owner,name,after=None,label=None):
            if hasattr(owner,name):undo.append(trace.hook(owner,name,label=label,after=after))
        def viewer(inputs,value):
            trace.viewer=value[0]
        def detection(inputs,value):
            obj=dict(object_id=f'object_{len(trace.objects):03d}',expression=inputs.get('category'),
                proposals=trace.pack(value),proposal_coordinates='normalized cxcywh; native score-sorted top-k order')
            trace.objects.append(obj);trace.context.update(object_id=obj['object_id'])
        def selected(inputs,value):
            box=value if self.kind=='apc_vis' else value[0]
            obj=trace.objects[-1];obj['selected_box_xyxy_pixels']=np.asarray(box).tolist()
            proposals=inputs['boxes_output'];boxes=[]
            for cx,cy,w,h in proposals:
                boxes.append([int((cx-w/2)*image.width),int((cy-h/2)*image.height),int((cx+w/2)*image.width),int((cy+h/2)*image.height)])
            obj['selected_box_match_indices']=[i for i,b in enumerate(boxes) if np.allclose(b,box)]
            obj['raw_selector_response']=trace.context.get('last_vlm_response')
            matched=[i for i in range(len(boxes)) if str(i) in str(obj['raw_selector_response'])]
            obj['parsed_index_original_order']=matched[0] if matched else 0
            obj['native_parser_matched_indices']=matched;obj['native_default_index_used']=not bool(matched)
            overlay=image.copy();d=ImageDraw.Draw(overlay)
            for i,b in enumerate(boxes):d.rectangle(b,outline='orange',width=1);d.text(tuple(b[:2]),str(i),fill='orange')
            d.rectangle(list(box),outline='cyan',width=4)
            obj['box_overlay']=trace.preview(obj['object_id']+'_boxes',overlay,'illustration')
        def vlm(inputs,value):trace.context['last_vlm_response']=value
        if self.kind=='apc_vis':
            for name in ('get_objects_of_interest','do_scene_abstraction','get_reference_viewer','do_perspective_change',
                         'prompt_real_to_abstract','do_perspective_prompting_visual'):
                hook(m,name,viewer if name=='get_reference_viewer' else None)
            hook(m.render_module,'render_visual_prompt')
            hook(m.render_module,'render_scene')
        else:
            overrides=relation_overrides(self.pipe,row)
            if overrides:
                trace.event(phase='policy',stage='sympl_relation_adapter',policy=SYMPL_RELATION_POLICY,
                            category=row['category'],adapted_stages=list(overrides))
            for name,adapter in overrides.items():
                undo.append(functools.partial(setattr,self.pipe,name,getattr(self.pipe,name)))
                setattr(self.pipe,name,adapter)
            for name in ('get_objects_of_interest','get_reference_viewer','select_category_from_question','estimate_scene_geometry',
                         'top_view_position','do_perspective_change','do_projection_2d','do_abstraction','do_bipartition',
                         'do_localization','symbolic_layout_prompting'):
                hook(self.pipe,name,viewer if name=='get_reference_viewer' else None)
        for name in ('detection_process_image','run_detection','run_detection_refinement','run_segmentation'):
            hook(m.detection_module,name,detection if name=='run_detection' else selected if name=='run_detection_refinement' else None)
        for name in ('run_depth_estimation','run_depth_intrinsic_estimation','unproject_to_3D','unproject_to_3D_from_bbox'):
            hook(m.depth_module,name)
        hook(self.oa,'run_orientation_estimation')
        hook(self.vlm,'process_messages',vlm)
        # Scores exist before native top-k selection. Retain their native order.
        import importlib
        det=importlib.import_module(('apc' if self.kind=='apc_vis' else 'sympl')+'.vision_modules.detection')
        hook(det,'predict',label='GroundingDINO.raw_proposals_scores_phrases')
        try:yield
        finally:
            for folder,record in self.oa.calls:
                record['role']='viewer' if record['expression']==trace.viewer else 'target'
                atomic(folder/'orientation.json',record)
            for obj in trace.objects:obj['role']='viewer' if obj['expression']==trace.viewer else 'target'
            atomic(trace.folder/'objects.json',dict(viewer=trace.viewer,objects=trace.objects))
            for restore in reversed(undo):restore()
            ACTIVE=None;self.trace=None;self.oa.trace=None

    def run(self,row,trace):
        image=Image.open(row['image_path']).convert('RGB');trace.preview('input',image,'model_input')
        prompt=row['question']+'\nAnswer options:\n'+'\n'.join(k+'. '+v for k,v in row['options'].items())
        options='\n'.join(k+'. '+v for k,v in row['options'].items())
        os.environ['APC_TRACE_DIR']=str(trace.folder)
        self.depth_cache=None;self.sam_image_hash=None
        self.vlm.calls=[]
        atomic(trace.folder/'inference_input.json',dict(row_id=row['row_id'],question=row['question'],options=row['options'],
            category=row['category'],pipeline_prompt=prompt,wording_transform='unchanged; choices appended',gold_provided=False))
        with self.recording(trace,image,row),torch.inference_mode():
            # Native interactive/debug rendering is disabled. The exhaustive
            # recorder above always saves actual inputs/outputs; no trace cap.
            if self.kind=='apc_vis':
                raw,_=self.model.run_apc(image,prompt,trace_save_dir=str(trace.folder),perspective_prompt_type='visual',
                    visualize_trace=False,visualize_scene_abstraction=False,render_whole_scene=row['category']=='orientation_on_the_left',
                    return_conv_history=False,options=options)
            else:
                native={'orientation_on_the_left':'left_right','multi_object_facing':'facing'}.get(row['category'])
                raw,_=self.model.run_sympl(image,prompt,reasoning_category=native,trace_save_dir=str(trace.folder),
                    visualize_trace=False,return_conv_history=False)
        return raw
