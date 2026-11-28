"""A-owned end-to-end pipeline using the native extraction/layout/reader."""
import gc
import json
import os
import subprocess
import threading
import queue
from pathlib import Path
import numpy as np
import torch
from .common import atomic,append,image_hash
from .grid import native_prompt,prepare_object,FLIP_RULES
from .selector import SelectorA


class OA2:
    def __init__(self,cfg,out):
        self.cfg=cfg;self.out=out;self.child=None

    def run_orientation_estimation(self,image,category=None,bbox=None,**kw):
        folder=Path(kw['trace_save_dir'])/'oa2';folder.mkdir(exist_ok=True)
        crop=image.convert('RGB').crop(tuple(bbox));crop.save(folder/'input.png')
        if self.child is None:
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=self.cfg['gpu_uuid'],PYTHONNOUSERSITE='1');env.pop('PYTHONPATH',None)
            self.child=subprocess.Popen([self.cfg['python'],self.cfg['worker'],str(Path(self.cfg['repo']).parent/'config.json')],
                cwd=self.cfg['repo'],env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            self.messages=queue.Queue()
            def reader():
                for line in self.child.stdout:
                    if line.startswith('SC203_OA2_RESULT '):self.messages.put(json.loads(line[len('SC203_OA2_RESULT '):]))
                    else:
                        with (self.out/'oa2_worker.log').open('a',encoding='utf-8') as f:f.write(line)
                self.messages.put({'error':'OA2 worker exited'})
            threading.Thread(target=reader,daemon=True).start()
        self.child.stdin.write(json.dumps({'folder':str(folder)})+'\n');self.child.stdin.flush()
        value=self.messages.get(timeout=600)
        if 'error' in value:raise RuntimeError(value['error'])
        value.update(viewer=category,bbox=bbox,crop_hash=image_hash(crop))
        atomic(folder/'orientation.json',value)
        self.last=value
        return np.asarray(value['direction_vector']),float(value['angles'][0]),float(value['angles'][1])

    def close(self):
        if self.child:
            self.child.stdin.close()
            try:self.child.wait(timeout=20)
            except subprocess.TimeoutExpired:self.child.terminate();self.child.wait(timeout=20)


class Pipeline:
    def __init__(self,cfg,out):
        import yaml
        from box import Box
        import sympl.sympl_pipeline as pipe
        from qwen120 import KaggleQwen
        from sympl.vision_modules.vision_utils import visualize_crops
        self.pipe=pipe;self.cfg=cfg;self.out=out;self.phase='initialization';self.folder=None
        config=Box(yaml.safe_load(Path('sympl/configs/qwenvl2_5_7b_instruct.yaml').read_text()))
        config.vlm.pretrained_model=cfg['weights'];config.vlm.max_pixels=None;config.vlm.max_new_tokens=1024;config.vlm.quantization=None
        config.detection.ckpt_path=str(Path(cfg['assets'])/'checkpoints/groundingdino_swint_ogc.pth')
        config.depth.ckpt_path=str(Path(cfg['assets'])/'checkpoints/depth_pro.pt')
        self.oa=OA2(cfg['oa2'],out)
        # Replace before initialization, so OA1 weights are never loaded.
        pipe.OrientationModule=lambda *a,**kw:self.oa
        pipe.get_vlm_model_class=lambda _:KaggleQwen
        self.model=pipe.SymPL(config,device_vlm='cuda:0',device_vision='cpu')
        self.model.device_vision='cuda:1'
        self.visualize_crops=visualize_crops
        self.selector=SelectorA(self.model.vlm_model,native_prompt(Path('sympl/vision_modules/detection.py')))
        original=self.model.vlm_model.process_messages
        def base_call(messages,**kw):
            assert not self.selector.active,'Adaptation state leaked into a base VLM call'
            with torch.inference_mode():result=original(messages,**kw)
            if self.folder:
                serial=[]
                for message in messages:
                    content=[]
                    for item in message['content']:
                        item=dict(item)
                        if item.get('type')=='image':
                            im=item['image'];name='vlm_'+image_hash(im)+'.png';im.save(self.folder/name);item['image']=name
                        content.append(item)
                    serial.append(dict(role=message['role'],content=content))
                append(self.folder/'vlm_calls.jsonl',dict(phase=self.phase,messages=serial,response=result,soft_prompt_active=False))
            return result
        self.model.vlm_model.process_messages=base_call
        atomic(out/'prompt_init.json',self.selector.contract)
        atomic(out/'placement.json',dict(qwen=self.model.vlm_model.vlm_model.hf_device_map,
            qwen_precision='float16',soft_prompt='float32',vision='GPU1 temporarily, CPU between calls',oa2=cfg['oa2'],quantization=None))
        atomic(out/'flip_rules.json',FLIP_RULES)

    def vision_call(self,owner,method,attribute,*a,**kw):
        weights=getattr(owner,attribute);owner.device='cuda:1';weights.to('cuda:1')
        try:
            with torch.inference_mode(),torch.cuda.device(1):return getattr(owner,method)(*a,**kw)
        finally:
            weights.cpu();owner.device='cpu';gc.collect()
            for gpu in range(torch.cuda.device_count()):
                with torch.cuda.device(gpu):torch.cuda.empty_cache()

    def run(self,image,row,folder):
        p=self.pipe;m=self.model;s=self.selector;self.folder=folder;self.phase='extraction'
        self.adaptation=dict(optimizer_steps=0,eligible_objects=0)
        image.save(folder/'input.png')
        self.objects=[]
        s.reset()
        question=row['question']+'\nAnswer options:\n'+'\n'.join(k+'. '+v for k,v in row['choices'].items())
        try:
            objects,conv=p.get_objects_of_interest(m.vlm_model,m.prompt_parser,image,question,conv_history=None)
            if not objects:return 'fail : cannot find referred objects'
            viewer,objects,conv=p.get_reference_viewer(m.vlm_model,m.prompt_parser,image,question,objects_of_interest=objects,conv_history=conv)
            atomic(folder/'entities.json',dict(viewer=viewer,objects=objects))
            if viewer not in objects:return 'fail : reference viewer not in list'
            task=row['task']
            if task not in ('left_right','visibility','facing'):
                task=p.select_category_from_question(m.vlm_model,m.prompt_parser,question)
            if not task:return 'fail : reasoning category detection fail'
            _,processed=m.detection_module.detection_process_image(image)
            empty=False
            for i,expression in enumerate(o for o in objects if o!='camera'):
                proposals=self.vision_call(m.detection_module,'run_detection','detection_model',processed,expression)
                spec=prepare_object(image,expression,'viewer' if expression==viewer else 'target',
                    proposals,f'object_{i:03d}',folder/f'object_{i:03d}',self.visualize_crops)
                self.objects.append(spec)
                empty |= len(proposals)==0
            # Native empty status is retained; other object metadata is still saved.
            if empty:return 'fail : object detection fail'
            self.phase='selector'
            self.adaptation=s.adapt(self.objects)
            torch.save(s.prompt.detach().cpu(),folder/'soft_prompt_after.pt')
            # Adaptation is removed before fallback, depth, OA2, layout or reader.
            s.reset()
            for o in self.objects:
                if o['eligible']:continue
                if len(o['proposals'])==1:
                    o.update(selected_index=0,selection='singleton',before_probabilities=[[1.],[1.]],after_probabilities=[[1.],[1.]])
                else:
                    self.phase='native_selector_fallback'
                    box,_=m.detection_module.run_detection_refinement(m.vlm_model,image,o['expression'],
                        boxes_output=o['proposals'],conv_history=None,trace_save_dir=str(o['folder']))
                    o.update(selected_index=o['boxes_pixel'].index(list(box)),selection='native_selector_fallback',
                        before_probabilities=None,after_probabilities=None)
            self.phase='depth'
            depth,K=self.vision_call(m.depth_module,'run_depth_intrinsic_estimation','depth_model',image)
            preview=np.asarray(depth);v=(preview-np.nanmin(preview))/(np.nanmax(preview)-np.nanmin(preview)+1e-9)
            from PIL import Image
            Image.fromarray(np.uint8(v*255)).save(folder/'depth_preview.png')
            scene={'camera':dict(position=np.array([0,0,0]),orientation=np.array([0,0,1]))}
            for o in self.objects:
                box=o['boxes_pixel'][o['selected_index']];o['selected_box']=box
                position=m.depth_module.unproject_to_3D_from_bbox(image=image,depth=depth,bbox=box,K=K)
                orientation=None
                if o['expression']==viewer:
                    self.phase='oa2';orientation,_,_=self.oa.run_orientation_estimation(image,category=viewer,bbox=box,trace_save_dir=str(folder))
                scene[o['expression']]=dict(position=position,orientation=orientation)
            if viewer=='camera':
                from sympl.utils import adjust_depth_scale_inplace
                scene=adjust_depth_scale_inplace(scene,T=10)
            scene['camera']['intrinsic']=K
            scene['top_view']=p.top_view_position(scene,viewer)
            abstract=dict(camera=scene,top_view=p.do_perspective_change(m.device_vision,scene,viewer))
            u,v,meta,positions,ref,names,valid=p.do_projection_2d(abstract,viewer,task)
            if not valid or u is None:return 'fail : only reference viewer detected'
            u,v,meta,positions,colors,names,color_map,ref,valid=p.do_abstraction(u,v,meta,positions,ref,names,valid)
            partitions,u,v=p.do_bipartition(u,v,colors,meta,task,color_map['ref'])
            layout=p.do_localization(u,v,colors,partitions);layout.save(folder/'layout.png')
            def serial(x):
                if isinstance(x,np.ndarray):return x.tolist()
                if isinstance(x,np.generic):return x.item()
                raise TypeError(type(x).__name__)
            (folder/'scene.json').write_text(json.dumps(dict(abstract=abstract,category=task,colors=color_map,partitions=partitions),default=serial))
            self.phase='reader';s.assert_base();assert s.prompt is None and s.optimizer is None
            return p.symbolic_layout_prompting(m.vlm_model,m.prompt_parser,task,question,layout,color_map,
                conv_history=None,trace_save_dir=str(folder),visualize_trace=False)
        finally:
            s.reset()
            for o in self.objects:
                record={k:v for k,v in o.items() if k not in ('original_grid','flip_grid','folder')}
                record.setdefault('selected_index',None)
                record.setdefault('before_probabilities',None);record.setdefault('after_probabilities',None)
                atomic(o['folder']/'object.json',record)
            atomic(folder/'adaptation.json',dict(self.adaptation,reader_base_verified=not s.active,
                reset_verified=s.prompt is None and s.optimizer is None))
