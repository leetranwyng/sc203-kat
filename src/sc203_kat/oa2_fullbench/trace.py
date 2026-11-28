"""Trace actual native calls. No monkey-patching of reasoning policies."""
import functools
import inspect
import io
import json
import time
import traceback
from pathlib import Path
import numpy as np
from PIL import Image
from .storage import append,atomic,digest


class Trace:
    def __init__(self,root,row,revisions):
        self.root=Path(root);self.folder=self.root/'evidence'/row['row_id'];self.folder.mkdir(parents=True,exist_ok=True)
        self.revisions=revisions;self.stack=[];self.counter=0;self.artifacts={};self.stages=[];self.failed_stage=None
        self.context={};self.objects=[];self.viewer=None

    def blob(self,data,suffix,kind):
        h=digest(data);rel='artifacts/'+h+suffix;p=self.root/rel;p.parent.mkdir(exist_ok=True)
        if not p.exists():
            temp=p.with_suffix(p.suffix+'.tmp');temp.write_bytes(data);temp.replace(p)
        self.artifacts[rel]=h
        return dict(artifact=rel,sha256=h,kind=kind)

    def pack(self,x,kind='native_output'):
        if isinstance(x,Image.Image):
            b=io.BytesIO();x.save(b,format='PNG');return dict(self.blob(b.getvalue(),'.png',kind),size=list(x.size),mode=x.mode)
        if type(x).__module__.startswith('torch') and hasattr(x,'detach'):return self.pack(x.detach().cpu().numpy(),kind)
        if isinstance(x,np.ndarray):
            b=io.BytesIO();np.savez_compressed(b,value=x)
            return dict(self.blob(b.getvalue(),'.npz',kind),shape=list(x.shape),dtype=str(x.dtype))
        if isinstance(x,np.generic):return self.pack(x.item(),kind)
        if isinstance(x,dict):return {str(k):self.pack(v,kind) for k,v in x.items() if k not in ('self','conv_history')}
        if isinstance(x,(tuple,list)):return [self.pack(v,kind) for v in x]
        if isinstance(x,float) and not np.isfinite(x):return dict(nonfinite=str(x))
        if x is None or isinstance(x,(bool,int,float,str)):return x
        if isinstance(x,Path):return str(x)
        return dict(component=type(x).__name__)

    def event(self,**data):
        append(self.folder/'calls.jsonl',dict(time=time.time(),**data))

    def hook(self,owner,name,label=None,after=None):
        original=getattr(owner,name);signature=inspect.signature(original);stage=label or name
        @functools.wraps(original)
        def call(*a,**kw):
            self.counter+=1;cid=self.counter
            inputs=dict(signature.bind_partial(*a,**kw).arguments)
            extra={}
            if name=='process_messages':
                messages=inputs.get('messages',[])
                ordered=[dict(message_index=mi,content_index=ci,image=self.pack(c['image'],'model_input'))
                    for mi,m in enumerate(messages) for ci,c in enumerate(m.get('content',[])) if c.get('type')=='image']
                extra=dict(text_only=not bool(ordered),ordered_image_inputs=ordered)
            self.event(phase='start',call_id=cid,parent=self.stack[-1] if self.stack else None,stage=stage,
                       inputs=self.pack(inputs,'model_input'),models=self.revisions,**extra)
            self.stack.append(cid);self.stages.append(dict(call_id=cid,stage=stage));started=time.perf_counter()
            try:
                value=original(*a,**kw)
                self.event(phase='end',call_id=cid,stage=stage,output=self.pack(value),elapsed_s=time.perf_counter()-started)
                if after:after(inputs,value)
                return value
            except BaseException as exc:
                if self.failed_stage is None:self.failed_stage=stage
                self.event(phase='error',call_id=cid,stage=stage,error=repr(exc),traceback=traceback.format_exc(),elapsed_s=time.perf_counter()-started)
                raise
            finally:self.stack.pop()
        setattr(owner,name,call)
        return lambda:setattr(owner,name,original)

    def preview(self,name,image,kind='illustration'):
        record=self.pack(image,kind);atomic(self.folder/(name+'.json'),record);return record
