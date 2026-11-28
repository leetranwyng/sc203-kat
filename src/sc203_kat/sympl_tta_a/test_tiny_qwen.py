"""Real multimodal Qwen backward on random tiny weights; no benchmark inference."""
import json
import types
from pathlib import Path
import torch


def run(out):
    import transformers
    from transformers import Qwen2_5_VLConfig,Qwen2_5_VLForConditionalGeneration
    from .selector import SelectorA,tensor_hash
    torch.manual_seed(17)
    cfg=Qwen2_5_VLConfig(text_config=dict(vocab_size=64,hidden_size=32,intermediate_size=64,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8,
        rope_scaling=dict(type='mrope',mrope_section=[1,1,2])),
        vision_config=dict(depth=1,hidden_size=32,intermediate_size=64,num_heads=4,in_channels=3,
            patch_size=2,spatial_merge_size=2,temporal_patch_size=1,out_hidden_size=32),
        image_token_id=60,video_token_id=59,vision_start_token_id=61,vision_end_token_id=62)
    cfg._attn_implementation='sdpa'
    model=Qwen2_5_VLForConditionalGeneration(cfg).eval()
    class Tokenizer:
        all_special_ids=[59,60,61,62]
        def encode(self,text,add_special_tokens=False):
            if text.isdigit():return [6+int(text)] if int(text)<10 else [7,6]
            return [2,3,4,5,6]
        def convert_ids_to_tokens(self,ids):return list(map(str,ids))
    tokenizer=Tokenizer()
    scorer=SelectorA(types.SimpleNamespace(vlm_model=model,processor=types.SimpleNamespace(tokenizer=tokenizer)),
        'The input images are regions for {category}.')
    ids=torch.tensor([1,61,60,60,60,60,62,2,3,4])
    grid=torch.tensor([[1,4,4]])
    with torch.no_grad():
        visual=torch.cat(model.model.get_image_features(torch.randn(16,12),grid),dim=0)
        embedded=model.get_input_embeddings()(ids[None])
        embedded=embedded.masked_scatter((ids[None]==60).unsqueeze(-1).expand_as(embedded),visual)
    prepared=dict(ids=ids,embedded=embedded,insertion=7,image_grid_thw=grid)
    prompt=torch.nn.Parameter(scorer.initial.clone());initial=tensor_hash(prompt)
    opt=torch.optim.AdamW([prompt],lr=1e-3,weight_decay=0)
    with scorer.grad_forward():
        # Also exercise a multi-token index sequence.
        scores=torch.stack([scorer.sequence_score(prepared,i,prompt) for i in [0,1,10]])
        probability=scores.softmax(-1);loss=-(probability*probability.log()).sum();loss.backward()
    grad=float(prompt.grad.norm());assert grad>0 and torch.isfinite(prompt.grad).all()
    scorer.assert_base();opt.step();assert tensor_hash(prompt)!=initial
    scorer.reset()
    value=dict(status='PASS',test='tiny randomly initialized multimodal Qwen; not Qwen 7B or Kaggle',
        torch=torch.__version__,transformers=transformers.__version__,gradient_norm=grad,optimizer_steps=1,
        multimodal_features=True,multi_token_index=True,base_frozen=True,reset=True)
    Path(out).write_text(json.dumps(value,indent=2));print(json.dumps(value))


if __name__=='__main__':
    import sys
    run(sys.argv[1])
