"""Frozen Qwen sequence scoring with four independent FP32 soft embeddings.

No embedding hooks, adapters or changed model parameters are used. Only explicit
selector forwards receive inputs_embeds containing the four soft vectors.
"""
import contextlib
import hashlib
import time

import torch

from .common import atomic, sha
from .math import entropy, entropy_logprob_coefficients


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().float().cpu().contiguous().numpy().astype('<f4').tobytes()).hexdigest()


class SelectorA:
    def __init__(self, wrapper, prompt_template):
        self.wrapper = wrapper
        self.model, self.processor = wrapper.vlm_model, wrapper.processor
        self.template = prompt_template
        self.active = False
        self.prompt = self.optimizer = None
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.model.eval()
        tokenizer = self.processor.tokenizer
        # Strip only the outer indentation/newline of the fixed native text.
        # Object substitution occurs later than these first four lexical tokens.
        fixed_text = self.template.format(category='OBJECT').strip()
        ids = tokenizer.encode(fixed_text, add_special_tokens=False)
        excluded = set(tokenizer.all_special_ids)
        excluded.update(getattr(self.model.config, name, -1) for name in
                        ('image_token_id', 'video_token_id', 'vision_start_token_id', 'vision_end_token_id'))
        self.init_ids = [i for i in ids if i not in excluded][:4]
        if len(self.init_ids) != 4:
            raise RuntimeError('Cannot initialize four text tokens')
        device = self.model.get_input_embeddings().weight.device
        self.device = device
        with torch.no_grad():
            self.initial = self.model.get_input_embeddings()(torch.tensor(self.init_ids, device=device)).float().detach().clone()
        self.init_hash = tensor_hash(self.initial)
        self.contract = dict(token_ids=self.init_ids, decoded_tokens=tokenizer.convert_ids_to_tokens(self.init_ids),
            embedding_sha256=self.init_hash, embedding_hash_format='row-major little-endian float32 bytes',
            initialization='copy first four non-special tokens of native refinement text; outer whitespace stripped',
            fixed_text=fixed_text, native_prompt_template=self.template, native_prompt_sha256=sha(self.template),
            insertion='four added text positions immediately after final vision_end token, before refinement text',
            soft_dtype='float32',forward_dtype='float16',seed=17,
            scoring='sum causal log-probability of exact tokenizer.encode(str(index), add_special_tokens=False); '
                    'no EOS, no length normalization; softmax over valid original proposal indices',
            optimizer=dict(name='AdamW',lr=1e-3,weight_decay=0,betas=[0.9,0.999],eps=1e-8,steps_per_row=1),
            gradient='entropy of arithmetic mean probabilities; mean over eligible objects; '
                     'detached coefficient recomputation per view and candidate',loss_scale=1024)
        self.versions = {name: p._version for name, p in self.model.named_parameters()}
        self.base_sentinel = self.sentinel()

    def sentinel(self):
        # Frozen flags + parameter versions check every parameter. Small sampled
        # values additionally catch accidental storage changes outside optimizers.
        names = list(self.model.named_parameters())
        selected = [names[i] for i in sorted({0, len(names)//2, len(names)-1})]
        return {n: tensor_hash(p.detach().reshape(-1)[:32]) for n, p in selected}

    def assert_base(self):
        assert all(not p.requires_grad and p.grad is None and p._version == self.versions[n]
                   for n, p in self.model.named_parameters()), 'Base Qwen was modified'
        assert self.sentinel() == self.base_sentinel, 'Base parameter sentinel changed'

    def reset(self):
        self.prompt = self.optimizer = None
        self.active = False
        self.model.eval()
        self.model.model.rope_deltas = None
        self.assert_base()

    @contextlib.contextmanager
    def grad_forward(self):
        # Only language layers need recomputation; vision features are frozen.
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        lm = self.model.model.language_model
        assert not any(isinstance(m, torch.nn.Dropout) and m.p for m in lm.modules()), 'Nonzero dropout breaks recomputation'
        lm.train()
        try:
            with torch.enable_grad():
                yield
        finally:
            self.model.gradient_checkpointing_disable()
            self.model.eval()

    def prepare(self, grid, expression):
        from qwen_vl_utils import process_vision_info
        text = self.template.format(category=expression)
        messages = [{'role':'user','content':[{'type':'image','image':grid},{'type':'text','text':text}]}]
        rendered = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = process_vision_info(messages)
        inputs = self.processor(text=[rendered],images=images,videos=videos,padding=True,return_tensors='pt')
        ids = inputs.input_ids[0].cpu()
        end_id = self.processor.tokenizer.convert_tokens_to_ids('<|vision_end|>')
        insertion = (ids == end_id).nonzero().flatten()
        if insertion.numel() != 1:
            raise RuntimeError('Selector must contain exactly one image')
        insertion = int(insertion[-1]) + 1
        with torch.no_grad():
            embedded = self.model.get_input_embeddings()(ids[None].to(self.device))
            visual = self.model.model.get_image_features(inputs.pixel_values.to(self.device), inputs.image_grid_thw.to(self.device))
            if isinstance(visual, (tuple, list)):
                visual = torch.cat(visual, dim=0)
            visual = visual.to(embedded.device, embedded.dtype)
            mask = (ids[None].to(self.device) == self.model.config.image_token_id).unsqueeze(-1).expand_as(embedded)
            assert int(mask[...,0].sum()) == visual.shape[0]
            embedded = embedded.masked_scatter(mask, visual).detach().cpu()
        return dict(ids=ids, embedded=embedded, insertion=insertion,
                    image_grid_thw=inputs.image_grid_thw.cpu(), prompt=text, chat_template=rendered)

    def sequence_score(self, prepared, index, soft):
        tokenizer = self.processor.tokenizer
        answer_ids = tokenizer.encode(str(index), add_special_tokens=False)
        if not answer_ids or any(i in tokenizer.all_special_ids for i in answer_ids):
            raise RuntimeError('Index has no valid text-token sequence')
        ids, at = prepared['ids'], prepared['insertion']
        tail = torch.tensor(answer_ids, dtype=torch.long)
        new_ids = torch.cat((ids[:at], torch.tensor(self.init_ids), ids[at:], tail))[None].to(self.device)
        prefix = prepared['embedded'].to(self.device)
        tail_embedding = self.model.get_input_embeddings()(tail.to(self.device))[None].detach()
        embedded = torch.cat((prefix[:,:at], soft.to(prefix.dtype)[None], prefix[:,at:], tail_embedding),dim=1)
        mask = torch.ones_like(new_ids)
        position_ids, _ = self.model.model.get_rope_index(new_ids,
            image_grid_thw=prepared['image_grid_thw'].to(self.device),attention_mask=mask)
        # Precomputed image embeddings preserve the actual multimodal RoPE.
        # Only the last m+1 logits are formed; avoid sequence*vocabulary logits.
        output = self.model(input_ids=new_ids, inputs_embeds=embedded, position_ids=position_ids,
                            attention_mask=mask, use_cache=False, logits_to_keep=len(answer_ids)+1, return_dict=True)
        logits = output.logits[0, :-1].float()
        labels = tail.to(logits.device)
        logp = torch.log_softmax(logits,dim=-1).gather(1,labels[:,None]).sum()
        del output
        return logp

    def distribution(self, prepared, n, soft):
        with torch.no_grad():
            logp = torch.stack([self.sequence_score(prepared, i, soft) for i in range(n)])
            if not torch.isfinite(logp).all():
                raise RuntimeError('Nonfinite selector sequence score')
            return logp.cpu(), torch.softmax(logp.float(),-1).cpu()

    def adapt(self, objects):
        """Exactly one optimizer step shared across all eligible objects in a row."""
        self.reset()
        torch.manual_seed(17)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(17)
        self.prompt = torch.nn.Parameter(self.initial.clone())
        self.active = True
        eligible = [o for o in objects if o['eligible']]
        cache = []
        started = time.perf_counter()
        for obj in eligible:
            before, probabilities, prepared = [], [], []
            for view, expression in [('original_grid',obj['expression']),('flip_grid',obj['flip_expression'])]:
                value = self.prepare(obj[view],expression)
                logp, p = self.distribution(value,len(obj['proposals']),self.prompt)
                before.append(logp.tolist()); probabilities.append(p); prepared.append(value)
            obj.update(before_log_probabilities=before,before_probabilities=[p.tolist() for p in probabilities],
                       entropy_before=float(entropy((probabilities[0]+probabilities[1])/2)))
            cache.append((obj, prepared, probabilities))
        steps, gradient_norm, delta = 0, None, 0.
        if eligible:
            self.optimizer = torch.optim.AdamW([self.prompt],lr=1e-3,weight_decay=0,betas=(.9,.999),eps=1e-8)
            self.optimizer.zero_grad(set_to_none=True)
            for obj, prepared, probabilities in cache:
                coefficients = entropy_logprob_coefficients(*probabilities,len(eligible))
                for view in range(2):
                    for index in range(len(obj['proposals'])):
                        with self.grad_forward():
                            value = self.sequence_score(prepared[view],index,self.prompt)
                            (1024 * coefficients[view][index].to(value.device) * value).backward()
            if self.prompt.grad is None:
                raise RuntimeError('Qwen backward did not reach the soft prompt')
            self.prompt.grad.div_(1024)
            gradient_norm = float(self.prompt.grad.norm())
            if not torch.isfinite(self.prompt.grad).all() or gradient_norm <= 0:
                raise RuntimeError('Soft-prompt gradient must be finite and nonzero')
            self.assert_base()
            self.optimizer.step()
            steps = 1
            delta = float((self.prompt.detach()-self.initial).norm())
            if not torch.isfinite(self.prompt).all() or delta <= 0:
                raise RuntimeError('AdamW did not update the prompt')
        for obj, prepared, _ in cache:
            after = [self.distribution(v,len(obj['proposals']),self.prompt) for v in prepared]
            obj.update(after_log_probabilities=[v[0].tolist() for v in after],
                       after_probabilities=[v[1].tolist() for v in after],
                       selected_index=int(after[0][1].argmax()),selection='original_grid_post_update_argmax')
            atomic(obj['folder']/'index_tokenization.json',
                   {str(i):self.processor.tokenizer.encode(str(i),add_special_tokens=False) for i in range(len(obj['proposals']))})
        result = dict(optimizer_steps=steps,eligible_objects=len(eligible),gradient_norm=gradient_norm,
                      prompt_delta_l2=delta,initial_embedding_hash=self.init_hash,
                      final_embedding_hash=tensor_hash(self.prompt),elapsed_s=time.perf_counter()-started,
                      base_frozen_verified=True,selector_only=True)
        return result
