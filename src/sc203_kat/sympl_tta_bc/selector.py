"""Four-view SymPL proposal selection and per-question soft-prompt adaptation."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import random
import re

import numpy as np
from PIL import Image, ImageOps

SEED = 17
SOFT_TOKENS = 4
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.0
VIEW_NAMES = ("original", "flip", "shuffle", "flip_shuffle")
SCORING_POLICY = {
    "continuation": "decimal displayed index without whitespace or EOS",
    "sequence_score": "sum of conditional token log probabilities",
    "normalization": "softmax of sequence scores over valid displayed indices",
    "soft_prompt": "replace the first four ordinary text embeddings with independent FP32 copies",
    "selector_precision": "base model dtype; FP32 probabilities, entropy, and optimizer",
    "backward": "two-pass exact vector-Jacobian products of mean object entropy; one view graph at a time",
}


def json_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def stable_permutation(count, sample_id, object_id):
    order = list(range(count))
    if count < 2:
        return order
    digest = json_hash([SEED, str(sample_id), str(object_id)])
    generator = random.Random(int(digest, 16))
    generator.shuffle(order)
    if order == list(range(count)):
        order = order[1:] + order[:1]
    return order


_LATERAL = re.compile(r"\b(?:left|right)(?:most)?\b", re.IGNORECASE)
_IMAGE_LATERAL = re.compile(
    r"\b(?:leftmost|rightmost)\b|"
    r"\b(?:left|right)\b(?=\s+(?:side|edge|half)\s+of\s+(?:the\s+)?(?:image|picture|photo|frame)\b)|"
    r"(?<=on the )\b(?:left|right)\b(?=\s*$)",
    re.IGNORECASE,
)


def flipped_expression(expression):
    """Swap only textual cues whose horizontal image coordinate is explicit."""
    lateral = list(_LATERAL.finditer(expression))
    clear = list(_IMAGE_LATERAL.finditer(expression))
    if not lateral:
        return expression, "no_lateral_cue"
    if [x.span() for x in clear] != [x.span() for x in lateral]:
        return expression, "ambiguous_native"

    def swap(match):
        original = match.group()
        pairs = {"left": "right", "right": "left", "leftmost": "rightmost", "rightmost": "leftmost"}
        replacement = pairs[original.lower()]
        if original.isupper():
            return replacement.upper()
        if original.istitle():
            return replacement.capitalize()
        return replacement

    return _IMAGE_LATERAL.sub(swap, expression), "rewritten_image_lateral"


def refinement_prompt(expression):
    """The existing native SymPL selector text, including its whitespace."""
    return f"""
        The input images are the cropped regions from the original image that correspond to description : '{expression}'.
        Look at each of these images and select the one that best matches description : '{expression}'.
        Your response should return only the index number of the image you selected.
        Note : If multiple images are considered a match, select the one with the lowest index number.
        """


def pixel_boxes(proposals, size):
    values = np.asarray(proposals, dtype=np.float32).reshape(-1, 4)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite native Grounding DINO proposals")
    centers, half = values[:, :2], values[:, 2:] / np.float32(2)
    xyxy = np.concatenate([centers - half, centers + half], axis=1)
    return (xyxy * np.array([*size, *size], dtype=np.float32)).astype(int).tolist()


def _context_box(box, width, height):
    x1, y1, x2, y2 = box
    return max(0, x1 - 30), max(0, y1 - 30), min(width, x2 + 30), min(height, y2 + 30)


def _render_grid(crops):
    # Import the same labeled Matplotlib renderer used by the pinned native selector.
    import matplotlib.pyplot as plt
    from sympl.vision_modules.vision_utils import visualize_crops

    figure = visualize_crops(crops)
    try:
        buffer = BytesIO()
        figure.savefig(buffer, format="png")
        buffer.seek(0)
        with Image.open(buffer) as loaded:
            image = loaded.convert("RGB")
        width, height = image.size
        return image.resize((width // 3, height // 3))
    finally:
        plt.close(figure)


@dataclass
class View:
    name: str
    grid: Image.Image
    prompt: str
    displayed_to_original: list[int]
    path: str | None
    sha256: str


@dataclass
class PreparedObject:
    object_id: str
    expression: str
    role: str
    boxes: list[list[int]]
    proposal_hash: str
    flip_policy: str
    permutation: list[int]
    route: str
    views: list[View] = field(default_factory=list)

    def evidence(self):
        result = {
            "object_id": self.object_id, "expression": self.expression, "role": self.role,
            "boxes": self.boxes, "proposal_hash": self.proposal_hash,
            "flip_policy": self.flip_policy, "permutation": self.permutation, "route": self.route,
            "views": {},
        }
        for name in VIEW_NAMES:
            result[f"{name}_grid_hash"] = None
        for view in self.views:
            result[f"{view.name}_grid_hash"] = view.sha256
            result["views"][view.name] = {
                "grid_path": view.path, "grid_hash": view.sha256, "prompt": view.prompt,
                "prompt_hash": hashlib.sha256(view.prompt.encode("utf-8")).hexdigest(),
                "displayed_to_original": view.displayed_to_original,
            }
        return result


def prepare_object(image, expression, boxes_output, *, sample_id, object_id, role, trace_dir,
                   renderer=None):
    """Freeze one ordered native cxcywh proposal list and its four numbered views."""
    if hasattr(boxes_output, "detach"):
        boxes_output = boxes_output.detach().cpu().tolist()
    image = image.convert("RGB")
    boxes = pixel_boxes(boxes_output, image.size)
    expression_flip, policy = flipped_expression(expression)
    permutation = stable_permutation(len(boxes), sample_id, object_id)
    route = "tta"
    if not boxes:
        route = "empty"
    elif len(boxes) == 1:
        route = "singleton"
    elif policy == "ambiguous_native":
        route = "native"
    prepared = PreparedObject(str(object_id), expression, role, boxes,
                              json_hash(np.asarray(boxes_output, dtype=np.float32).tolist()),
                              policy, permutation, route)
    if route == "empty":
        return prepared

    width, height = image.size
    original_crops = [_context_box(box, width, height) for box in boxes]
    if any(x1 >= x2 or y1 >= y2 for x1, y1, x2, y2 in original_crops):
        prepared.route = "native" if len(boxes) > 1 else "singleton"
        prepared.flip_policy = "invalid_crop_native"
        return prepared

    normal = list(range(len(boxes)))
    flipped = ImageOps.mirror(image)
    # Expand and clip in the original frame. Mirror the resulting rectangle before cropping.
    # The crop's content is therefore reflected, while its number is freshly rendered.
    flipped_crops = [(width - x2, y1, width - x1, y2) for x1, y1, x2, y2 in original_crops]
    variants = (
        (image, original_crops, expression, normal),
        (flipped, flipped_crops, expression_flip, normal),
        (image, original_crops, expression, permutation),
        (flipped, flipped_crops, expression_flip, permutation),
    )
    directory = None if trace_dir is None else Path(trace_dir) / json_hash(str(object_id))[:16]
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
    render = renderer or _render_grid
    for name, (frame, crop_boxes, view_expression, order) in zip(VIEW_NAMES, variants):
        grid = render([np.asarray(frame.crop(crop_boxes[i])) for i in order])
        content = BytesIO()
        grid.save(content, format="PNG")
        payload = content.getvalue()
        path = None if directory is None else directory / (name + ".png")
        if path is not None:
            path.write_bytes(payload)
        prepared.views.append(View(name, grid, refinement_prompt(view_expression), list(order),
                                  str(path) if path is not None else None,
                                  hashlib.sha256(payload).hexdigest()))
    return prepared


def align_probabilities(probabilities, displayed_to_original):
    """Map p(displayed grid number) back into original proposal ID order."""
    import torch

    order = torch.tensor(displayed_to_original, dtype=torch.long, device=probabilities.device)
    return torch.zeros_like(probabilities).scatter(0, order, probabilities)


def alignment_fixture():
    """An object moves from displayed slot zero to slot two in the shuffled view."""
    import torch

    original = torch.tensor([0.8, 0.1, 0.1])
    shuffled = torch.tensor([0.1, 0.1, 0.8])
    aligned = align_probabilities(shuffled, [1, 2, 0])
    torch.testing.assert_close(aligned, original)
    return {"original_displayed_to_original": [0, 1, 2], "original_probabilities": original.tolist(),
            "shuffled_displayed_to_original": [1, 2, 0], "shuffled_probabilities": shuffled.tolist(),
            "shuffled_aligned": aligned.tolist(), "averaged_aligned": ((aligned + original) / 2).tolist()}


def entropy_and_vjp(aligned_views, objects_in_loss):
    """Return H(mean(p)) and its derivative shared by the object's view forwards."""
    import torch

    probabilities = torch.stack(aligned_views).mean(dim=0)
    safe = probabilities.clamp_min(torch.finfo(probabilities.dtype).tiny)
    entropy = -(probabilities * safe.log()).sum()
    derivative = -(safe.log() + (probabilities >= torch.finfo(probabilities.dtype).tiny).to(safe.dtype))
    return probabilities, entropy, derivative / (len(aligned_views) * objects_in_loss)


@dataclass
class EncodedView:
    view: View
    inputs: dict
    text_positions: list[int]
    init_token_ids: list[int]
    answers: list[list[int]]


def _messages(view):
    return [{"role": "user", "content": [
        {"type": "image", "image": view.grid}, {"type": "text", "text": view.prompt}
    ]}]


class BCSelector:
    """Score Qwen2.5-VL continuations while keeping every base model weight frozen."""

    def __init__(self, model, processor):
        self.model = model.eval().requires_grad_(False)
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.embedding = model.get_input_embeddings()
        self.device = self.embedding.weight.device

    def encode(self, view):
        from qwen_vl_utils import process_vision_info

        messages = _messages(view)
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = process_vision_info(messages)
        inputs = dict(self.processor(text=[text], images=images, videos=videos,
                                     padding=True, return_tensors="pt"))
        ids = inputs["input_ids"][0].tolist()
        vision_end = self.tokenizer.convert_tokens_to_ids("<|vision_end|>")
        vision_boundaries = [position for position, value in enumerate(ids) if value == vision_end]
        if len(vision_boundaries) != 1:
            raise ValueError("Expected one numbered selector grid before the refinement text")
        positions = []
        special = set(self.tokenizer.all_special_ids)
        start = vision_boundaries[0] + 1
        # Validate that the documented text start matches the actual processed token prefix.
        prompt_ids = self.tokenizer(view.prompt, add_special_tokens=False).input_ids
        if ids[start:start + SOFT_TOKENS] != prompt_ids[:SOFT_TOKENS]:
            raise ValueError("Cannot verify text-token boundary of the selector prompt")
        for position in range(start, start + len(prompt_ids)):
            if ids[position] not in special:
                positions.append(position)
            if len(positions) == SOFT_TOKENS:
                break
        if len(positions) != SOFT_TOKENS:
            raise ValueError("The refinement prompt lacks four ordinary text tokens")
        prefix = self.tokenizer(text, add_special_tokens=False).input_ids
        answers = []
        for index in range(len(view.displayed_to_original)):
            sequence = self.tokenizer(text + str(index), add_special_tokens=False).input_ids
            answer_ids = sequence[len(prefix):]
            if sequence[:len(prefix)] != prefix or not answer_ids or any(t in special for t in answer_ids):
                raise ValueError(f"Cannot resolve the actual tokenizer continuation for index {index}")
            answers.append(answer_ids)
        return EncodedView(view, inputs, positions, [ids[pos] for pos in positions], answers)

    def logits(self, inputs, count, soft_prompt, text_positions):
        import torch

        handle = None
        if soft_prompt is not None:
            def substitute(_embedding, _args, values):
                indices = torch.tensor(text_positions, device=values.device, dtype=torch.long)
                copies = soft_prompt.to(device=values.device, dtype=values.dtype).unsqueeze(0)
                return values.index_copy(1, indices, copies)

            handle = self.embedding.register_forward_hook(substitute)
        try:
            return self.model(**inputs, use_cache=False, return_dict=True, logits_to_keep=count).logits
        finally:
            if handle is not None:
                handle.remove()

    def score(self, encoded, soft_prompt=None):
        import torch

        inputs = {key: value.to(self.device) for key, value in encoded.inputs.items()}
        answers = encoded.answers
        if all(len(answer) == 1 for answer in answers):
            logits = self.logits(inputs, 1, soft_prompt, encoded.text_positions)[0, 0].float()
            answer_ids = torch.tensor([answer[0] for answer in answers], device=logits.device)
            scores = logits.log_softmax(dim=-1).index_select(0, answer_ids)
        else:
            sequence_scores = []
            for answer in answers:
                answer_prefix = torch.tensor([answer[:-1]], device=self.device, dtype=torch.long)
                extra_mask = inputs["attention_mask"].new_ones((1, len(answer) - 1))
                conditioned = dict(inputs, input_ids=torch.cat([inputs["input_ids"], answer_prefix], dim=1),
                                   attention_mask=torch.cat([inputs["attention_mask"], extra_mask], dim=1))
                logits = self.logits(conditioned, len(answer), soft_prompt, encoded.text_positions)[0].float()
                answer_ids = torch.tensor(answer, device=logits.device).unsqueeze(1)
                log_probabilities = logits.log_softmax(dim=-1)
                sequence_scores.append(log_probabilities.gather(1, answer_ids).sum())
            scores = torch.stack(sequence_scores)
        return scores.softmax(dim=0)

    @contextmanager
    def checkpoint_decoder(self):
        """Checkpoint only decoder layers, maintaining evaluation behavior."""
        from functools import partial
        from torch.utils.checkpoint import checkpoint

        layers = self.model.model.language_model.layers
        saved = []
        for layer in layers:
            saved.append((layer, layer.training, layer.gradient_checkpointing,
                          getattr(layer, "_gradient_checkpointing_func", None)))
            # This invokes HF's checkpoint wrapper without toggling child attention/dropout modes.
            layer.training = True
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)
        try:
            yield
        finally:
            for layer, training, checkpointing, function in saved:
                layer.training = training
                layer.gradient_checkpointing = checkpointing
                if function is None:
                    del layer._gradient_checkpointing_func
                else:
                    layer._gradient_checkpointing_func = function

    def prompt_init(self, token_ids):
        import torch

        indices = torch.tensor(token_ids, device=self.device, dtype=torch.long)
        parameter = self.embedding.weight.detach().index_select(0, indices).to(dtype=torch.float32).clone()
        digest = hashlib.sha256(parameter.cpu().contiguous().numpy().astype("<f4", copy=False).tobytes()).hexdigest()
        record = {"token_ids": token_ids, "embedding_sha256": digest, "dtype": "float32",
                  "parameter_shape": list(parameter.shape)}
        return parameter.requires_grad_(), record

    def select(self, objects, mode):
        """Select one row's boxes; no prompt state survives this method."""
        import torch

        if mode not in {"B", "C"}:
            raise ValueError(f"Unknown selector mode {mode!r}")
        if mode == "C" and torch.is_inference_mode_enabled():
            raise RuntimeError("C selector requires autograd; call it outside torch.inference_mode()")
        decisions = [item.evidence() for item in objects]
        eligible = [index for index, item in enumerate(objects) if item.route == "tta"]
        result = {"decisions": decisions, "optimizer_steps": 0, "prompt_init": None,
                  "backward_memory": None, "loss": None, "eligible_objects": len(eligible)}
        for item, decision in zip(objects, decisions):
            selected = 0 if item.route == "singleton" else None
            self._set_selection(item, decision, selected)
            self._set_pre_update(item, decision, selected)
            if selected is not None:
                decision["aligned_probabilities"] = [1.0]
                decision["pre_update_original_probabilities"] = [1.0]
                for row in decision["views"].values():
                    row.update(displayed_probabilities=[1.0], aligned_probabilities=[1.0])
        if not eligible:
            return result

        encoded = {index: [self.encode(view) for view in objects[index].views] for index in eligible}
        token_ids = encoded[eligible[0]][0].init_token_ids
        if any(view.init_token_ids != token_ids for views in encoded.values() for view in views):
            raise ValueError("All objects and views must share the four fixed refinement prefix tokens")

        soft_prompt = None
        if mode == "C":
            torch.manual_seed(SEED)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(SEED)
            soft_prompt, result["prompt_init"] = self.prompt_init(token_ids)

        gradients = {}
        entropy_values = []
        with torch.no_grad():
            for index, views in encoded.items():
                item, decision = objects[index], decisions[index]
                aligned = []
                for batch in views:
                    raw = self.score(batch, soft_prompt)
                    view = batch.view
                    probability = align_probabilities(raw, view.displayed_to_original)
                    aligned.append(probability)
                    decision["views"][view.name].update(
                        displayed_probabilities=raw.tolist(), aligned_probabilities=probability.tolist(),
                        index_token_ids=batch.answers, text_token_positions=batch.text_positions,
                    )
                average, entropy, gradient = entropy_and_vjp(aligned, len(eligible))
                decision["aligned_probabilities"] = average.tolist()
                decision["pre_update_original_probabilities"] = aligned[0].tolist()
                self._set_pre_update(item, decision, int(aligned[0].argmax()))
                entropy_values.append(float(entropy))
                if mode == "B":
                    self._set_selection(item, decision, int(average.argmax()))
                gradients[index] = gradient

        if mode == "B":
            return result

        result["loss"] = math.fsum(entropy_values) / len(eligible)
        if not math.isfinite(result["loss"]):
            raise RuntimeError("C entropy is not finite")
        optimizer = torch.optim.AdamW([soft_prompt], lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        optimizer.zero_grad(set_to_none=True)
        memory = self._memory_start()
        with torch.enable_grad(), self.checkpoint_decoder():
            for index, views in encoded.items():
                for batch in views:
                    raw = self.score(batch, soft_prompt)
                    aligned = align_probabilities(raw, batch.view.displayed_to_original)
                    aligned.backward(gradients[index].to(aligned.device))
                    del raw, aligned
        if soft_prompt.grad is None or not torch.isfinite(soft_prompt.grad).all():
            raise RuntimeError("C prompt gradients are missing or non-finite")
        result["backward_memory"] = self._memory_end(memory)
        result["soft_prompt_grad_norm"] = float(soft_prompt.grad.norm())
        optimizer.step()
        result["optimizer_steps"] = 1
        with torch.no_grad():
            for index, views in encoded.items():
                item, decision = objects[index], decisions[index]
                probabilities = self.score(views[0], soft_prompt)
                decision["post_update_original_probabilities"] = probabilities.tolist()
                self._set_selection(item, decision, int(probabilities.argmax()))
        return result

    @staticmethod
    def _set_selection(item, decision, index):
        decision["selected_index"] = index
        decision["selected_box"] = item.boxes[index] if index is not None else None

    @staticmethod
    def _set_pre_update(item, decision, index):
        decision["pre_update_original_index"] = index
        decision["pre_update_original_box"] = item.boxes[index] if index is not None else None

    @staticmethod
    def _memory_start():
        import torch

        baseline = {}
        for device in range(torch.cuda.device_count()):
            torch.cuda.synchronize(device)
            baseline[device] = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        return baseline

    @staticmethod
    def _memory_end(baseline):
        import torch

        measurements = {}
        for device, allocated in baseline.items():
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_allocated(device)
            measurements[str(device)] = {
                "before_allocated_bytes": allocated, "peak_allocated_bytes": peak,
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                "extra_allocated_bytes": peak - allocated,
            }
        return measurements
