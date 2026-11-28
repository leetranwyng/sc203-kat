"""Native 30px crop grids with proposal-preserving horizontal reflection."""
import ast
import io
import re

from .common import image_hash, sha

FLIP_RULES = {
    'version': 'A-image-direction-v1',
    'default': 'No directional words: expression unchanged.',
    'rewrite': 'Swap left/right only inside an explicit image/photo/picture/frame qualifier.',
    'ambiguous': 'Any other left/right/leftmost/rightmost reference: native selector; excluded from loss.',
    'invalid_crop': 'Retain native original selector; excluded from loss; no proposal reordering.',
    'singleton': 'Use the only original proposal without optimization.',
    'empty': 'Native estimate_scene_geometry returns None (method_failure).',
}
_DIRECTION = re.compile(r'\b(left|right|leftmost|rightmost)(?:-hand)?\b', re.I)
_EXPLICIT = re.compile(
    r'\b(?:on\s+)?(?:the\s+)?(?:left|right)(?:\s+(?:side|edge))?\s+of\s+(?:the\s+)?(?:image|photo|picture|frame)\b'
    r'|\b(?:leftmost|rightmost)\s+(?:in|of)\s+(?:the\s+)?(?:image|photo|picture|frame)\b', re.I)


def flip_expression(expression):
    hits = list(_DIRECTION.finditer(expression))
    spans = [m.span() for m in _EXPLICIT.finditer(expression)]
    if not hits:
        return expression, 'unchanged', True
    if not all(any(a <= m.start() and m.end() <= b for a, b in spans) for m in hits):
        return expression, 'ambiguous_direction_native', False
    opposite = {'left': 'right', 'right': 'left', 'leftmost': 'rightmost', 'rightmost': 'leftmost'}
    def swap(m):
        value = opposite[m.group().lower()]
        return value.capitalize() if m.group()[0].isupper() else value
    return _DIRECTION.sub(swap, expression), 'explicit_image_direction_swap', True


def native_prompt(path):
    """Read the live native f-string, including its whitespace; never paraphrase."""
    tree = ast.parse(path.read_text(encoding='utf-8'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'DetectionModule')
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'run_detection_refinement')
    value = next(n.value for n in fn.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'prompt_refinement' for t in n.targets))
    if not isinstance(value, ast.JoinedStr):
        raise RuntimeError('Native selector prompt is no longer the expected f-string')
    parts = []
    for n in value.values:
        if isinstance(n, ast.Constant):
            parts.append(n.value)
        elif isinstance(n, ast.FormattedValue) and isinstance(n.value, ast.Name) and n.value.id == 'category':
            parts.append('{category}')
        else:
            raise RuntimeError('Unexpected field in native selector prompt')
    return ''.join(parts)


def pixel_boxes(boxes, size):
    import torch
    w, h = size
    return [[int((cx - bw / 2) * w), int((cy - bh / 2) * h),
             int((cx + bw / 2) * w), int((cy + bh / 2) * h)]
            for cx, cy, bw, bh in torch.tensor(boxes, dtype=torch.float32)]


def reflect_box(box, width):
    x0, y0, x1, y1 = box
    return [width - x1, y0, width - x0, y1]


def expanded(box, size):
    w, h = size
    a, b, c, d = box
    return [max(0, a - 30), max(0, b - 30), min(w, c + 30), min(h, d + 30)]


def make_grid(crops, visualize_crops):
    import numpy as np
    import matplotlib.pyplot as plt
    from PIL import Image
    fig = visualize_crops([np.asarray(c) for c in crops])
    try:
        buf = io.BytesIO()
        fig.savefig(buf)
        buf.seek(0)
        grid = Image.open(buf).convert('RGB')
    finally:
        plt.close(fig)
    return grid.resize((grid.width // 3, grid.height // 3))


def prepare_object(image, expression, role, proposals, object_id, folder, visualize_crops):
    from PIL import ImageOps
    folder.mkdir(parents=True, exist_ok=True)
    proposals = [[float(x) for x in b] for b in proposals]
    boxes = pixel_boxes(proposals, image.size)
    flipped_boxes = [reflect_box(b, image.width) for b in boxes]
    crops = [image.crop(expanded(b, image.size)) for b in boxes]
    flip = ImageOps.mirror(image)
    fcrops = [flip.crop(expanded(b, image.size)) for b in flipped_boxes]
    valid = bool(crops) and all(c.width > 0 and c.height > 0 for c in crops + fcrops)
    text, policy, semantic = flip_expression(expression)
    spec = dict(object_id=object_id, expression=expression, role=role, flip_expression=text,
                flip_policy=policy, proposal_hash=sha(proposals), proposals=proposals,
                boxes_pixel=boxes, flipped_boxes_pixel=flipped_boxes,
                proposal_order=list(range(len(boxes))), original_grid_hash=None, flip_grid_hash=None,
                eligible=len(boxes) >= 2 and valid and semantic, crop_valid=valid,
                original_grid=None, flip_grid=None, folder=folder)
    if valid:
        # Verify before adding labels; never mirror an already labeled grid.
        assert all(image_hash(ImageOps.mirror(a)) == image_hash(b) for a, b in zip(crops, fcrops))
        for key, values in [('original_grid', crops), ('flip_grid', fcrops)]:
            grid = make_grid(values, visualize_crops)
            grid.save(folder / (key + '.png'))
            spec[key] = grid
            spec[key + '_hash'] = image_hash(grid)
    else:
        spec['flip_policy'] = 'empty_native' if not boxes else 'invalid_crop_native'
    if len(boxes) == 1:
        spec['flip_policy'] = 'singleton'
    return spec
