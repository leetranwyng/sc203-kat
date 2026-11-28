"""Pinned OA2 persistent CPU-resident worker, temporarily using physical GPU 1."""
import json
import math
import sys
from pathlib import Path


def front(azimuth,elevation,roll):
    a,e,r = map(math.radians,(azimuth,elevation,roll))
    return [-math.cos(r)*math.sin(a)+math.sin(r)*math.sin(e)*math.cos(a),
            math.sin(r)*math.sin(a)+math.cos(r)*math.sin(e)*math.cos(a),
            -math.cos(e)*math.cos(a)]


def main(config_path):
    import gc
    import numpy as np
    import torch
    from PIL import Image
    cfg = json.loads(Path(config_path).read_text())
    sys.path.insert(0,cfg['repo'])
    from vision_tower import VGGT_OriAny_Ref
    from utils.app_utils import preprocess_images,val_fit_alpha
    model = VGGT_OriAny_Ref(out_dim=900,dtype=torch.float16,nopretrain=True)
    state = torch.load(cfg['weights'],map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True)
    del state
    model.eval().cpu()
    for line in sys.stdin:
        try:
            request = json.loads(line)
            folder = Path(request['folder'])
            torch.cuda.reset_peak_memory_stats()
            model.to('cuda:0')
            with Image.open(folder/'input.png') as im, torch.inference_mode():
                batch = preprocess_images([im.convert('RGB')],mode='pad').to('cuda:0')[None]
                logits = model(batch).reshape(-1).float().cpu()
            if logits.numel()!=900 or not torch.isfinite(logits).all():
                raise ValueError('OA2 must return 900 finite logits')
            angles = [int(logits[:360].argmax()),int(logits[360:540].argmax())-90,int(logits[540:].argmax())-180]
            vector = front(*angles)
            assert np.isclose(np.linalg.norm(vector),1)
            result = dict(identity=cfg['identity'],model='Orient Anything V2',angles=angles,direction_vector=vector,
                          symmetry_alpha=float(val_fit_alpha(logits[:360].sigmoid().numpy()[None].copy())[0]),
                          frame='SymPL camera: x right, y down, z away',crop_policy='RGB tight box + official pad',
                          peak_vram_gib=torch.cuda.max_memory_allocated()/2**30,physical_gpu_index=1,dtype='float16')
            np.save(folder/'logits.npy',logits.numpy())
            (folder/'orientation.json').write_text(json.dumps(result))
            del batch
            model.cpu()
            gc.collect()
            torch.cuda.empty_cache()
            result['gpu_released_after_call'] = True
            print('SC203_OA2_RESULT '+json.dumps(result),flush=True)
        except Exception:
            import traceback
            print('SC203_OA2_RESULT '+json.dumps(dict(error=traceback.format_exc())),flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
