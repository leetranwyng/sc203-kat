"""Apply the successful compatibility patches and trace-only intrinsics capture."""
import ast
from pathlib import Path
from .storage import file_hash


def patch(repo,assets):
    kind='apc' if (repo/'apc').is_dir() else 'sympl'
    root=Path(__file__).resolve().parents[3]
    if kind=='apc':
        from apc_kaggle_patches import patch_repo
        changes=patch_repo(repo,assets)
        from apc_full_reference import patch_reference_source
        p=repo/'apc/apc_pipeline.py';p.write_text(patch_reference_source(p.read_text(encoding='utf-8')),encoding='utf-8')
    else:
        import importlib.util
        spec=importlib.util.spec_from_file_location('native_sympl_patch',root/'profiles/sympl/overlay/scripts/patch.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        changes=module.patch_repo(repo,assets)
    # Set current-device explicitly for native CUDA GroundingDINO in both pipelines.
    if kind=='sympl':
        p=repo/'sympl/vision_modules/detection.py';s=p.read_text(encoding='utf-8')
        s=s.replace('load_model(config_path, ckpt_path)','load_model(config_path, ckpt_path, device=str(self.device))')
        s=s.replace('            text_threshold=self.config.detection.text_threshold,','            text_threshold=self.config.detection.text_threshold,\n            device=str(self.device),')
        p.write_text(s,encoding='utf-8')
    # Keep native thresholds/prompts. Only artifact file names are made portable.
    p=repo/kind/'vision_modules/detection.py';s=p.read_text(encoding='utf-8')
    s=s.replace('detection_candidates_{category}',"detection_candidates_{__import__('hashlib').sha256(category.encode()).hexdigest()[:16]}")
    ast.parse(s);p.write_text(s,encoding='utf-8')
    p=repo/kind/'vision_modules/depth.py';s=p.read_text(encoding='utf-8')
    old='        image = self.depth_transform(image)'
    s=s.replace(old,old+'\n        parameter = next(self.depth_model.parameters())\n        image = image.to(device=parameter.device, dtype=parameter.dtype)')
    if kind=='apc':
        # Record exact locally constructed K; do not replace its value/formula.
        tree=ast.parse(s);lines=s.splitlines(keepends=True)
        assignments=[n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='K' for t in n.targets)]
        for node in sorted(assignments,key=lambda n:n.end_lineno,reverse=True):
            lines[node.end_lineno:node.end_lineno]=["        from sc203_kat.oa2_fullbench.pipeline import native_snapshot\n        native_snapshot('depth_intrinsics', K)\n"]
        s=''.join(lines)
    ast.parse(s);p.write_text(s,encoding='utf-8')
    changes.append(dict(pipeline=kind,compatibility='prior native fixes; explicit device; safe filenames; depth tensor alignment',
                        intrinsics='record only; no change to K',detection_sha256=file_hash(repo/kind/'vision_modules/detection.py'),depth_sha256=file_hash(p)))
    return changes
