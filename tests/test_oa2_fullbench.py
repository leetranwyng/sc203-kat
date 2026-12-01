"""Official input identity, portable evidence, and per-ID recovery on CPU."""
import base64
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from sc203_kat.oa2_fullbench.data import load,select_sanity,pixel_hash
from sc203_kat.oa2_fullbench.storage import Journal,atomic,digest
from sc203_kat.oa2_fullbench.trace import Trace
from sc203_kat.oa2_fullbench.run import inference_input


class FullbenchTests(unittest.TestCase):
    def dataset(self,root):
        buf=io.BytesIO();Image.new('RGB',(20,12),'red').save(buf,format='PNG');payload=base64.b64encode(buf.getvalue()).decode()
        path=root/'official.tsv'
        with path.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=['index','qid','category','image','question','A','B','answer'],delimiter='\t');w.writeheader()
            for i in range(12):
                cat=['orientation_on_the_left','orientation_in_front_of','multi_object_facing'][min(i//2,2)]
                qid='outside' if i==6 else 'outside-flip' if i==7 else 'qid'+str(i)
                w.writerow(dict(index=i,qid=qid,category=cat,image='11' if i==0 else payload if i==11 else '0',
                    question='is the target in front of me or behind me?',A='behind',B='in front of',answer='B'))
        return path

    def test_original_wording_all_rows_options_and_gold_separation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);rows,labels=load(self.dataset(root),root/'images')
            self.assertEqual(len(rows),12);self.assertEqual(len(labels),12)
            for row in rows:
                self.assertEqual(row['question'],'is the target in front of me or behind me?')
                self.assertEqual(row['options'],{'A':'behind','B':'in front of'})
                self.assertNotIn('answer',row);self.assertNotIn('answer',row['source_fields'])
                self.assertNotIn('answer',inference_input(row))
                self.assertTrue(Path(row['image_path']).exists())
            self.assertTrue(rows[7]['is_flip']);self.assertEqual(rows[6]['source_group'],rows[7]['source_group'])

    def test_shared_ten_six_historical_four_new_and_flip(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);rows,_=load(self.dataset(root),root/'images');history=[]
            for r in rows[:6]:history.append(dict(sample_id=r['row_id'],pixel_sha256=pixel_hash(Path(r['image_path']).read_bytes()),
                source_question=r['question'],source_choices=r['options'],question=r['question'],choices=r['options']))
            first,selection=select_sanity(rows,history);second,_=select_sanity(rows,history)
            self.assertEqual([r['row_id'] for r in first],[r['row_id'] for r in second])
            self.assertEqual(selection['historical_selected'],6);self.assertEqual(selection['outside_cohort'],4)
            self.assertEqual(selection['original_flip_pair'],['6','7'])

    def test_lossless_trace_and_resume_rejects_corrupt_artifact(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);row=dict(row_id='1',input_hash='input');trace=Trace(root,row,{'qwen':'pinned'})
            original=np.arange(100,dtype=np.float32).reshape(10,10)
            value=trace.pack(original);loaded=np.load(root/value['artifact'],allow_pickle=False)['value']
            np.testing.assert_array_equal(original,loaded)
            manifest=dict(fingerprint='fp',official_total=1,shard={'count':1,'index':0})
            atomic(root/'run_manifest.json',manifest)
            journal=Journal(root,manifest,[row]);trace.event(phase='error',stage='reader',error='fixture')
            result=dict(status='error',prediction=None,stage='reader',reason='fixture',input_hash='input')
            journal.save(row,result,trace)
            self.assertTrue(journal.valid(result))
            resumed=Journal(root,manifest,[row]);resumed.restore(root);self.assertIn('1',resumed.results)
            (root/value['artifact']).write_bytes(b'broken')
            resumed=Journal(root,manifest,[row]);resumed.restore(root);self.assertNotIn('1',resumed.results)
            summary=json.loads((root/'run_summary.json').read_text(encoding='utf-8'));self.assertEqual(summary['errors'],1)

    def test_actual_vlm_images_are_ordered_and_text_only_is_explicit(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as d:
            trace=Trace(d,dict(row_id='1'),{})
            owner=SimpleNamespace(process_messages=lambda messages:'raw')
            undo=trace.hook(owner,'process_messages')
            owner.process_messages([dict(content=[dict(type='image',image=Image.new('RGB',(2,2),'red')),
                                                dict(type='image',image=Image.new('RGB',(2,2),'blue'))])])
            owner.process_messages([dict(content=[dict(type='text',text='hello')])]);undo()
            events=[json.loads(x) for x in (trace.folder/'calls.jsonl').read_text(encoding='utf-8').splitlines()]
            start=[e for e in events if e['phase']=='start']
            self.assertEqual([x['content_index'] for x in start[0]['ordered_image_inputs']],[0,1])
            self.assertTrue(start[1]['text_only'])

    def test_resume_repairs_a_corrupt_destination_from_valid_attached_output(self):
        with tempfile.TemporaryDirectory() as d:
            source=Path(d)/'previous';dest=Path(d)/'new'
            row=dict(row_id='1',input_hash='input');manifest=dict(fingerprint='fp',official_total=1,shard={'count':1,'index':0})
            trace=Trace(source,row,{});value=trace.pack(np.arange(8));trace.event(stage='fixture')
            atomic(source/'run_manifest.json',manifest)
            old=Journal(source,manifest,[row]);old.save(row,dict(status='error',prediction=None,stage='fixture',input_hash='input'),trace)
            corrupt=dest/value['artifact'];corrupt.parent.mkdir(parents=True);corrupt.write_bytes(b'incomplete previous copy')
            resumed=Journal(dest,manifest,[row]);resumed.restore(source)
            self.assertIn('1',resumed.results)
            self.assertTrue(resumed.valid(resumed.results['1']))

    def test_setup_generated_scripts_parse(self):
        import ast
        source=Path(__file__).resolve().parents[1]/'src/sc203_kat/oa2_fullbench/setup.py'
        tree=ast.parse(source.read_text(encoding='utf-8'))
        for n in ast.walk(tree):
            if isinstance(n,ast.Call) and getattr(n.func,'attr',None)=='write_text' and n.args and isinstance(n.args[0],ast.Constant):
                text=n.args[0].value
                if isinstance(text,str) and text.startswith('from sc203_kat'):ast.parse(text)

    def test_four_launchers_and_full_has_no_sanity_dependency_or_evaluation(self):
        import ast
        root=Path(__file__).resolve().parents[1]
        for pipeline in ('apc_vis','sympl'):
            for mode in ('sanity','full'):
                p=root/'notebooks/oa2_fullbench'/f'{pipeline}_oa2_{mode}.ipynb'
                notebook=json.loads(p.read_text(encoding='utf-8'))
                code='\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code')
                ast.parse(code)
                if mode=='full':
                    for forbidden in ('run_smoke_first','sanity_gate','sanity_view','gallery','accuracy','evaluate','input('):
                        self.assertNotIn(forbidden,code)
                self.assertIn('sc203_kat.oa2_fullbench.setup',code)
                self.assertNotIn('sc203_kat.sympl_tta_a',code)

    def test_oa2_orientation_preserves_roll_and_unit_vector(self):
        from sc203_kat.oa2_fullbench.oa2_worker import front
        np.testing.assert_allclose(front(0,0,0),[0,0,-1])
        for a,e,r in [(30,20,90),(180,-40,20),(270,30,-50)]:
            self.assertAlmostEqual(float(np.linalg.norm(front(a,e,r))),1)
        self.assertFalse(np.allclose(front(60,30,0),front(60,30,90)))

    def test_apc_accepts_camera_for_observed_height_prompt(self):
        import sys
        from unittest.mock import patch
        sources=Path(__file__).resolve().parents[1]/'profiles/apc_vis/sources'
        with patch.object(sys,'path',[str(sources),*sys.path]):
            from apc_full_reference import ReferenceViewerError,resolve_viewer
        response='[Perspective] ++camera++'
        scene={'camera':{},'baseball glove':{},'red hat':{}}
        with tempfile.TemporaryDirectory() as d:
            for relation in ('higher','lower'):
                question=f'Consider the real-world 3D locations of the objects. Which object has a {relation} location?'
                prompt=question+'\nAnswer options:\nA. baseball glove\nB. red hat'
                self.assertEqual(resolve_viewer(response,prompt,scene,trace=d),'camera')
                audit=json.loads((Path(d)/'reference_viewer.json').read_text(encoding='utf-8'))
                self.assertEqual(audit['strategy'],'implicit_camera_height_question')
                self.assertEqual(audit['candidate_matches'],['camera'])
            self.assertEqual(resolve_viewer(response,"From the camera's perspective, which object is on the left?",scene,trace=d),'camera')
            allocentric="If I stand at the airplane's position facing where it is facing, is the glove on my left?"
            self.assertEqual(resolve_viewer(response,allocentric,dict(scene,airplane={}),trace=d),'airplane')
            with self.assertRaises(ReferenceViewerError):
                resolve_viewer(response,allocentric,scene,trace=d)

    def test_sympl_height_keeps_two_complete_entities_across_choice_orders(self):
        from sc203_kat.oa2_fullbench.sympl_relations import relation_overrides

        hat = 'red hat of the person in red in the back'
        glove = 'baseball glove'
        row = dict(category='height_higher', question='Which object has a higher location?')
        for choices in ({'A': hat, 'B': glove}, {'A': glove, 'B': hat}):
            stages = relation_overrides(None, dict(row, options=choices))
            entities, history = stages['get_objects_of_interest'](None, None, None, row['question'])
            self.assertEqual(entities, [glove, hat])
            viewer, members, _ = stages['get_reference_viewer'](None, None, None, row['question'], entities, history)
            self.assertEqual((viewer, members), ('camera', [glove, hat, 'camera']))
        self.assertEqual(relation_overrides(None, dict(row, options={'A': hat, 'B': hat})), {})

    def test_sympl_front_behind_projects_one_target_along_viewer_orientation(self):
        from types import SimpleNamespace
        from sc203_kat.oa2_fullbench.sympl_relations import relation_overrides

        native = SimpleNamespace(do_projection_2d=lambda *args: 'native projection',
                                 do_bipartition=lambda *args: 'native partition',
                                 symbolic_layout_prompting=lambda *args, **kwargs: 'native reader')
        original_options = {'A': 'behind', 'B': 'in front of'}
        row = dict(category='orientation_in_front_of', options=original_options)
        stages = relation_overrides(native, row)
        camera = {'camera': {}, 'dog': {'position': [1, 2, 3], 'orientation': np.array([2., 0., 0.])}}
        symbolic_colors = {'ref': 'yellow', 'white board': 'red'}
        for x, label, color in ((3, 'in front of', 'yellow'), (-1, 'behind', 'black')):
            camera['white board'] = {'position': [x, 2, 5]}
            u, v, meta, _, _, targets, valid = stages['do_projection_2d']({'camera': camera}, 'dog', 'front_behind')
            self.assertTrue(valid)
            self.assertEqual(targets, ['white board'])
            self.assertEqual(meta['signed_forward_distance'], x - 1)
            np.testing.assert_array_equal(camera['dog']['orientation'], [2, 0, 0])
            layout, _, _ = stages['do_bipartition'](u, v, [[255, 0, 0]], meta, 'front_behind', 'yellow')
            self.assertEqual(layout[0]['coords'], [(0, 0), (511, 255)])
            self.assertEqual(v[0] < 256, label == 'in front of')
            image = Image.new('RGB', (512, 512))
            def respond(messages):
                self.assertIs(messages[0]['content'][0]['image'], image)
                return f'The red dot is in the {color} area.'
            answer = stages['symbolic_layout_prompting'](SimpleNamespace(process_messages=respond), None,
                                                        'front_behind', '', image, symbolic_colors)
            self.assertEqual(answer, label)
        for response in ('Yellow or black', 'not yellow'):
            unreadable = SimpleNamespace(process_messages=lambda messages: response)
            self.assertEqual(stages['symbolic_layout_prompting'](
                unreadable, None, 'front_behind', '', image, symbolic_colors), 'fail')
        camera['white board'] = {'position': [1, 2, 3]}
        self.assertEqual(stages['do_projection_2d']({'camera': camera}, 'dog', 'front_behind'), 'native projection')
        self.assertEqual(stages['symbolic_layout_prompting'](None, None, 'front_behind', '', image, symbolic_colors), 'native reader')
        self.assertEqual(relation_overrides(native, dict(row, options={'A': 'yes', 'B': 'no'})), {})

    def test_actual_native_patch_sources_compile_for_both_pipelines(self):
        import ast,shutil,sys
        from sc203_kat.oa2_fullbench.patches import patch
        root=Path(__file__).resolve().parents[1]
        sys.path.insert(0,str(root/'profiles/apc_vis/sources'))
        for pipeline,prefix in [('apc_vis','apc'),('sympl','sympl')]:
            with self.subTest(pipeline=pipeline),tempfile.TemporaryDirectory() as d:
                repo=Path(d)/'repo';shutil.copytree(root/f'profiles/{pipeline}/overlay/repo',repo)
                for rel,text in [('orient_anything/paths.py','MODEL="facebook/dinov2-large"\n'),
                    ('orient_anything/vision_tower.py','value=1\n'),
                    ('GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py','text_encoder_type="bert-base-uncased"\n')]:
                    p=repo/prefix/'vision_modules/src'/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text)
                changes=patch(repo,Path(d)/'assets');self.assertTrue(changes)
                for p in (repo/prefix).rglob('*.py'):
                    compile(p.read_text(encoding='utf-8'),str(p),'exec')
                detection=(repo/prefix/'vision_modules/detection.py').read_text(encoding='utf-8')
                self.assertNotIn('detection_candidates_{category}',detection)
                device_calls={n.func.id for n in ast.walk(ast.parse(detection))
                              if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
                              and any(k.arg=='device' for k in n.keywords)}
                self.assertTrue({'load_model','predict'}.issubset(device_calls))


if __name__=='__main__':unittest.main()
