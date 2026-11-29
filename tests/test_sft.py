import tempfile
import random
import unittest
import json
from pathlib import Path
from PIL import Image
from pixelagi_data.sft import build_sft, decode_palette_rows, palette_rows, render_input, materialize_view, OccupancySampler
from pixelagi_data.bench import baseline_report, score_prediction, apply_tile, evaluate_predictions
from pixelagi_data.core import jsonl_read, normalize_transparency
from pixelagi_data.ingest import index_examples

ROOT=Path(__file__).resolve().parents[1]

class SFTTests(unittest.TestCase):
    def test_occupancy_sampler_avoids_blank_supervision(self):
        image=normalize_transparency(Image.open(ROOT/'examples/references/duelyst_boss_andromeda_idle_000.png'))
        sampler=OccupancySampler(image)
        rng=random.Random(123)
        for patch in (4,8,16):
            for _ in range(20):
                box=sampler.choose(patch,rng)
                self.assertIsNotNone(box)
                self.assertGreaterEqual(sampler.density(box[0],box[1],patch),max(2,int(.12*patch*patch)))

    def test_tile_lossless(self):
        image=normalize_transparency(Image.open(ROOT/'examples/references/duelyst_boss_andromeda_idle_000.png'))
        for box in ((30,30,46,46),(0,0,16,16),(35,45,51,61)):
            target=palette_rows(image,box)
            got=decode_palette_rows(target)
            self.assertEqual(got.tobytes(),image.crop(box).tobytes())
            self.assertEqual(got.size,(16,16))

    def test_streaming_and_oracle_bench(self):
        index_examples(ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            manifest=ROOT/'examples/manifest.jsonl'
            a=build_sft(ROOT,manifest,out/'train',per_image=9,split='train',shard_size=5)
            b=build_sft(ROOT,manifest,out/'val',per_image=8,split='val',shard_size=5)
            self.assertGreater(a['records'],10)
            self.assertEqual(a['records'],sum(len(jsonl_read(out/'train'/p)) for p in a['shards']))
            self.assertGreater(b['records'],2)
            train=[r for p in a['shards'] for r in jsonl_read(out/'train'/p)]
            val=[r for p in b['shards'] for r in jsonl_read(out/'val'/p)]
            self.assertTrue(set(r['unit_id'] for r in train).isdisjoint(set(r['unit_id'] for r in val)))
            self.assertEqual(len(train),len({r['id'] for r in train}))
            task=val[0]
            ref=normalize_transparency(Image.open(ROOT/task['source_image']))
            before=render_input(ROOT,task)
            self.assertNotEqual(ref.tobytes(),before.tobytes())
            score=score_prediction(ROOT,task,task['assistant'])
            self.assertEqual(score['patch_rgba_exact'],1)
            self.assertTrue(score['outside_unchanged'])
            output=materialize_view(ROOT,task,out/'input.png')
            self.assertTrue((out/'input.png').is_file())
            self.assertEqual(output['messages'][0]['content'][0]['type'],'image')
            report=baseline_report(ROOT,out/'val'/b['shards'][0])
            self.assertLess(report['no_op_patch_exact'],1)
            self.assertEqual(report['oracle_patch_exact'],1)

    def test_model_submission_missing_invalid_and_oracle(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            result=build_sft(ROOT,ROOT/'examples/manifest.jsonl',out,per_image=4,split='val')
            tasks=jsonl_read(out/'val-00000.jsonl')
            submissions=out/'predictions.jsonl'
            submissions.write_text('\n'.join([
                json.dumps({'id':tasks[0]['id'],'action':tasks[0]['assistant'],'output_tokens':43}),
                json.dumps({'id':tasks[1]['id'],'action':{'tool':'tile','x':-1,'y':0,'colors':[],'symbol_width':1,'rows':['0']}}),
            ])+'\n')
            report=evaluate_predictions(ROOT,out/'val-00000.jsonl',submissions)
            self.assertEqual(report['tasks'],4)
            self.assertEqual(report['valid'],1)
            self.assertEqual(report['invalid'],1)
            self.assertEqual(report['missing'],2)
            self.assertGreater(report['mean_patch_rgba_exact'],0)
            self.assertLessEqual(report['mean_patch_rgba_exact'],0.25)
            self.assertEqual(report['mean_reported_output_tokens'],43.0)

    def test_seed_determinism(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            p=ROOT/'examples/manifest.jsonl'
            build_sft(ROOT,p,out/'a',per_image=4,split='train')
            build_sft(ROOT,p,out/'b',per_image=4,split='train')
            self.assertEqual((out/'a/train-00000.jsonl').read_bytes(),(out/'b/train-00000.jsonl').read_bytes())

if __name__=='__main__':unittest.main()
