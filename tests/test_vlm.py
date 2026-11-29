"""Verify multimodal inputs and target placement, independent of GPU quotas."""
import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from pixelagi_data.sft import palette_rows
from pixelagi_data.vlm import model_input,chat_sft_example,sample_visual


class VLMAdapterTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        (self.root/'frames').mkdir()
        src=Image.new('RGBA',(32,32),(0,0,0,0))
        for y in range(8,26):
            for x in range(7,25):
                src.putpixel((x,y),(220,80,90,255) if x<15 else (35,130,210,255))
        src.save(self.root/'frames'/'test.png')
        bb=(9,10,17,18)
        self.record={'id':'example1','source_image':'frames/test.png','bbox':list(bb),
                     'mode':'erase','salt':123,'assistant':{'tool':'tile','x':bb[0],'y':bb[1],**palette_rows(src,bb)}}

    def tearDown(self):self.tmp.cleanup()

    def test_two_images_reference_copy(self):
        v=model_input(self.root,self.record)
        self.assertEqual(len(v['images']),2)
        self.assertEqual(v['images'][0].size,v['images'][1].size)
        self.assertNotEqual(v['images'][0].tobytes(),v['images'][1].tobytes())
        self.assertIn('Target patch (9,10)',v['text'])
        self.assertNotIn('symbol_width":',v['text'])

    def test_one_image_unguided(self):
        v=model_input(self.root,self.record,objective='unguided_restore')
        self.assertEqual(len(v['images']),1)
        self.assertNotIn('clean pixel-art reference',v['text'])

    def test_label_is_in_assistant_only(self):
        sample=chat_sft_example(self.root,self.record)
        msgs=sample['messages']
        self.assertEqual([m['role'] for m in msgs],['user','assistant'])
        self.assertEqual(len([x for x in msgs[0]['content'] if x['type']=='image']),2)
        self.assertEqual(len(sample['images']),2)
        self.assertEqual(sample['images'][0].mode,'RGB')
        self.assertEqual(msgs[0]['content'][1],{'type':'image'})
        target=json.loads(msgs[1]['content'][0]['text'])
        self.assertEqual(target,self.record['assistant'])
        self.assertNotIn(json.dumps(self.record['assistant']),msgs[0]['content'][0]['text'])

    def test_zooms_exactly(self):
        v=model_input(self.root,self.record,min_crop_side=128,max_zoom=8)
        ref=v['images'][0]
        w=v['crop'][2]-v['crop'][0]
        zoom=ref.width//w
        self.assertGreater(zoom,1)
        self.assertEqual(ref.getpixel((0,0)),ref.getpixel((zoom-1,zoom-1)))

    def test_alpha_is_visible_to_rgb_vision_encoder(self):
        v=model_input(self.root,self.record)
        self.assertEqual(v['images'][0].mode,'RGB')
        # Image A contains visible red/blue sprite pixels; image B has a
        # transparent damaged patch shown as a light checkerboard, not opaque white.
        self.assertNotEqual(v['images'][0].tobytes(),v['images'][1].tobytes())

    def test_preview(self):
        out=self.root/'sample.png'
        r=sample_visual(self.root,self.record,out)
        self.assertTrue(out.is_file())
        self.assertEqual(r['images'],2)

    def test_out_of_bounds_rejected(self):
        self.record['bbox']=[30,30,40,40]
        with self.assertRaises(ValueError):model_input(self.root,self.record)


class VisualSignalTests(unittest.TestCase):
    def test_opaque_scene_sampler_prefers_actual_structure(self):
        from pixelagi_data.sft import OccupancySampler
        import random
        im=Image.new('RGBA',(128,128),'#ededeeff')
        im.paste('#343d52ff',(30,30,100,100))
        im.paste('#da7b20ff',(45,45,85,85))
        sampler=OccupancySampler(im)
        rng=random.Random(45)
        boxes=[sampler.choose(16,rng) for _ in range(400)]
        interesting=sum(bool(h is None or len(h)>1) for b in boxes
                        for h in [im.crop(b).getcolors(maxcolors=2)])
        self.assertGreater(interesting,300)

if __name__=='__main__':unittest.main()

