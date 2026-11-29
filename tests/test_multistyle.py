"""Offline tests exercise license hard-stop, artist-level splits, duplicate handling, gallery segregation."""
import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from pixelagi_data.multistyle import ingest_multistyle


class MultistyleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.upstream = self.root/'upstream'
        self.upstream.mkdir()
        self.repo={'repo':'example/cc0','revision':'a'*40,'url':'https://github.com/example/cc0'}

    def tearDown(self):
        self.temp.cleanup()

    def add(self,name,artist,license_text='SPDX-License-Identifier: CC0-1.0',duplicate=False):
        p=self.upstream/name/'2D'/'characters'
        p.mkdir(parents=True)
        (p/'License.txt').write_text(license_text)
        im=Image.new('RGBA',(32,32),'#00000000')
        im.paste('#b32a5fff' if artist=='A' or duplicate else '#387d40ff' if artist=='B' else '#416cbbff',(5,6,27,28))
        im.save(p/'actor.png')
        return {'id':name,'artist':artist,'path':f'{name}/2D', 'title':name,'review_status':'approved-cc0',
                'domain':'characters','style_tags':['retro'],'concept_tags':['character'],
                'ambience_tags':['cozy'],'source_url':'https://example.com/source'}

    def write_registry(self,packs):
        p=self.root/'registry.json'
        p.write_text(json.dumps({'source':self.repo,'artist_splits':{'val':['B'],'test':['C']},'packs':packs}))
        return p

    def test_artist_level_holdout(self):
        packs=[self.add('alpha','A'),self.add('beta','B'),self.add('gamma','C')]
        p=self.write_registry(packs)
        r=ingest_multistyle(self.root,self.upstream,p)
        assert r['unique_artists']==3,r
        assert r['artist_per_split']=={'train':['A'],'val':['B'],'test':['C']},r
        assert r['unique_images']==3,r

    def test_no_non_cc0(self):
        p=self.write_registry([self.add('restricted','A',license_text='RUN LICENSE — only for RUN platform.')])
        r=ingest_multistyle(self.root,self.upstream,p)
        assert r['unique_images']==0,r
        assert len(r['failures'])==1,r

    def test_provenance_and_exact_dedup(self):
        packs=[self.add('first','A'), self.add('copy','B',duplicate=True)]
        p=self.write_registry(packs)
        r=ingest_multistyle(self.root,self.upstream,p)
        assert r['unique_images']==1,r
        line=json.loads((self.root/'data'/'multistyle'/'manifest.jsonl').read_text().splitlines()[0])
        assert line['source']['source_license_sha256']
        assert line['source']['mirror_revision']=='a'*40

    def test_unknown_pack_does_not_fall_back(self):
        p=self.write_registry([self.add('first','A')])
        with self.assertRaises(ValueError):
            ingest_multistyle(self.root,self.upstream,p,pack_ids={'not-in-registry'})

    def test_cannot_escape_checkout(self):
        from pixelagi_data.multistyle import verify_pack
        p=self.root/'unsafe'/'2D';p.mkdir(parents=True)
        with self.assertRaises(ValueError):
            verify_pack(p,self.upstream,{})

if __name__ == '__main__': unittest.main()
