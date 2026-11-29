"""Offline Git LFS object-plan test; no remote traffic or actual LFS needed."""
from pathlib import Path
import tempfile
import unittest
import subprocess
from scripts_select_lfs import choose


class LFSBudgetTests(unittest.TestCase):
    def test_select_pinned_objects_with_pack_and_byte_caps(self):
        with tempfile.TemporaryDirectory() as d:
            repo=Path(d)
            subprocess.run(['git','init','-q',str(repo)],check=True)
            for pack in ['foo-pack','bar-pack']:
                for idx in range(6):
                    p=repo/pack/'2D'/'characters'/f'hero-{idx:02}.png'
                    p.parent.mkdir(parents=True,exist_ok=True)
                    p.write_text('version https://git-lfs.github.com/spec/v1\n'
                                 'oid sha256:'+('0'*64)+'\nsize 100\n')
                p=repo/pack/'2D'/'characters'/'preview.png';p.write_text('version https://git-lfs.github.com/spec/v1\nsize 100\n')
            subprocess.run(['git','-C',str(repo),'add','.'],check=True)
            chosen=choose(repo,['foo-pack'],per_pack=3,bytes_per_pack=240)
            self.assertEqual(len(chosen),2)
            self.assertTrue(all(x.startswith('foo-pack/') and not x.endswith('preview.png') for x in chosen))
