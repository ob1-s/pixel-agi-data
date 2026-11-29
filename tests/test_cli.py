"""Regression tests for connected GitHub Actions dataset-builder options."""
from pathlib import Path
import unittest
from unittest.mock import patch
from pixelagi_data.cli import main

ROOT=Path(__file__).resolve().parents[1]

class CLITests(unittest.TestCase):
    def test_expanded_catalog_passed_to_ingester(self):
        with patch('pixelagi_data.cli.build_duelyst',return_value={'frames_saved':0}) as fn:
            main(['--root',str(ROOT),'ingest-duelyst','--catalog','registry/duelyst_catalog_v1.json','--max-units','128'])
            args,kwargs=fn.call_args
            self.assertEqual(args[1],ROOT/'registry/duelyst_catalog_v1.json')
            self.assertEqual(kwargs['max_units'],128)

    def test_default_catalog_stays_curated(self):
        with patch('pixelagi_data.cli.build_duelyst',return_value={'frames_saved':0}) as fn:
            main(['--root',str(ROOT),'ingest-duelyst'])
            args,kwargs=fn.call_args
            self.assertEqual(args[1],ROOT/'registry/duelyst_seed_v0.json')

if __name__=='__main__':unittest.main()
