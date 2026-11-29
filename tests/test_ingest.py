"""Offline integration test: fake download bytes but real extraction path."""
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from pixelagi_data.core import jsonl_read
from pixelagi_data.ingest import build_duelyst

ROOT = Path(__file__).resolve().parents[1]

class IngestIntegrationTests(unittest.TestCase):
    def test_extracts_frames_and_checks_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            atlas = Image.new("RGBA", (210, 100))
            base = Image.open(ROOT / "examples" / "references" / "duelyst_boss_andromeda_idle_000.png")
            atlas.alpha_composite(base, (0, 0))
            other = base.copy()
            other.putpixel((50, 60), (255, 220, 180, 255))
            atlas.alpha_composite(other, (110, 0))
            buf = io.BytesIO()
            atlas.save(buf, "PNG")
            png = buf.getvalue()
            metadata = json.dumps({"width": 210, "height": 100, "frames": {
                "idle": [
                    {"frame_name": "test_idle_000.png", "x0": 0, "y0": 0, "x1": 100, "y1": 100, "width": 100, "height": 100},
                    {"frame_name": "test_idle_001.png", "x0": 110, "y0": 0, "x1": 210, "y1": 100, "width": 100, "height": 100}
                ]
            }}).encode()
            catalog = root / "catalog.json"
            catalog.write_text(json.dumps({
                "source": {"repo": "t73liu/open-duelyst-assets", "revision": "9fd0a16b611be8c9b991806ec5a6f602aa981823", "license_url": "https://github.com/open-duelyst/duelyst/blob/main/LICENSE", "canonical_repo": "https://github.com/open-duelyst/duelyst"},
                "units": [{"id": "test"}]
            }))
            def fake_fetch(url, cache, expected_git_sha=None):
                return metadata if url.endswith(".json") else png
            with patch("pixelagi_data.ingest.fetch", fake_fetch):
                report = build_duelyst(root, catalog, max_units=1, per_action=2, max_per_unit=2)
            self.assertEqual(report["failures"], [])
            self.assertEqual(report["frames_saved"], 2)
            manifest = jsonl_read(root / "data" / "manifest.jsonl")
            self.assertEqual(len(manifest), 2)
            self.assertEqual({it["unit_id"] for it in manifest}, {"test"})
            self.assertEqual(len({it["split"] for it in manifest}), 1)
            for it in manifest:
                loc = root / "data" / it["image"]
                self.assertTrue(loc.is_file())
                with Image.open(loc) as im:
                    self.assertEqual(im.size, (100, 100))
                self.assertEqual(it["source"]["license"], "CC0-1.0")
                self.assertEqual(it["stats"]["foreground_pixels"] >= 987, True)

if __name__ == "__main__": unittest.main()
