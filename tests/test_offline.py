import hashlib
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from pixelagi_data.core import foreground_metrics, jsonl_read, split_group, stats
from pixelagi_data.curriculum import corrupt, make_tasks
from pixelagi_data.ingest import choose_frames, index_examples, raw_url
from pixelagi_data.preview import contact_sheet

ROOT = Path(__file__).resolve().parents[1]

class DatasetTests(unittest.TestCase):
    def test_real_source_samples(self):
        report = index_examples(ROOT)
        self.assertEqual(report["samples"], 5)
        items = jsonl_read(ROOT / "examples" / "manifest.jsonl")
        self.assertEqual(len(items), 5)
        self.assertTrue(all(item["source"]["license"] == "CC0-1.0" for item in items))
        self.assertTrue(all(item["stats"]["foreground_pixels"] > 50 for item in items))
        self.assertEqual(items[0]["stats"]["foreground_pixels"], 987)
        self.assertEqual(items[0]["stats"]["colors_rgba"], 17)  # Opaque source colors; transparent ignored.

    def test_blank_baseline(self):
        ref = Image.open(ROOT / "examples" / "references" / "duelyst_boss_andromeda_idle_000.png")
        blank = Image.new("RGBA", ref.size)
        metric = foreground_metrics(ref, blank)
        self.assertEqual(metric["foreground_exact"], 0)
        self.assertEqual(metric["alpha_iou"], 0)
        self.assertEqual(metric["foreground_pixels"], 987)

    def test_true_identical(self):
        ref = Image.open(ROOT / "examples" / "references" / "duelyst_boss_andromeda_idle_000.png")
        metric = foreground_metrics(ref, ref)
        self.assertEqual(metric["foreground_exact"], 1.)
        self.assertEqual(metric["alpha_iou"], 1.)

    def test_grouped_split(self):
        self.assertEqual(split_group("boss_andromeda"), split_group("boss_andromeda"))
        self.assertIn(split_group("boss_andromeda"), ("train", "val", "test"))

    def test_repair_does_damage(self):
        ref = Image.open(ROOT / "examples" / "references" / "duelyst_boss_andromeda_idle_000.png")
        for typ in ("erase_patch", "shift_color_patch", "pixel_drop_patch"):
            bad, region = corrupt(ref, "example/" + typ, typ, 8)
            self.assertNotEqual(bad.tobytes(), ref.tobytes())
            self.assertEqual(region[2] - region[0], 8)
            self.assertEqual(bad.tobytes(), corrupt(ref, "example/" + typ, typ, 8)[0].tobytes())

    def test_action_sampling(self):
        fr = {"idle": [{"id": i} for i in range(10)], "attack": [{"id": i} for i in range(4)]}
        selected = choose_frames(fr, per_action=2, max_total=4)
        self.assertEqual(len(selected), 4)
        self.assertEqual(set(a for a, _ in selected), {"idle", "attack"})
        self.assertEqual([v["id"] for a, v in selected if a == "idle"], [0, 9])

    def test_pinned_urls_only(self):
        self.assertIn("9fd0a16", raw_url("t73liu/open-duelyst-assets", "9fd0a16b611be8c9b991806ec5a6f602aa981823", "assets/units/boss_andromeda.png"))
        with self.assertRaises(ValueError): raw_url("t73liu/open-duelyst-assets", "main", "bad.png")
        with self.assertRaises(ValueError): raw_url("unknown/repo", "9fd0a16b611be8c9b991806ec5a6f602aa981823", "bad.png")

    def test_task_manifest_and_contact_sheet(self):
        index_examples(ROOT)
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            target = Path(tmp)
            result = make_tasks(ROOT, ROOT / "examples" / "manifest.jsonl", target, 3)
            self.assertEqual(result["tasks"], 20)
            all_tasks = jsonl_read(target / "tasks.jsonl")
            self.assertEqual(len(all_tasks), 20)
            splits = {}
            for t in all_tasks:
                splits.setdefault(t["unit_id"], set()).add(t["split"])
            self.assertTrue(all(len(v) == 1 for v in splits.values()))
            contact_sheet(ROOT, ROOT / "examples" / "manifest.jsonl", target / "contact.png")
            self.assertTrue((target / "contact.png").exists())

if __name__ == "__main__":
    unittest.main()
