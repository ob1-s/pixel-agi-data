"""The prototype must not start a GPU training run by accident."""
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

class GPUTrainingGateTests(unittest.TestCase):
    def test_training_is_denied_without_explicit_unvalidated_ack(self):
        process = subprocess.run([sys.executable, str(ROOT / "scripts/train_qwen_vlm.py"), "--train"], cwd=ROOT, text=True, capture_output=True)
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("UNVALIDATED", process.stderr)
        self.assertIn("--allow-unvalidated-smoke", process.stderr)

if __name__ == "__main__":
    unittest.main()
