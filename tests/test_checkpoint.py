"""The streaming writer must produce the file safetensors itself would."""

import sys
import tempfile
import unittest
from pathlib import Path

try:
    import torch
    from safetensors.torch import save_file
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(torch is None or sys.platform != "linux", "Requires Linux and PyTorch")
class CheckpointTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(ROOT / "finetune"))
        self.addCleanup(sys.path.remove, str(ROOT / "finetune"))
        from checkpoint import save_stream

        self.save = save_stream
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        rng = torch.Generator().manual_seed(7)
        self.tensors = {
            "master.b": torch.randn(3000, 700, generator=rng),
            "master.가중치": torch.randn(5, 3, generator=rng),
            "step.b": torch.tensor(3.0),
            "a": torch.randn(33, 17, generator=rng).bfloat16(),
            "transposed": torch.randn(33, 17, generator=rng).bfloat16().t(),
            "rng": torch.randint(0, 255, (13,), dtype=torch.uint8, generator=rng),
            "nan": torch.tensor([float("nan"), -0.0]),
        }
        self.specs = [(k, t.dtype, t.shape) for k, t in self.tensors.items()]
        self.meta = {"config": '{"x": "é"}'}

    def test_same_bytes(self):
        # One metadata key: safetensors does not fix the order of several.
        self.save(self.root / "a.safetensors", self.specs, self.tensors.items(), self.meta)
        plain = {k: t.contiguous() for k, t in self.tensors.items()}
        save_file(plain, self.root / "b.safetensors", metadata=self.meta)
        self.assertEqual(
            (self.root / "a.safetensors").read_bytes(), (self.root / "b.safetensors").read_bytes()
        )
        with self.assertRaises(FileExistsError):
            self.save(self.root / "a.safetensors", self.specs, self.tensors.items(), self.meta)

    def test_incomplete(self):
        path = self.root / "c.safetensors"
        items = list(self.tensors.items())
        for bad in (items[:-1], items + items[:1], [("a", torch.zeros(2))]):
            with self.assertRaises(ValueError):
                self.save(path, self.specs, bad, self.meta)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
