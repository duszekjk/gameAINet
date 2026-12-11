"""Regression smoke tests for the torch-only training data pipeline.

Run from repository root:
    python -m unittest discover -s training/tests -v
"""
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import Sessions, mse_loss, loss_fn


class TrainingPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name) / "recording"
        (root / "frames").mkdir(parents=True)
        frames = []
        for i in range(20):
            filename = f"frames/{i:04d}.png"
            Image.new("RGB", (40, 30), (i * 10, 40, 100)).save(root / filename)
            frames.append({"file": filename, "t": str(i * .2),
                           "held_keys": "13" if i % 2 else "",
                           "held_mouse_buttons": ""})
        events = [
            {"type": "key_down", "keycode": "13", "t": ".3", "autorepeat": "0"},
            {"type": "key_up", "keycode": "13", "t": ".5"},
            {"type": "mouse_move", "t": ".4", "normalized_raw_dx": ".2",
             "normalized_raw_dy": "-.1", "normalized_x": ".5",
             "normalized_y": ".5"},
        ]
        self.ds = Sessions([(root, events, frames)], ["PAD", "UNK", "k13"], "raw")

    def test_dataset_shapes_and_dtypes(self):
        row = self.ds[3]
        expected = [(3,224,224), (3,224,224), (3,112,112),
                    (3,112,112), (20,3,56,56), (80,), (3,), (2,),
                    (30,), (30,), (30,), (30,), (30,),
                    (30,3), (30,), (80,)]
        self.assertEqual([tuple(x.shape) for x in row], expected)
        self.assertTrue(all(torch.isfinite(x).all().item()
                            for x in row if x.is_floating_point()))
        self.assertEqual(row[8].dtype, torch.int64)
        self.assertEqual(row[9].dtype, torch.int64)

    def test_image_cache_uses_uint8_and_reuses_tensor(self):
        indices = list(range(len(self.ds)))
        self.ds.configure_training_cache(indices, .01)
        path = self.ds.items[0][0] / self.ds.items[0][2]["file"]
        a = self.ds.image_pyramid(path)
        b = self.ds.image_pyramid(path)
        self.assertIs(a, b)
        self.assertEqual(a[0].dtype, torch.uint8)
        self.assertGreater(self.ds.training_cache_bytes, 0)
        self.assertLessEqual(self.ds.training_cache_bytes, self.ds.training_cache_limit)

    def test_validation_cache_persists_after_lru_clear(self):
        self.ds.configure_validation_cache([3], .01)
        root, _, current, *_ = self.ds.items[3]
        path = root / current["file"]
        a = self.ds.image_pyramid(path)
        self.ds.clear_image_cache()
        self.assertIs(a, self.ds.image_pyramid(path))

    def test_future_grid(self):
        grid = self.ds.future_grid(1)
        self.assertIsNotNone(grid)
        self.assertEqual(tuple(grid.shape), (3,64,64))
        self.assertTrue(torch.isfinite(grid).all().item())
        self.assertGreaterEqual(grid.min().item(), 0)
        self.assertLessEqual(grid.max().item(), 1)

    def test_independent_action_loss_scaling(self):
        row = self.ds[3]
        vocab = 3
        k = torch.zeros(1,30,3+vocab+2,requires_grad=True)
        m = torch.zeros(1,30,4,requires_grad=True)
        batch = [x.unsqueeze(0) for x in row[:15]]
        for fn in (mse_loss, loss_fn):
            _, k1, m1, e1 = fn(k,m,batch,vocab,action_loss_scale=1,mouse_loss_scale=1)
            total, k100, m500, e2 = fn(k,m,batch,vocab,action_loss_scale=100,mouse_loss_scale=500)
            self.assertTrue(torch.allclose(k100,k1*100))
            self.assertTrue(torch.allclose(m500,m1*500))
            self.assertTrue(torch.allclose(e1,e2))
            self.assertTrue(torch.allclose(total,k100+m500+e2))
            total.backward(retain_graph=True)
        self.assertTrue(torch.isfinite(k.grad).all())
        self.assertTrue(torch.isfinite(m.grad).all())

    def test_losses_and_backward(self):
        row = self.ds[3]
        vocab = 3
        k = torch.zeros(1,30,3+vocab+2,requires_grad=True)
        m = torch.zeros(1,30,4,requires_grad=True)
        batch = [x.unsqueeze(0) for x in row[:15]]
        for fn in (mse_loss, loss_fn):
            loss, *_ = fn(k,m,batch,vocab)
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward(retain_graph=True)
        self.assertTrue(torch.isfinite(k.grad).all().item())
        self.assertTrue(torch.isfinite(m.grad).all().item())

    def test_cpu_float64_metric_accumulation(self):
        totals = torch.zeros(6,dtype=torch.float64)
        chunks = [torch.ones(6,dtype=torch.float32)]
        totals += torch.stack(chunks).sum(dim=0).detach().cpu().to(dtype=torch.float64)
        self.assertEqual(totals.tolist(), [1.] * 6)


if __name__ == "__main__":
    unittest.main()
