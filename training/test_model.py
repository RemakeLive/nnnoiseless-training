"""Small CPU checks that require neither the external PCM files nor CUDA."""
from pathlib import Path
import tempfile
import unittest

import torch

from calibrate import calibrate
from paths import default_model
from model import Model, loss, predict


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1729)
        self.model = Model()

    def test_export_clips_rounds_and_roundtrips(self):
        with torch.no_grad():
            self.model.layers[0][0][0, :4] = torch.tensor([-1., .003, .005, 1.])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "check.rnn"
            self.model.export(path)
            loaded = Model(path)
            expected = torch.tensor([-128, 1, 1, 127]) / 256
            torch.testing.assert_close(loaded.layers[0][0][0, :4], expected)
            rows = torch.randn(60, 2, 65)
            torch.testing.assert_close(predict(self.model, rows, qat=True), predict(loaded, rows))

    def test_dynamic_shapes_activations_and_roundtrip(self):
        rows = torch.randn(51, 3, 65)
        for widths in [(9, 7, 11, 16), (32, 40, 80, 160)]:
            model = Model.fresh(widths, activations=(2, 0, 1, 0, 1, 0))
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "a.rnn"
                model.export(path)
                data = path.read_bytes()
                loaded = Model(path)
                self.assertEqual(loaded.descriptors, model.descriptors)
                self.assertEqual(loaded.state_sizes, widths[1:])
                torch.testing.assert_close(predict(loaded, rows), predict(model, rows, qat=True))
                loaded.export(path)
                self.assertEqual(path.read_bytes(), data)
                if widths[-1] > 127:
                    with self.assertRaises(ValueError):
                        loaded.export(path, legacy=True)

    def test_existing_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "copy.rnn"
            for source in [default_model(), *Path("training").glob("*.rnn")]:
                source = Path(source)
                model = Model(source)
                model.export(copy, legacy=source.name == "weights.rnn")
                self.assertEqual(copy.read_bytes(), source.read_bytes())

    def test_finalists_rebuild_from_quantized_checkpoints(self):
        inputs = Path("training/results/variants/precalibration")
        with tempfile.TemporaryDirectory() as tmp:
            for name, source, scale in [("small", "small48-1280.rnn", 1.3),
                                        ("large", "large160-2560.rnn", 1.15)]:
                rebuilt, = calibrate(Path(tmp) / name, [inputs / source], [scale])
                self.assertEqual(rebuilt.read_bytes(), Path(f"training/variant-{name}.rnn").read_bytes())

    def test_reject_invalid_models(self):
        for widths in [(0, 2, 3, 4), (2048, 2048, 4, 5), (8, 4, 2, 4097)]:
            with self.assertRaises(ValueError):
                Model.fresh(widths)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.rnn"
            self.model.export(path)
            data = path.read_bytes()
            for bad in [data[:10], data[:-1], data+b"x", data[:8]+b"\x01"+data[9:],
                        data[:9]+b"\x03"+data[10:], data[:10]+b"\x29"+data[11:]]:
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    Model(path)

    def test_silence_skips_state_and_loss(self):
        x = torch.randn(6, 2, 42)
        mask = torch.ones(6, 2, 1, dtype=torch.bool)
        mask[2] = False
        active = [0, 1, 3, 4, 5]
        with torch.no_grad():
            y, _ = self.model(x, mask)
            short, _ = self.model(x[active], mask[active])
            torch.testing.assert_close(short, y[active])
            self.assertEqual(y[2].abs().sum().item(), 0.)
            self.assertEqual(loss(y, -torch.ones_like(y)).item(), 0.)

    def test_all_parameters_receive_finite_gradients(self):
        x = torch.randn(20, 2, 42)
        pred, _ = self.model(x, torch.ones_like(x[..., :1], dtype=torch.bool), qat=True)
        self.assertEqual(pred.shape, (20, 2, 23))
        loss(pred, torch.rand_like(pred)).backward()
        for name, p in self.model.named_parameters():
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name)


if __name__ == "__main__":
    unittest.main()
