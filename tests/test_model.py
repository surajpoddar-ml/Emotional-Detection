from pathlib import Path
import tempfile
import unittest
import torch

from src.config import IMAGE_SIZE, NUM_CLASSES
from src.model.checkpoint import load_checkpoint, save_checkpoint
from src.model.cnn import EmotionCNN, count_parameters, summarize_model


class TestModel(unittest.TestCase):
    def test_forward_output_shape_and_params(self) -> None:
        model = EmotionCNN()
        x = torch.randn(4, 1, IMAGE_SIZE, IMAGE_SIZE)
        out = model(x)
        self.assertEqual(tuple(out.shape), (4, NUM_CLASSES))
        self.assertGreater(count_parameters(model), 100_000)

        summary = summarize_model(model)
        self.assertEqual(summary["output_shape"], (1, NUM_CLASSES))

    def test_checkpoint_round_trip(self) -> None:
        model = EmotionCNN()
        model.eval()
        sample = torch.randn(1, 1, IMAGE_SIZE, IMAGE_SIZE)
        with torch.no_grad():
            expected = model(sample)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "test_emotion.pt"
            save_checkpoint(model, output_path=ckpt_path, epoch=5, val_accuracy=0.61)
            restored, payload = load_checkpoint(ckpt_path)

            self.assertEqual(payload["epoch"], 5)
            self.assertAlmostEqual(payload["val_accuracy"], 0.61, places=4)
            with torch.no_grad():
                actual = restored(sample)
            self.assertTrue(torch.allclose(expected, actual, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
