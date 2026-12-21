"""Tests for the modular training and experiment interfaces."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ml.classifier import config, data, inference, model, tracking, training
from ml import shirt_classifier


class ModularClassifierTests(unittest.TestCase):
    def test_original_entrypoint_reexports_shared_functions(self):
        self.assertIs(shirt_classifier.make_model, model.make_model)
        self.assertIs(shirt_classifier.train_classifier, training.train_classifier)
        self.assertIs(shirt_classifier.prepare_shirt_image, data.prepare_shirt_image)
        self.assertIs(shirt_classifier.ShirtClassifier, inference.ShirtClassifier)
        self.assertEqual(config.PROJECT_ROOT, Path(__file__).resolve().parents[1])

    def test_invalid_training_settings_are_rejected_before_importing_torch(self):
        with self.assertRaisesRegex(ValueError, "Learning rates"):
            training.train_classifier("data", "model.pt", learning_rate=0)
        with self.assertRaisesRegex(ValueError, "trainable_stage"):
            training.train_classifier("data", "model.pt", trainable_stage="invalid")

    def test_initial_checkpoint_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            checkpoint.touch()
            with self.assertRaisesRegex(ValueError, "different output path"):
                training.train_classifier(directory, checkpoint, initial_checkpoint=checkpoint)

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"),
        "PyTorch and TorchVision are not installed",
    )
    def test_fine_tune_unfreezes_only_layer4_and_head(self):
        net = model.make_model(7, pretrained=False, trainable_stage="layer4")
        trainable = [name for name, parameter in net.named_parameters() if parameter.requires_grad]
        self.assertTrue(any(name.startswith("layer4.") for name in trainable))
        self.assertTrue(all(name.startswith(("layer4.", "fc.")) for name in trainable))
        optimizer = model.make_optimizer(net, 0.001, 0.0001)
        self.assertEqual([group["lr"] for group in optimizer.param_groups], [0.001, 0.0001])
        optimized = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
        self.assertEqual(optimized, {id(p) for p in net.parameters() if p.requires_grad})

    def test_tracking_logs_epoch_metrics_and_keeps_unique_checkpoint(self):
        fake_mlflow = MagicMock()
        fake_mlflow.start_run.return_value.__enter__.return_value = SimpleNamespace(
            info=SimpleNamespace(run_id="example-run"),
        )
        entry = {
            "epoch": 1,
            "train": {"loss": 0.7, "accuracy": 0.5},
            "validation": {"loss": 0.5, "accuracy": 0.75},
        }

        def fake_training(data_dir, checkpoint, *args, **kwargs):
            self.assertEqual(kwargs["trainable_stage"], "layer4")
            self.assertEqual(kwargs["learning_rate"], 0.002)
            self.assertEqual(kwargs["backbone_learning_rate"], 0.0002)
            kwargs["on_epoch"](entry)
            checkpoint.parent.mkdir(parents=True)
            checkpoint.touch()
            checkpoint.with_suffix(".history.json").write_text(json.dumps([entry]), encoding="utf-8")
            return checkpoint

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.dict(sys.modules, {"mlflow": fake_mlflow}), patch.object(
                tracking, "train_classifier", side_effect=fake_training,
            ):
                checkpoint = tracking.run_experiment(
                    "fine-tuning", data_dir=root / "data", output_dir=root,
                    epochs=1, trainable_stage="layer4", learning_rate=0.002,
                    backbone_learning_rate=0.0002,
                )
            self.assertEqual(checkpoint, root / "example-run" / "shirt_classifier.pt")
            fake_mlflow.log_metrics.assert_any_call({
                "train_loss": 0.7, "train_accuracy": 0.5,
                "val_loss": 0.5, "val_accuracy": 0.75,
            }, step=1)
            fake_mlflow.log_metrics.assert_any_call({
                "best_val_accuracy": 0.75, "best_val_loss": 0.5, "best_epoch": 1,
            })
            self.assertEqual(fake_mlflow.log_artifact.call_count, 2)
            fake_mlflow.start_run.assert_called_once_with(run_name="fine-tuning")


if __name__ == "__main__":
    unittest.main()
