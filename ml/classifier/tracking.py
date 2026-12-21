"""Optional MLflow tracking; core training has no MLflow dependency."""

import json
from pathlib import Path

from .config import ARCHITECTURE, DATA_DIR, LOCAL_IMAGES
from .training import train_classifier


def run_experiment(
    run_name, *, data_dir=DATA_DIR, output_dir=LOCAL_IMAGES / "models",
    epochs=15, batch_size=16, learning_rate=0.001,
    backbone_learning_rate=0.0001, trainable_stage="head",
    initial_checkpoint=None, seed=42, device="auto",
    tracking_uri="http://127.0.0.1:5000", experiment="Shirt Classification",
):
    """Train and log metrics live, retaining a separate checkpoint per run."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({
            "architecture": ARCHITECTURE, "epochs": epochs, "batch_size": batch_size,
            "learning_rate": learning_rate, "backbone_learning_rate": backbone_learning_rate,
            "trainable_stage": trainable_stage, "seed": seed, "requested_device": device,
            "initial_checkpoint": str(initial_checkpoint) if initial_checkpoint else "ImageNet",
        })
        checkpoint = Path(output_dir) / run.info.run_id / "shirt_classifier.pt"

        def log_epoch(entry):
            mlflow.log_metrics({
                "train_loss": entry["train"]["loss"],
                "train_accuracy": entry["train"]["accuracy"],
                "val_loss": entry["validation"]["loss"],
                "val_accuracy": entry["validation"]["accuracy"],
            }, step=entry["epoch"])

        train_classifier(
            data_dir, checkpoint, epochs, batch_size, device, seed,
            learning_rate=learning_rate, backbone_learning_rate=backbone_learning_rate,
            trainable_stage=trainable_stage, initial_checkpoint=initial_checkpoint,
            on_epoch=log_epoch,
        )
        history_path = checkpoint.with_suffix(".history.json")
        history = json.loads(history_path.read_text(encoding="utf-8"))
        best = max(history, key=lambda entry: (entry["validation"]["accuracy"], -entry["validation"]["loss"]))
        mlflow.log_metrics({
            "best_val_accuracy": best["validation"]["accuracy"],
            "best_val_loss": best["validation"]["loss"],
            "best_epoch": best["epoch"],
        })
        mlflow.log_artifact(str(checkpoint), artifact_path="model")
        mlflow.log_artifact(str(history_path), artifact_path="model")
        return checkpoint
