"""Independent training loop with optional per-epoch callback."""

import json
from pathlib import Path

from .config import ARCHITECTURE, IMAGE_SIZE
from .data import build_loaders
from .model import TRAINABLE_STAGES, checkpoint_classes, make_model, make_optimizer, resolve_device


def run_epoch(model, loader, device, optimizer=None):
    """Train unfrozen parameters, or evaluate without updating them."""
    import torch
    from torch import nn

    training = optimizer is not None
    # Keep batch normalization running statistics fixed, even when fine-tuning.
    model.eval()
    model.fc.train(training)
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, targets)
            if training:
                loss.backward()
                optimizer.step()

        count = targets.size(0)
        total_loss += loss.item() * count
        correct += (logits.argmax(dim=1) == targets).sum().item()
        total += count

    if not total:
        raise ValueError("The dataset is empty")
    return {"loss": total_loss / total, "accuracy": correct / total}


def train_classifier(
    data_dir, checkpoint, epochs=15, batch_size=16, device="auto", seed=42,
    *, learning_rate=0.001, backbone_learning_rate=0.0001,
    trainable_stage="head", initial_checkpoint=None, on_epoch=None,
):
    """Train the classifier, retaining the best validation checkpoint."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    if learning_rate <= 0 or backbone_learning_rate <= 0:
        raise ValueError("Learning rates must be positive")
    if trainable_stage not in TRAINABLE_STAGES:
        raise ValueError(f"trainable_stage must be one of {TRAINABLE_STAGES}")
    data_dir, checkpoint = Path(data_dir), Path(checkpoint)
    if initial_checkpoint is not None:
        initial_checkpoint = Path(initial_checkpoint)
        if initial_checkpoint.resolve() == checkpoint.resolve():
            raise ValueError("Use a different output path for fine-tuning")
        if not initial_checkpoint.is_file():
            raise FileNotFoundError(initial_checkpoint)

    import torch

    device = resolve_device(device)
    torch.manual_seed(seed)
    train_loader, val_loader, classes = build_loaders(data_dir, batch_size, seed)
    model = make_model(
        len(classes), pretrained=initial_checkpoint is None, trainable_stage=trainable_stage
    )
    if initial_checkpoint is not None:
        saved = torch.load(initial_checkpoint, map_location="cpu", weights_only=True)
        if checkpoint_classes(saved) != classes:
            raise ValueError("Checkpoint class order must match the dataset")
        model.load_state_dict(saved["model_state_dict"])
    model.to(device)
    optimizer = make_optimizer(model, learning_rate, backbone_learning_rate)

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best_score = (-1.0, float("-inf"))
    history = []
    print(f"Training {ARCHITECTURE} on {device}. Shirt classes: {classes}", flush=True)
    for epoch in range(1, epochs + 1):
        train = run_epoch(model, train_loader, device, optimizer)
        val = run_epoch(model, val_loader, device)
        entry = {"epoch": epoch, "train": train, "validation": val}
        history.append(entry)
        print(
            f"Epoch {epoch}/{epochs} | train loss={train['loss']:.4f} "
            f"accuracy={train['accuracy']:.1%} | val loss={val['loss']:.4f} "
            f"accuracy={val['accuracy']:.1%}", flush=True,
        )
        score = (val["accuracy"], -val["loss"])
        if score > best_score:
            best_score = score
            torch.save({
                "architecture": ARCHITECTURE,
                "image_size": IMAGE_SIZE,
                "classes": classes,
                "model_state_dict": {
                    name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
                },
                "epoch": epoch,
                "validation_accuracy": val["accuracy"],
                "validation_loss": val["loss"],
            }, checkpoint)
        if on_epoch is not None:
            on_epoch(entry)

    history_path = checkpoint.with_suffix(".history.json")
    history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    print(f"Best validation accuracy: {best_score[0]:.1%}. Saved model: {checkpoint}", flush=True)
    return checkpoint
