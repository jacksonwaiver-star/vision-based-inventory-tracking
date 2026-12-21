"""ResNet construction, trainable layers, device selection and checkpoint metadata."""

from .config import ARCHITECTURE, IMAGE_SIZE


TRAINABLE_STAGES = ("head", "layer4")


def make_model(num_classes, pretrained=True, trainable_stage="head"):
    """Use pretrained ResNet-18 with a new classification head."""
    if num_classes < 2:
        raise ValueError("At least two shirt classes are required")
    if trainable_stage not in TRAINABLE_STAGES:
        raise ValueError(f"trainable_stage must be one of {TRAINABLE_STAGES}")

    from torch import nn
    from torchvision.models import ResNet18_Weights, resnet18

    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    if trainable_stage == "layer4":
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True
    return model


def make_optimizer(model, learning_rate=0.001, backbone_learning_rate=0.0001):
    """Use separate learning rates for new head and any unfrozen backbone."""
    if learning_rate <= 0 or backbone_learning_rate <= 0:
        raise ValueError("Learning rates must be positive")
    import torch

    groups = [{"params": model.fc.parameters(), "lr": learning_rate}]
    backbone = [
        parameter for name, parameter in model.named_parameters()
        if not name.startswith("fc.") and parameter.requires_grad
    ]
    if backbone:
        groups.append({"params": backbone, "lr": backbone_learning_rate})
    return torch.optim.AdamW(groups)


def resolve_device(requested):
    import torch

    device = "cuda" if requested == "auto" and torch.cuda.is_available() else requested
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install a CUDA-enabled PyTorch build or use --device cpu.")
    return torch.device(device)


def checkpoint_classes(checkpoint):
    """Verify model metadata and preserve the class order used in training."""
    if checkpoint.get("architecture") != ARCHITECTURE or checkpoint.get("image_size") != IMAGE_SIZE:
        raise ValueError("Checkpoint architecture or input size does not match this classifier")
    classes = checkpoint.get("classes")
    if (
        not isinstance(classes, list)
        or len(classes) < 2
        or not all(isinstance(name, str) and name for name in classes)
        or len(set(classes)) != len(classes)
    ):
        raise ValueError("Checkpoint contains invalid shirt classes")
    return classes
