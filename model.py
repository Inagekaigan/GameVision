"""Model definitions and preprocessing."""
import torch
from torch import nn
from torchvision import models, transforms

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def preprocessing(size, training=False):
    operations = [transforms.Resize((size, size), antialias=True)]
    if training:
        operations.append(transforms.RandomAffine(0, translate=(0.04, 0.04), scale=(0.96, 1.04)))
    return transforms.Compose(operations + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def build_model(name, classes, pretrained=False):
    if name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, classes)
        return model
    if name != "cnn":
        raise ValueError(f"Unknown architecture: {name}")
    layers = []
    channels = 3
    for width in (32, 64, 128, 192):
        layers.extend([
            nn.Conv2d(channels, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        ])
        channels = width
    layers.extend([nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2),
                   nn.Linear(channels, classes)])
    return nn.Sequential(*layers)


def choose_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Check your NVIDIA driver and CUDA-enabled PyTorch build.")
    return torch.device(name)

