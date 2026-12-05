"""Models and dataset factories for benchmarks."""
from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset


class MnistMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(784, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


class CifarCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.fc = nn.Linear(128, 10)

    def forward(self, x):
        return self.fc(self.features(x))


SYNTHETIC_IN = 256


class SyntheticMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(SYNTHETIC_IN, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 10),
        )

    def forward(self, x):
        return self.net(x)


def synthetic_dataset(n: int = 4096, seed: int = 0) -> TensorDataset:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, SYNTHETIC_IN, generator=g)
    y = torch.randint(0, 10, (n,), generator=g)
    return TensorDataset(x, y)


def mnist_train() -> Dataset:
    from torchvision import datasets, transforms
    return datasets.MNIST("./data", train=True, download=True, transform=_tf((0.1307,), (0.3081,)))


def mnist_test() -> Dataset:
    from torchvision import datasets, transforms
    return datasets.MNIST("./data", train=False, download=True, transform=_tf((0.1307,), (0.3081,)))


def cifar_train() -> Dataset:
    from torchvision import datasets
    return datasets.CIFAR10("./data", train=True, download=True, transform=_tf(_CIFAR_MEAN, _CIFAR_STD))


def cifar_test() -> Dataset:
    from torchvision import datasets
    return datasets.CIFAR10("./data", train=False, download=True, transform=_tf(_CIFAR_MEAN, _CIFAR_STD))


_CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
_CIFAR_STD = (0.2470, 0.2435, 0.2616)


def _tf(mean, std):
    from torchvision import transforms
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])


def evaluate(model: nn.Module, dataset: Dataset, batch_size: int = 1000) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in DataLoader(dataset, batch_size=batch_size):
            correct += (model(x).argmax(dim=1) == y).sum().item()
            total += y.numel()
    return correct / total if total else 0.0
