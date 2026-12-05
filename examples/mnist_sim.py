"""Train an MNIST MLP on N local worker processes (sim mode, no network setup)."""
import argparse

import torch
from torch import nn
from torchvision import datasets, transforms

from trainmesh import Trainer


class MnistMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(784, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


def _tf():
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])


def mnist(train: bool):
    return datasets.MNIST("./data", train=train, download=True, transform=_tf())


def accuracy(model, dataset, batch_size=1000):
    model.eval()
    correct = 0
    with torch.no_grad():
        for x, y in torch.utils.data.DataLoader(dataset, batch_size=batch_size):
            correct += (model(x).argmax(1) == y).sum().item()
    return correct / len(dataset)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--strategy", choices=["ring", "ps"], default="ring")
    ap.add_argument("--epochs", type=int, default=1)
    args = ap.parse_args()

    train_ds = mnist(True)  # pre-download before fit to avoid concurrent-download races
    test_ds = mnist(False)

    trainer = Trainer(
        MnistMLP(), lambda: mnist(True), nn.CrossEntropyLoss(),
        lambda params: torch.optim.SGD(params, lr=0.05, momentum=0.9),
        strategy=args.strategy, epochs=args.epochs, global_batch_size=256,
    )
    model = trainer.fit(local_workers=args.workers)
    print(f"Final test accuracy: {accuracy(model, test_ds):.4f}")


if __name__ == "__main__":
    main()
