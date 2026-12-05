"""Train a small CIFAR-10 CNN across real machines on a LAN (cluster mode)."""
import argparse
import socket

import torch
from torch import nn
from torchvision import datasets, transforms

from trainmesh import Trainer


class CifarCNN(nn.Module):
    def __init__(self):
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

def cifar(train: bool):
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    return datasets.CIFAR10("./data", train=train, download=True, transform=tf)


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # no packets are sent
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def accuracy(model, dataset, batch_size=1000):
    model.eval()
    correct = 0
    with torch.no_grad():
        for x, y in torch.utils.data.DataLoader(dataset, batch_size=batch_size):
            correct += (model(x).argmax(1) == y).sum().item()
    return correct / len(dataset)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=29500)
    ap.add_argument("--token", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--strategy", choices=["ring", "ps"], default="ring")
    ap.add_argument("--epochs", type=int, default=1)
    args = ap.parse_args()

    train_ds = cifar(True)  # pre-download before fit to avoid concurrent-download races
    test_ds = cifar(False)

    ip = lan_ip()  # informational only
    print(f"Start {args.workers} worker(s); on each worker machine run:")
    print(f"  trainmesh join {ip}:{args.port} --token {args.token}")
    print("If this IP is wrong, run `ipconfig` and use your LAN adapter's IPv4 address.")

    trainer = Trainer(
        CifarCNN(), lambda: cifar(True), nn.CrossEntropyLoss(),
        lambda params: torch.optim.SGD(params, lr=0.02, momentum=0.9),
        strategy=args.strategy, epochs=args.epochs, global_batch_size=256,
    )
    model = trainer.fit(host=args.host, port=args.port, token=args.token,
                        min_workers=args.workers)
    print(f"Final test accuracy: {accuracy(model, test_ds):.4f}")


if __name__ == "__main__":
    main()
