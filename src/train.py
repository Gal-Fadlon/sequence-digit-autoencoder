"""Train the dual recurrent model on the official MNIST split."""

import argparse

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import DigitModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--width', type=int, choices=[1, 28], default=28)
    parser.add_argument('--epochs', type=int, default=10)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    train = datasets.MNIST('data', train=True, download=True, transform=transform)
    test = datasets.MNIST('data', train=False, download=True, transform=transform)
    model = DigitModel(args.width)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for epoch in range(args.epochs):
        model.train()
        for images, labels in DataLoader(train, batch_size=128, shuffle=True):
            optimizer.zero_grad()
            decoded, logits = model(images)
            loss = (F.mse_loss(decoded, images) + F.cross_entropy(logits, labels)) / 2
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
        model.eval()
        correct = 0
        squared_error = 0.0
        with torch.no_grad():
            for images, labels in DataLoader(test, batch_size=256):
                decoded, logits = model(images)
                correct += (logits.argmax(1) == labels).sum().item()
                squared_error += F.mse_loss(decoded, images, reduction='sum').item()
        print(f'Epoch {epoch + 1} | accuracy {correct/len(test):.2%} | pixel MSE {squared_error/(len(test)*784):.4f}')


if __name__ == '__main__':
    main()
