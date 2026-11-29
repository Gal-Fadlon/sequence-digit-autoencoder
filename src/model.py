"""Recurrent reconstruction and classification of handwritten digits."""

from torch import nn


class SequenceAutoencoder(nn.Module):
    def __init__(self, width, hidden_size):
        super().__init__()
        self.encoder = nn.LSTM(width, hidden_size, batch_first=True)
        self.decoder = nn.LSTM(hidden_size, width, batch_first=True)

    def forward(self, sequence):
        features, _ = self.encoder(sequence)
        reconstruction, _ = self.decoder(features)
        return reconstruction


class DigitModel(nn.Module):
    def __init__(self, width=28, hidden_size=8):
        super().__init__()
        self.width = width
        self.reconstruction = SequenceAutoencoder(width, hidden_size)
        self.recognition = SequenceAutoencoder(width, hidden_size)
        self.head = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 10))

    def forward(self, images):
        sequence = images.reshape(len(images), -1, self.width)
        logits = self.head(self.recognition(sequence)[:, -1])
        return self.reconstruction(sequence).reshape_as(images), logits
