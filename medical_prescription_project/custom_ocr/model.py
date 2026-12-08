import torch
from torch import nn
from itertools import groupby


class ChannelAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(width, width//8, 1),
                                  nn.ReLU(), nn.Conv2d(width//8, width, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.gate(x)


class PrescriptionCRNN(nn.Module):
    def __init__(self, alphabet, attention=False):
        super().__init__()
        self.alphabet = alphabet
        layers = []
        channels = 1
        for i, width in enumerate([32, 64, 96, 96, 128, 128, 192]):
            layers.extend([nn.Conv2d(channels, width, 3, padding=1, bias=False),
                           nn.BatchNorm2d(width), nn.ReLU()])
            if i in (0, 1, 3, 5, 6):
                layers.append(nn.MaxPool2d((2, 2 if i < 4 else 1)))
            channels = width
            if attention and i in (3, 5, 6):
                layers.append(ChannelAttention(width))
        self.features = nn.Sequential(*layers)
        self.sequence = nn.LSTM(192, 256, num_layers=2, bidirectional=True, dropout=0.3)
        self.classifier = nn.Linear(512, len(alphabet) + 1)

    def forward(self, images):
        features = self.features(images).squeeze(2).permute(2, 0, 1)
        sequence, _ = self.sequence(features)
        return self.classifier(sequence).log_softmax(2)

    def decode(self, logits):
        paths = logits.argmax(2).T.tolist()
        return [''.join(self.alphabet[k-1] for k, _ in groupby(path) if k) for path in paths]


def load(path, device='cpu'):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = PrescriptionCRNN(checkpoint['alphabet'], checkpoint.get('attention', False))
    model.load_state_dict(checkpoint['weights'])
    return model.to(device).eval()
