"""
MNIST Modeli (3 Katmanlı Tam Bağlı Sinir Ağı)
"""

import torch
import torch.nn as nn

class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)


class ReLU(nn.Module):
    def forward(self, x):
        return torch.maximum(x, torch.zeros_like(x))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            Flatten(),
            nn.Linear(784, 128),
            ReLU(),
            nn.Linear(128, 64),
            ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x):
        return self.layers(x)
