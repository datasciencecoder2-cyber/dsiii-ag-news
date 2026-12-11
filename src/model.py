"""MLP base: una capa oculta ReLU y cuatro logits."""
from torch import nn


class NewsClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(),
                                     nn.Linear(hidden_dim, 4))

    def forward(self, x):
        return self.network(x)
