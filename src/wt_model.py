"""Small CNN: ~0.1M parameters. The trunk is shared by the classifier and the self-supervised pretext."""
import torch
import torch.nn as nn


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Trunk(nn.Module):
    def __init__(self):
        super().__init__()
        self.b1, self.b2, self.b3 = block(2, 16), block(16, 32), block(32, 64)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):            # (B,2,32,32) -> (B,64,8,8)
        x = self.pool(self.b1(x))
        x = self.pool(self.b2(x))
        return self.b3(x)


class Classifier(nn.Module):
    def __init__(self, n_classes=9):
        super().__init__()
        self.trunk = Trunk()
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(64, n_classes))

    def embed(self, x):
        return self.trunk(x).mean((2, 3))     # global average pool, 64-d

    def forward(self, x):
        return self.head(self.embed(x))


class MaskedReconstructor(nn.Module):
    """Self-supervised pretext: hide random 8x8 patches of the failing-die channel, reconstruct it."""
    def __init__(self):
        super().__init__()
        self.trunk = Trunk()
        self.dec = nn.Sequential(nn.Upsample(scale_factor=2), nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(inplace=True),
                                 nn.Upsample(scale_factor=2), nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(inplace=True),
                                 nn.Conv2d(16, 1, 1))

    def forward(self, x):
        return self.dec(self.trunk(x))
