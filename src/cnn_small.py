"""CNN kecil yang dilatih dari nol sebagai pembanding (input mel spectrogram yang sama).

Arsitektur: stem konvolusi stride 2, lalu 4 blok (conv-BN-ReLU x2 + max-pool),
global average pooling, dropout, dan lapisan linear. Sekitar 0,6 juta parameter.
"""
import torch.nn as nn


def conv_bn(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def block(cin, cout):
    return nn.Sequential(conv_bn(cin, cout), conv_bn(cout, cout), nn.MaxPool2d(2))


class SmallCNN(nn.Module):
    def __init__(self, num_classes=50, width=(32, 64, 128, 160)):
        super().__init__()
        layers, cin = [conv_bn(1, 24, stride=2)], 24
        for c in width:
            layers.append(block(cin, c))
            cin = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(cin, num_classes))

    def forward(self, x):
        return self.head(self.features(x)), None
