"""Ji et al. (2026), equations 5–9, figures 1–3 and supplementary table S1."""
import torch
from torch import nn


class InteractionAttention(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.coupling = nn.Parameter(torch.eye(inputs))
        self.gate = nn.Linear(inputs, inputs)

    def forward(self, x):
        mixed = x @ self.coupling
        return torch.lerp(x.to(mixed.dtype), mixed, self.gate(x).sigmoid())


class ResidualBlock(nn.Module):
    def __init__(self, incoming, channels, stride, eca_kernel):
        super().__init__()
        self.path = nn.Sequential(
            nn.Conv1d(incoming, channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm1d(channels), nn.ReLU(),
            nn.Conv1d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm1d(channels))
        self.shortcut = (nn.Identity() if incoming == channels and stride == 1 else
                         nn.Sequential(nn.Conv1d(incoming, channels, 1, stride=stride, bias=False),
                                       nn.BatchNorm1d(channels)))
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.eca = nn.Conv1d(1, 1, eca_kernel, padding=eca_kernel//2, bias=False)

    def forward(self, x):
        residual = self.path(x)
        scale = self.eca(self.pool(residual).transpose(1, 2)).sigmoid().transpose(1, 2)
        return torch.relu(residual * scale + self.shortcut(x))


class PIAECAResNet(nn.Module):
    def __init__(self, inputs, classes):
        super().__init__()
        self.pia = InteractionAttention(inputs)
        self.stem = nn.Sequential(nn.Conv1d(1, 64, 7, stride=2, padding=3, bias=False),
                                  nn.BatchNorm1d(64), nn.ReLU(),
                                  nn.MaxPool1d(3, stride=2, padding=1))
        blocks = []
        incoming = 64
        # These odd nondecreasing widths jointly match the extra parameters
        # and MACs in Table 5 at the four resolution levels (16, 8, 4, 2).
        for level, (channels, width) in enumerate(zip((64,128,256,512),(3,5,5,7))):
            blocks += [ResidualBlock(incoming, channels, 1 if level == 0 else 2, width),
                       ResidualBlock(channels, channels, 1, width)]
            incoming = channels
        self.body = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(512, classes)
        # Section 2.2.1 specifies He initialization but does not select normal
        # vs. uniform or the fan convention. PIA's standalone coupling matrix
        # keeps the explicit identity initialization in equation (5).
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        hidden = self.body(self.stem(self.pia(x).unsqueeze(1)))
        return self.classifier(self.pool(hidden).flatten(1))
