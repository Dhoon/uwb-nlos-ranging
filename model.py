"""Per-measurement network: CIR window + scalar features -> NLOS logit, range error, log variance of the error."""
import torch
import torch.nn as nn


class UWBNet(nn.Module):
    """use_cir=False: scalar-feature MLP only (ablation)."""

    def __init__(self, n_scalar, use_cir=True, in_ch=3):
        super().__init__()
        self.use_cir = use_cir
        if use_cir:
            self.conv = nn.Sequential(
                nn.Conv1d(in_ch, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
                nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(64, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU())
            n_cir = 128                                     # avg + max pooling of 64 channels
        else:
            n_cir = 0
        self.scalar = nn.Sequential(nn.Linear(n_scalar, 64), nn.ReLU())
        self.trunk = nn.Sequential(nn.Linear(n_cir + 64, 128), nn.ReLU(), nn.Dropout(0.1),
                                   nn.Linear(128, 64), nn.ReLU())
        self.head = nn.Linear(64, 3)                        # NLOS logit, range error (m), log variance (m^2)

    def forward(self, cir, sc):
        f = [self.scalar(sc)]
        if self.use_cir:
            h = self.conv(cir)
            f = [h.mean(2), h.amax(2)] + f
        o = self.head(self.trunk(torch.cat(f, 1)))
        return o[:, 0], o[:, 1], o[:, 2].clamp(-9.0, 4.0)
