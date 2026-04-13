from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int = 1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)

    def forward(self, x):
        x = F.pad(x, (self.pad, 0))
        return self.conv(x)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.conv1 = CausalConv1d(channels, channels, kernel_size, dilation)
        self.conv2 = CausalConv1d(channels, channels, kernel_size, dilation)
        self.norm1 = nn.BatchNorm1d(channels)
        self.norm2 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        z = self.drop(F.relu(self.norm1(self.conv1(x))))
        z = self.drop(F.relu(self.norm2(self.conv2(z))))
        return x + z


class StageTCN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, kernel_size: int, dropout: float, n_layers: int):
        super().__init__()
        self.input_proj = nn.Conv1d(in_dim, hidden_dim, kernel_size=1)
        self.blocks = nn.ModuleList(
            [ResidualBlock(hidden_dim, kernel_size, 2 ** i, dropout) for i in range(n_layers)]
        )
        self.output_proj = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1)

    def forward(self, x):
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h)
        return self.output_proj(h)


class HMTCN(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        num_classes: int,
        handedness_dim: int = 8,
        hidden_dim: int = 128,
        kernel_size: int = 3,
        n_stages: int = 3,
        n_layers_per_stage: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.handedness_emb = nn.Embedding(2, handedness_dim)
        in_dim = feature_dim + handedness_dim
        self.stage0 = StageTCN(in_dim, hidden_dim, kernel_size, dropout, n_layers_per_stage)
        self.stages = nn.ModuleList(
            [StageTCN(hidden_dim + in_dim, hidden_dim, kernel_size, dropout, n_layers_per_stage) for _ in range(n_stages - 1)]
        )
        self.classifier = nn.ModuleList([nn.Conv1d(hidden_dim, num_classes, kernel_size=1) for _ in range(n_stages)])

    def forward(self, x, handedness):
        # x: [B, T, F], handedness: [B]
        b, t, _ = x.shape
        h = self.handedness_emb(handedness).unsqueeze(1).expand(b, t, -1)
        base = torch.cat([x, h], dim=-1).transpose(1, 2)

        features = []
        logits = []

        z = self.stage0(base)
        features.append(z)
        logits.append(self.classifier[0](z).transpose(1, 2))

        for i, stage in enumerate(self.stages, start=1):
            z = stage(torch.cat([features[-1], base], dim=1))
            features.append(z)
            logits.append(self.classifier[i](z).transpose(1, 2))
        return logits
