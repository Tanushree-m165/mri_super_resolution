import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    def __init__(self, nf, r=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(nf, nf // r, 1), nn.ReLU(inplace=True),
            nn.Conv2d(nf // r, nf, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.net(x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, nf):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(nf, nf, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(nf, nf, 3, padding=1),
            ChannelAttention(nf),
        )

    def forward(self, x):
        return x + self.body(x)


class ProposedSR(nn.Module):
    """Head - Body - Tail. scale=2 or 4 (4 = two PixelShuffle x2 steps)."""

    def __init__(self, scale=4, nf=64, n_blocks=8):
        super().__init__()
        self.scale = scale
        self.head = nn.Conv2d(3, nf, 3, padding=1)
        self.body = nn.Sequential(*[ResidualAttentionBlock(nf) for _ in range(n_blocks)],
                                  nn.Conv2d(nf, nf, 3, padding=1))
        ups = []
        for _ in range(scale // 2):  # 2 -> 1 step, 4 -> 2 steps
            ups += [nn.Conv2d(nf, nf * 4, 3, padding=1), nn.PixelShuffle(2)]
        self.up = nn.Sequential(*ups)
        self.out = nn.Conv2d(nf, 3, 3, padding=1)

    def forward(self, x):
        feat = self.head(x)
        feat = feat + self.body(feat)
        out = self.out(self.up(feat))
        base = F.interpolate(x, scale_factor=self.scale, mode="bicubic", align_corners=False)
        return out + base