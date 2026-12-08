
import torch
import torch.nn as nn
import torch.nn.functional as F


class SobelLoss(nn.Module):
    """Measures differences in image edges."""

    def __init__(self):
        super().__init__()

        kx = torch.tensor([
            [-1., 0., 1.],
            [-2., 0., 2.],
            [-1., 0., 1.]
        ])

        ky = kx.t()
        kernel = torch.stack([kx, ky]).unsqueeze(1)

        self.register_buffer(
            "kernel",
            kernel.repeat(3, 1, 1, 1)
        )

    def forward(self, sr, hr):
        sr_edges = F.conv2d(
            sr, self.kernel, padding=1, groups=3
        )

        hr_edges = F.conv2d(
            hr, self.kernel, padding=1, groups=3
        )

        return F.l1_loss(sr_edges, hr_edges)


def fft_loss(sr, hr):
    """Measures differences in frequency information."""

    sr_fft = torch.fft.rfft2(sr, norm="ortho")
    hr_fft = torch.fft.rfft2(hr, norm="ortho")

    return F.l1_loss(
        torch.abs(sr_fft),
        torch.abs(hr_fft)
    )


class MRILoss(nn.Module):
    """MRI reconstruction loss using L1, edge and frequency losses."""

    def __init__(self):
        super().__init__()

        self.edge = SobelLoss()

        self.weights = {
            "l1": 1.0,
            "edge": 0.05,
            "fft": 0.02
        }

    def forward(self, sr, hr):
        sr = sr.clamp(0, 1)

        loss_l1 = F.l1_loss(sr, hr)
        loss_edge = self.edge(sr, hr)
        loss_fft = fft_loss(sr, hr)

        total_loss = (
            self.weights["l1"] * loss_l1
            + self.weights["edge"] * loss_edge
            + self.weights["fft"] * loss_fft
        )

        return total_loss
