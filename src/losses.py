import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import lpips


class SobelLoss(nn.Module):
    """Edge loss: L1 between Sobel gradients."""
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
        k = torch.stack([kx, kx.t()]).unsqueeze(1)
        self.register_buffer("k", k.repeat(3, 1, 1, 1))

    def forward(self, sr, hr):
        g = lambda x: F.conv2d(x, self.k, padding=1, groups=3)
        return F.l1_loss(g(sr), g(hr))


def fft_loss(sr, hr):
    """Frequency loss: L1 between Fourier spectra."""
    fs = torch.view_as_real(torch.fft.rfft2(sr, norm="ortho"))
    fh = torch.view_as_real(torch.fft.rfft2(hr, norm="ortho"))
    return F.l1_loss(fs, fh)


class VGGLoss(nn.Module):
    """Perceptual loss: L1 between VGG16 features."""
    def __init__(self):
        super().__init__()
        w = torchvision.models.VGG16_Weights.DEFAULT
        self.vgg = torchvision.models.vgg16(weights=w).features[:16].eval()
        for p in self.vgg.parameters():
            p.requires_grad = False
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, sr, hr):
        n = lambda x: (x - self.mean) / self.std
        return F.l1_loss(self.vgg(n(sr)), self.vgg(n(hr)))


class MultiDomainLoss(nn.Module):
    """stage 1: L1 | stage 2: + VGG + Sobel + FFT | stage 3: + LPIPS."""
    def __init__(self, stage=1, weights=None):
        super().__init__()
        self.stage = stage
        self.w = {"l1": 1.0, "vgg": 0.05, "edge": 0.1, "fft": 0.05, "lpips": 0.1}
        if weights:
            self.w.update(weights)
        self.edge = SobelLoss()
        if stage >= 2:
            self.vgg = VGGLoss()
        if stage >= 3:
            self.lp = lpips.LPIPS(net="alex", verbose=False)
            for p in self.lp.parameters():
                p.requires_grad = False

    def forward(self, sr, hr):
        sr = sr.clamp(0, 1)
        loss = self.w["l1"] * F.l1_loss(sr, hr)
        if self.stage >= 2:
            loss = loss + self.w["vgg"] * self.vgg(sr, hr)
            loss = loss + self.w["edge"] * self.edge(sr, hr)
            loss = loss + self.w["fft"] * fft_loss(sr, hr)
        if self.stage >= 3:
            loss = loss + self.w["lpips"] * self.lp(sr * 2 - 1, hr * 2 - 1).mean()
        return loss