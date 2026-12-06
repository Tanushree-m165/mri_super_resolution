import csv
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import lpips
from torch.utils.data import DataLoader
from skimage.metrics import structural_similarity

from src.dataset import MRIDataset
from src.models.proposed import ProposedSR

torch.manual_seed(42)
lp = lpips.LPIPS(net="alex", verbose=False)


def load(stage, scale):
    m = ProposedSR(scale=scale)
    m.load_state_dict(torch.load(f"checkpoints/stage{stage}_best.pth", map_location="cpu"))
    return m.eval()


def bicubic(scale):
    return lambda x: F.interpolate(x, scale_factor=scale, mode="bicubic", align_corners=False)


def evaluate(fn, scale):
    ds = MRIDataset("data/valid", train=False, scale=scale, start=500, end=800)
    P, S, L = [], [], []
    with torch.no_grad():
        for lr_img, hr_img in DataLoader(ds, batch_size=1):
            sr = fn(lr_img).clamp(0, 1)
            mse = ((sr - hr_img) ** 2).mean().item()
            P.append(10 * np.log10(1.0 / (mse + 1e-10)))
            S.append(structural_similarity(sr[0, 0].numpy(), hr_img[0, 0].numpy(), data_range=1.0))
            L.append(lp(sr * 2 - 1, hr_img * 2 - 1).item())
    return np.mean(P), np.mean(S), np.mean(L)


# ---------- 1. Stage-wise ablation ----------
print("Running ablation (takes a few minutes)...")
rows = []
for scale, stages in [(2, [1, 2]), (4, [3])]:
    methods = {"Bicubic": bicubic(scale)}
    for st in stages:
        methods[f"Stage {st}"] = load(st, scale)
    for name, fn in methods.items():
        p, s, l = evaluate(fn, scale)
        rows.append((f"{scale}x", name, round(p, 2), round(s, 4), round(l, 4)))

with open("results/ablation.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["scale", "method", "psnr", "ssim", "lpips"])
    w.writerows(rows)

print(f"\n{'Scale':<6}{'Method':<10}{'PSNR':>8}{'SSIM':>8}{'LPIPS':>8}")
for r in rows:
    print(f"{r[0]:<6}{r[1]:<10}{r[2]:>8}{r[3]:>8}{r[4]:>8}")

# ---------- 2. Efficiency ----------
model = load(3, 4)
params = sum(p.numel() for p in model.parameters())
size_mb = os.path.getsize("checkpoints/stage3_best.pth") / 1e6
x = torch.rand(1, 3, 50, 50)
with torch.no_grad():
    for _ in range(5):
        model(x)
    t0 = time.time()
    for _ in range(30):
        model(x)
ms = (time.time() - t0) / 30 * 1000

with open("results/efficiency.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["parameters", "model_size_mb", "cpu_ms_50x50_to_200x200"])
    w.writerow([params, round(size_mb, 2), round(ms, 1)])

print(f"\nParameters: {params:,} | Size: {size_mb:.2f} MB | CPU time (50x50 -> 200x200): {ms:.1f} ms")

# ---------- 3. Sample output images ----------
ds = MRIDataset("data/valid", train=False, scale=4, start=500, end=800)
rows_img = []
for i in [0, 100, 200]:
    lr, hr = ds[i]
    with torch.no_grad():
        sr = model(lr[None]).clamp(0, 1)
        bic = bicubic(4)(lr[None]).clamp(0, 1)
    to_img = lambda t: (t.reshape(3, *t.shape[-2:])[0].numpy() * 255).round().astype(np.uint8)
    hr_img = to_img(hr)
    size = (hr_img.shape[1], hr_img.shape[0])
    lr_big = cv2.resize(to_img(lr), size, interpolation=cv2.INTER_NEAREST)
    rows_img.append(np.hstack([lr_big, to_img(bic), to_img(sr), hr_img]))

grid = np.vstack(rows_img)
w_each = grid.shape[1] // 4
header = np.full((30, grid.shape[1]), 255, np.uint8)
for j, label in enumerate(["Low-res input", "Bicubic 4x", "Proposed 4x", "Ground truth"]):
    cv2.putText(header, label, (j * w_each + 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 0, 1)
cv2.imwrite("results/sample_outputs.png", np.vstack([header, grid]))
print("saved results/sample_outputs.png")