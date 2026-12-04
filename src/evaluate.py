import csv
import torch
import torch.nn.functional as F
import lpips
from torch.utils.data import DataLoader
from skimage.metrics import structural_similarity

from src.dataset import MRIDataset
from src.models.proposed import ProposedSR


def psnr(sr, hr):
    mse = ((sr - hr) ** 2).mean().item()
    return 10 * torch.log10(torch.tensor(1.0 / (mse + 1e-10))).item()


def ssim(sr, hr):
    return structural_similarity(sr[0].numpy(), hr[0].numpy(), data_range=1.0)


# test images = valid images 500-800 (the first 500 were used for validation)
test_set = MRIDataset("data/valid", train=False, scale=4, start=500, end=800)
dl = DataLoader(test_set, batch_size=1)
print("test images:", len(test_set))

model = ProposedSR(scale=4)
model.load_state_dict(torch.load("checkpoints/stage3_best.pth", map_location="cpu"))
model.eval()
lp = lpips.LPIPS(net="alex", verbose=False)

methods = {
    "Bicubic": lambda x: F.interpolate(x, scale_factor=4, mode="bicubic", align_corners=False),
    "Proposed": model,
}
results = {}
with torch.no_grad():
    for name, fn in methods.items():
        P, S, L = [], [], []
        for lr_img, hr_img in dl:
            sr = fn(lr_img).clamp(0, 1)
            P.append(psnr(sr, hr_img))
            S.append(ssim(sr[0], hr_img[0]))
            L.append(lp(sr * 2 - 1, hr_img * 2 - 1).item())
        results[name] = (sum(P) / len(P), sum(S) / len(S), sum(L) / len(L))

print(f"\n{'Method':<10} {'PSNR(dB)':>9} {'SSIM':>7} {'LPIPS':>7}")
for name, (p, s, l) in results.items():
    print(f"{name:<10} {p:>9.2f} {s:>7.4f} {l:>7.4f}")

with open("results/metrics.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "psnr", "ssim", "lpips"])
    for name, (p, s, l) in results.items():
        w.writerow([name, round(p, 4), round(s, 4), round(l, 4)])
print("\nsaved results/metrics.csv")