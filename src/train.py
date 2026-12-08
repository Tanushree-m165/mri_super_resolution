
import argparse
import random
import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import MRIDataset
from src.models.proposed import ProposedSR
from src.losses import MultiDomainLoss


def psnr(sr, hr):
    mse = ((sr.clamp(0, 1) - hr) ** 2).mean(dim=(1, 2, 3))
    return (10 * torch.log10(1.0 / (mse + 1e-10))).mean().item()


p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=5)
p.add_argument("--bs", type=int, default=16)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--init", default="checkpoints/stage3_best.pth")
p.add_argument("--max_train", type=int, default=2000)
p.add_argument("--output", default="checkpoints/robust_stage3_best.pth")
args = p.parse_args()

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

dev = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", dev)

train_set = MRIDataset(
    "data/train", train=True, scale=4, end=args.max_train
)

val_set = MRIDataset(
    "data/valid", train=False, scale=4, end=500
)

train_dl = DataLoader(
    train_set, batch_size=args.bs, shuffle=True, num_workers=0
)

val_dl = DataLoader(
    val_set, batch_size=8, num_workers=0
)

model = ProposedSR(scale=4).to(dev)

if args.init:
    checkpoint = torch.load(args.init, map_location=dev)
    model.load_state_dict(checkpoint)
    print("Loaded original Stage 3 checkpoint.")

criterion = MultiDomainLoss(stage=3).to(dev)
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

best = 0.0

os.makedirs(os.path.dirname(args.output), exist_ok=True)

for epoch in range(1, args.epochs + 1):

    model.train()
    total_loss = 0.0

    for lr_img, hr_img in tqdm(train_dl, desc=f"Epoch {epoch}"):

        lr_img = lr_img.to(dev)
        hr_img = hr_img.to(dev)

        output = model(lr_img)
        loss = criterion(output, hr_img)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    model.eval()
    scores = []

    with torch.no_grad():
        for lr_img, hr_img in val_dl:
            output = model(lr_img.to(dev))
            scores.append(psnr(output, hr_img.to(dev)))

    val_psnr = sum(scores) / len(scores)

    print(
        f"Epoch {epoch}: "
        f"Loss {total_loss / len(train_dl):.4f} | "
        f"Validation PSNR {val_psnr:.2f} dB"
    )

    if val_psnr > best:
        best = val_psnr
        torch.save(model.state_dict(), args.output)
        print("Saved improved checkpoint:", args.output)
done