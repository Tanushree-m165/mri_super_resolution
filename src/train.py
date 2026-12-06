import argparse
import random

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
p.add_argument("--stage", type=int, required=True, help="1, 2 or 3")
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--bs", type=int, default=16)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--init", default=None, help="checkpoint from previous stage")
p.add_argument("--max_train", type=int, default=None, help="use fewer images (quick test)")
p.add_argument("--seed", type=int, default=42, help="random seed for reproducibility")
args = p.parse_args()

# fix all random seeds so training runs are repeatable
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)

scale = 4 if args.stage == 3 else 2
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev, "| stage:", args.stage, "| scale:", scale, "| seed:", args.seed)

train_set = MRIDataset("data/train", train=True, scale=scale, end=args.max_train)
val_set = MRIDataset("data/valid", train=False, scale=scale, end=500)
train_dl = DataLoader(train_set, batch_size=args.bs, shuffle=True, num_workers=0)
val_dl = DataLoader(val_set, batch_size=8, num_workers=0)

model = ProposedSR(scale=scale).to(dev)
if args.init:  # weight transfer from previous stage
    ck = torch.load(args.init, map_location=dev)
    sd = model.state_dict()
    ck = {k: v for k, v in ck.items() if k in sd and v.shape == sd[k].shape}
    model.load_state_dict(ck, strict=False)
    print(f"transferred {len(ck)}/{len(sd)} tensors from {args.init}")

criterion = MultiDomainLoss(stage=args.stage).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)

best = 0.0
for ep in range(1, args.epochs + 1):
    model.train()
    total = 0.0
    for lr_img, hr_img in tqdm(train_dl, desc=f"epoch {ep}/{args.epochs}"):
        lr_img, hr_img = lr_img.to(dev), hr_img.to(dev)
        loss = criterion(model(lr_img), hr_img)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item()

    model.eval()
    scores = []
    with torch.no_grad():
        for lr_img, hr_img in val_dl:
            scores.append(psnr(model(lr_img.to(dev)), hr_img.to(dev)))
    val = sum(scores) / len(scores)
    print(f"epoch {ep}: train loss {total / len(train_dl):.4f} | val PSNR {val:.2f} dB")

    if val > best:
        best = val
        torch.save(model.state_dict(), f"checkpoints/stage{args.stage}_best.pth")
        print("  saved best checkpoint")