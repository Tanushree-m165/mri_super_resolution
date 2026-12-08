
import argparse
import random
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import MRIDataset
from src.models.proposed import ProposedSR
from src.losses import MRILoss


def psnr(sr, hr):
    sr = sr.clamp(0, 1)
    mse = ((sr - hr) ** 2).mean(dim=(1, 2, 3))
    return (10 * torch.log10(1.0 / (mse + 1e-10))).mean().item()


def validate(model, loader, device):
    model.eval()
    scores = []
    bicubic_scores = []

    with torch.no_grad():
        for lr_img, hr_img in loader:
            lr_img = lr_img.to(device)
            hr_img = hr_img.to(device)

            output = model(lr_img)

            bicubic = F.interpolate(
                lr_img,
                scale_factor=4,
                mode="bicubic",
                align_corners=False
            )

            scores.append(psnr(output, hr_img))
            bicubic_scores.append(psnr(bicubic, hr_img))

    return np.mean(scores), np.mean(bicubic_scores)


parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=10)
parser.add_argument("--bs", type=int, default=8)
parser.add_argument("--lr", type=float, default=5e-5)
parser.add_argument("--init", default="checkpoints/stage3_best.pth")
parser.add_argument("--max_train", type=int, default=5000)
parser.add_argument(
    "--output",
    default="checkpoints/bicubic_finetuned_20261208.pth"
)
args = parser.parse_args()

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

train_set = MRIDataset(
    "data/train", train=True, scale=4, end=args.max_train
)

val_set = MRIDataset(
    "data/valid", train=False, scale=4, end=500
)

if len(train_set) == 0 or len(val_set) == 0:
    raise ValueError("Training or validation dataset is empty.")

print("Training images:", len(train_set))
print("Validation images:", len(val_set))

train_loader = DataLoader(
    train_set, batch_size=args.bs, shuffle=True, num_workers=0
)

val_loader = DataLoader(
    val_set, batch_size=8, shuffle=False, num_workers=0
)

model = ProposedSR(scale=4).to(device)

checkpoint = torch.load(args.init, map_location=device)
model.load_state_dict(checkpoint)
print("Loaded original checkpoint:", args.init)

# Measure original checkpoint before fine-tuning.
baseline_psnr, bicubic_psnr = validate(
    model, val_loader, device
)

print(f"\nOriginal model PSNR: {baseline_psnr:.2f} dB")
print(f"Bicubic PSNR:       {bicubic_psnr:.2f} dB")

best_psnr = baseline_psnr
improved = False

criterion = MRILoss().to(device)

optimizer = torch.optim.Adam(
    model.parameters(), lr=args.lr
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=2
)

output_dir = os.path.dirname(args.output)
if output_dir:
    os.makedirs(output_dir, exist_ok=True)

for epoch in range(1, args.epochs + 1):
    model.train()
    total_loss = 0.0

    for lr_img, hr_img in tqdm(
        train_loader, desc=f"Epoch {epoch}/{args.epochs}"
    ):
        lr_img = lr_img.to(device)
        hr_img = hr_img.to(device)

        output = model(lr_img)
        loss = criterion(output, hr_img)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    model_psnr, bicubic_psnr = validate(
        model, val_loader, device
    )

    scheduler.step(model_psnr)

    print(f"\nEpoch {epoch}/{args.epochs}")
    print(f"Training loss: {total_loss / len(train_loader):.5f}")
    print(f"Model PSNR:    {model_psnr:.2f} dB")
    print(f"Bicubic PSNR:  {bicubic_psnr:.2f} dB")

    if model_psnr > best_psnr:
        best_psnr = model_psnr
        improved = True

        torch.save(model.state_dict(), args.output)
        print("Saved improved checkpoint:", args.output)
    else:
        print("No improvement over the best checkpoint.")

print("\nTraining complete.")
print(f"Original PSNR: {baseline_psnr:.2f} dB")
print(f"Best PSNR:     {best_psnr:.2f} dB")

if improved:
    print("Use the fine-tuned checkpoint:", args.output)
else:
    print("Fine-tuning did not improve validation PSNR.")
    print("Keep using the original checkpoint:", args.init)
