# Efficient 4x Brain MRI Super-Resolution
Multi-Domain Loss + Progressive Transfer Learning

A lightweight CNN that upscales low-resolution brain MRI slices by 4x with a Flask web app for trying it out.

## Highlights
- Head-Body-Tail CNN with Residual Attention Blocks and PixelShuffle upsampling
- 3-stage progressive transfer learning (2x -> 2x -> 4x)
- Multi-domain loss: L1, VGG perceptual, Sobel edge, Fourier, LPIPS
- Dataset: IXI2D brain MRI slices (200x200, grayscale)

## Results (4x test set of 300 images)

| Method | PSNR (dB) | SSIM | LPIPS (lower is better) |
|---|---|---|---|
| Bicubic | 27.53 | 0.9065 | 0.2024 |
| **Proposed** | **28.28** | **0.9193** | **0.0623** |

## Project structure

| Path | Purpose |
|---|---|
| `src/models/proposed.py` | Model (Head-Body-Tail CNN) |
| `src/losses.py` | Multi-domain loss |
| `src/dataset.py` | Data loading and LR/HR pair creation |
| `src/train.py` | Training (stages 1, 2, 3) |
| `src/evaluate.py` | Computes PSNR, SSIM, LPIPS and saves `results/metrics.csv` |
| `app.py`, `templates/` | Flask web app |

## Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Data
Place the IXI2D images like this (`.jpeg` files):

```
data/train/...
data/valid/...
```

## Training
Run from the project root. Each stage starts from the previous stage's weights.

```bash
python -m src.train --stage 1
python -m src.train --stage 2 --init checkpoints/stage1_best.pth
python -m src.train --stage 3 --init checkpoints/stage2_best.pth
```

## Evaluation

```bash
python -m src.evaluate
```

## Run the web app
Download the trained checkpoint (`stage3_best.pth`) from 
https://github.com/Tanushree-m165/mri_super_resolution/releases/tag/v1.0 and place it in `checkpoints/`. Then:

```bash
python app.py
```

Open http://127.0.0.1:5000, upload a sharp MRI slice, and the app shrinks it 4x, enhances it, and shows Bicubic vs Proposed with PSNR and SSIM against the original.

## Disclaimer
Academic research prototype. Not for clinical diagnosis.