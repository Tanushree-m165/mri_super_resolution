# Efficient 4x Brain MRI Super-Resolution
Multi-Domain Loss + Progressive Transfer Learning

A lightweight CNN that upscales low-resolution brain MRI slices by 4x, with a Flask web app for trying it out.

## Highlights
- Head-Body-Tail CNN with Residual Attention Blocks and PixelShuffle upsampling
- 3-stage progressive transfer learning (2x -> 2x -> 4x)
- Multi-domain loss: L1, VGG perceptual, Sobel edge, Fourier, LPIPS
- Lightweight: 931,363 parameters, 3.75 MB, about 45 ms per slice on CPU
- Dataset: IXI2D brain MRI slices (200x200, grayscale)

## Results

### 4x super-resolution (300 test images)

| Method | PSNR (dB) | SSIM | LPIPS (lower is better) |
|---|---|---|---|
| Bicubic | 27.53 | 0.9065 | 0.2024 |
| **Proposed (Stage 3)** | **28.28** | **0.9193** | **0.0623** |

### Stage-wise results

| Scale | Method | PSNR (dB) | SSIM | LPIPS |
|---|---|---|---|---|
| 2x | Bicubic | 35.95 | 0.9837 | 0.0451 |
| 2x | Stage 1 (L1 loss) | 37.79 | 0.9874 | 0.0274 |
| 2x | Stage 2 (+ VGG, Sobel, Fourier) | 37.66 | 0.9879 | 0.0216 |
| 4x | Bicubic | 27.53 | 0.9065 | 0.2024 |
| 4x | Stage 3 (+ LPIPS) | 28.28 | 0.9193 | 0.0623 |

Adding perceptual, edge and frequency losses (Stage 2) slightly lowers PSNR but improves SSIM and LPIPS, which are closer to how sharp the image looks.

### Efficiency

| Parameters | Model size | CPU time (50x50 -> 200x200) |
|---|---|---|
| 931,363 | 3.75 MB | 45 ms |

### Sample outputs

![Sample outputs](results/sample_outputs.png)

## Project structure

| Path | Purpose |
|---|---|
| `src/models/proposed.py` | Model (Head-Body-Tail CNN) |
| `src/losses.py` | Multi-domain loss |
| `src/dataset.py` | Data loading and LR/HR pair creation |
| `src/train.py` | Training (stages 1, 2, 3) |
| `src/evaluate.py` | Computes PSNR, SSIM, LPIPS and saves `results/metrics.csv` |
| `src/analyze.py` | Stage-wise results, efficiency numbers and sample images |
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
Run from the project root. Each stage starts from the previous stage's weights. The random seed defaults to 42 (`--seed` to change it).

```bash
python -m src.train --stage 1
python -m src.train --stage 2 --init checkpoints/stage1_best.pth
python -m src.train --stage 3 --init checkpoints/stage2_best.pth
```

## Evaluation

```bash
python -m src.evaluate
python -m src.analyze
```

## Run the web app
Download the trained checkpoint (`stage3_best.pth`) from https://github.com/Tanushree-m165/mri_super_resolution/releases/tag/v1.0 and place it in `checkpoints/`. Then:

```bash
python app.py
```

Open http://127.0.0.1:5000 and upload a sharp MRI slice. The app shrinks it 4x, enhances it, and shows Bicubic vs Proposed with PSNR and SSIM against the original.

## Limitations
- Trained and tested on IXI2D brain slices only; results on other scanners or body regions are not tested.
- Gains over Bicubic are modest in PSNR (+0.75 dB) and largest in perceptual quality (LPIPS).

## Disclaimer
Academic research prototype. Not for clinical diagnosis.