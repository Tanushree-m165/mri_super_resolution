import os
import uuid

import cv2
import numpy as np
import torch
from flask import Flask, render_template, request
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.models.proposed import ProposedSR

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = ProposedSR(scale=4)
model.load_state_dict(torch.load("checkpoints/stage3_best.pth", map_location=device))
model.to(device)
model.eval()


def normalise(arr):
    arr = arr.astype(np.float32)
    return (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)


def save(arr, folder, name):
    path = f"{folder}/{name}"
    cv2.imwrite(path, (np.clip(arr, 0, 1) * 255).round().astype(np.uint8))
    return path


@app.route("/", methods=["GET", "POST"])
def home():
    data = None

    if request.method == "POST":
        file = request.files.get("image")

        if file and file.filename:
            img = normalise(np.array(Image.open(file).convert("L")))
            uid = uuid.uuid4().hex[:10]

            # sharp image -> shrink 4x -> enhance -> compare with the sharp original
            h, w = (img.shape[0] // 4) * 4, (img.shape[1] // 4) * 4
            hr = img[:h, :w]
            lr = np.clip(cv2.resize(hr, (w // 4, h // 4), interpolation=cv2.INTER_CUBIC), 0, 1)

            lh, lw = lr.shape
            bic = np.clip(cv2.resize(lr, (lw * 4, lh * 4), interpolation=cv2.INTER_CUBIC), 0, 1)

            with torch.no_grad():
                t = torch.from_numpy(lr)[None].repeat(3, 1, 1).unsqueeze(0).to(device)
                sr = model(t).clamp(0, 1)[0, 0].cpu().numpy()

            data = {
                "input": save(lr, UPLOAD_FOLDER, f"{uid}_input.png"),
                "bicubic": save(bic, RESULT_FOLDER, f"{uid}_bicubic.png"),
                "enhanced": save(sr, RESULT_FOLDER, f"{uid}_enhanced.png"),
                "original": save(hr, UPLOAD_FOLDER, f"{uid}_original.png"),
                "size_in": f"{lw}x{lh}",
                "size_out": f"{lw * 4}x{lh * 4}",
                "bic_psnr": round(peak_signal_noise_ratio(hr, bic, data_range=1.0), 2),
                "sr_psnr": round(peak_signal_noise_ratio(hr, sr, data_range=1.0), 2),
                "bic_ssim": round(structural_similarity(hr, bic, data_range=1.0), 4),
                "sr_ssim": round(structural_similarity(hr, sr, data_range=1.0), 4),
            }

    return render_template("index.html", d=data)


if __name__ == "__main__":
    app.run(debug=False)