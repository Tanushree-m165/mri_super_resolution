
import glob
import re
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def natural_key(p):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p)]


class MRIDataset(Dataset):
    """Returns LR and HR MRI images as 3-channel tensors."""

    def __init__(self, folder, train=True, patch=128, scale=4, start=0, end=None):
        files = glob.glob(folder + "/**/*.jpeg", recursive=True)
        files = [f for f in files if "__MACOSX" not in f]
        self.files = sorted(files, key=natural_key)[start:end]
        self.train = train
        self.patch = patch
        self.scale = scale

    def degrade(self, img):
        # Random blur
        if np.random.rand() < 0.6:
            kernel = random_kernel = np.random.choice([3, 5])
            sigma = np.random.uniform(0.5, 1.5)
            img = cv2.GaussianBlur(
                img, (kernel, kernel), sigma
            )

        # Random downsampling method
        interpolation = np.random.choice([
            cv2.INTER_CUBIC,
            cv2.INTER_AREA,
            cv2.INTER_LINEAR
        ])

        h, w = img.shape
        lr = cv2.resize(
            img,
            (w // self.scale, h // self.scale),
            interpolation=interpolation
        )

        # Add mild Gaussian noise
        if np.random.rand() < 0.5:
            noise = np.random.normal(0, 0.01, lr.shape).astype(np.float32)
            lr = lr + noise

        lr = np.clip(lr, 0, 1)

        # Random JPEG compression
        if np.random.rand() < 0.35:
            encoded = cv2.imencode(
                ".jpg",
                (lr * 255).astype(np.uint8),
                [cv2.IMWRITE_JPEG_QUALITY, np.random.randint(50, 90)]
            )[1]

            lr = cv2.imdecode(
                encoded, cv2.IMREAD_GRAYSCALE
            ).astype(np.float32) / 255.0

        return np.clip(lr, 0, 1)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = cv2.imread(
            self.files[i], cv2.IMREAD_GRAYSCALE
        ).astype(np.float32)

        img = (img - img.min()) / (img.max() - img.min() + 1e-8)

        if self.train:
            h, w = img.shape
            y = np.random.randint(0, h - self.patch + 1)
            x = np.random.randint(0, w - self.patch + 1)

            img = img[y:y + self.patch, x:x + self.patch]

            if np.random.rand() < 0.5:
                img = img[:, ::-1]

        hr = np.ascontiguousarray(img)

        if self.train:
            lr = self.degrade(hr)
        else:
            h, w = hr.shape
            lr = cv2.resize(
                hr,
                (w // self.scale, h // self.scale),
                interpolation=cv2.INTER_CUBIC
            )

        to_tensor = lambda a: torch.from_numpy(
            np.ascontiguousarray(a)
        )[None].repeat(3, 1, 1)

        return to_tensor(lr), to_tensor(hr)
