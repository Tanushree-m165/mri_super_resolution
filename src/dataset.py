
import glob
import re
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def natural_key(p):
    return [
        int(t) if t.isdigit() else t
        for t in re.split(r"(\d+)", p)
    ]


class MRIDataset(Dataset):
    """Returns bicubic LR and HR MRI images as 3-channel tensors."""

    def __init__(
        self,
        folder,
        train=True,
        patch=128,
        scale=4,
        start=0,
        end=None
    ):
        files = glob.glob(folder + "/**/*.jpeg", recursive=True)
        files = [f for f in files if "__MACOSX" not in f]

        self.files = sorted(files, key=natural_key)[start:end]
        self.train = train
        self.patch = patch
        self.scale = scale

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = cv2.imread(
            self.files[i],
            cv2.IMREAD_GRAYSCALE
        )

        if img is None:
            raise ValueError(f"Could not read image: {self.files[i]}")

        img = img.astype(np.float32)
        img = (img - img.min()) / (
            img.max() - img.min() + 1e-8
        )

        if self.train:
            h, w = img.shape

            y = np.random.randint(0, h - self.patch + 1)
            x = np.random.randint(0, w - self.patch + 1)

            img = img[
                y:y + self.patch,
                x:x + self.patch
            ]

            if np.random.rand() < 0.5:
                img = img[:, ::-1]

        hr = np.ascontiguousarray(img)

        h, w = hr.shape

        lr = cv2.resize(
            hr,
            (w // self.scale, h // self.scale),
            interpolation=cv2.INTER_CUBIC
        )

        lr = np.clip(lr, 0, 1)

        def to_tensor(a):
            return torch.from_numpy(
                np.ascontiguousarray(a)
            )[None].repeat(3, 1, 1)

        return to_tensor(lr), to_tensor(hr)
