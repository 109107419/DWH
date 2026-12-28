"""Dataset readers for UATD / PengCheng style split lists.

Each split line is:
    relative/path  y1 y2 ... yC
Image files are resolved as image_root / (relative/path + image_ext).
Training uses CLAHE; gallery/query evaluation does not.
"""
import os

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class CLAHETransform(object):
    def __init__(self, clip_limit=1.7, tile_grid_size=(12, 12)):
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tuple(tile_grid_size))

    def __call__(self, img):
        img_np = np.array(img.convert("RGB"))
        channels = [self.clahe.apply(img_np[:, :, i]) for i in range(3)]
        return Image.fromarray(np.stack(channels, axis=2))


def read_split_file(txt_path):
    rows = []
    with open(txt_path, "r") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            rows.append((parts[0], [int(v) for v in parts[1:]]))
    if not rows:
        raise ValueError("Split file is empty: {}".format(txt_path))
    return rows


def infer_num_classes(txt_path):
    rows = read_split_file(txt_path)
    return len(rows[0][1])


class HashDataset(Dataset):
    def __init__(
        self,
        image_root,
        split_file,
        image_ext=".bmp",
        use_clahe=False,
        clahe_clip_limit=1.7,
        clahe_tile_grid=(12, 12),
        resize=256,
    ):
        self.image_root = image_root
        self.rows = read_split_file(split_file)
        self.image_ext = image_ext
        ops = [transforms.Resize((resize, resize))]
        if use_clahe:
            ops.append(CLAHETransform(clip_limit=clahe_clip_limit, tile_grid_size=clahe_tile_grid))
        ops.append(transforms.ToTensor())
        self.transform = transforms.Compose(ops)

    def __len__(self):
        return len(self.rows)

    def _resolve_path(self, rel_path):
        candidate = os.path.join(self.image_root, rel_path + self.image_ext)
        if os.path.isfile(candidate):
            return candidate
        raw = os.path.join(self.image_root, rel_path)
        if os.path.isfile(raw):
            return raw
        raise FileNotFoundError("Image not found: {}".format(candidate))

    def __getitem__(self, idx):
        rel_path, labels = self.rows[idx]
        image = Image.open(self._resolve_path(rel_path)).convert("RGB")
        image = self.transform(image)
        return image, torch.FloatTensor(labels)
