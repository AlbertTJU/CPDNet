"""Datasets for BSDS500, NYUD-v2 and BIPED.

All datasets share the same on-disk convention: a text file with one sample per
line, where the first column is the image path and the optional second column
is the ground-truth path.  Paths are relative to the dataset root.  Test splits
may use one-column files (image only); the file stem is used as the sample name
when predictions are written.
"""

import glob
import os

import numpy as np
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset

from .transforms import Compose, Normalize, RandomCrop, ToTensor

__all__ = [
    "BSDS500Dataset",
    "NYUDv2Dataset",
    "BIPEDDataset",
    "build_dataset",
]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def read_pair_list(path):
    """Read ``image [label]`` lines into a list of tuples."""
    pairs = []
    with open(path, "r") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            fields = line.split()
            pairs.append((fields[0], fields[1] if len(fields) > 1 else None))
    return pairs


def _resolve(root, path):
    return path if os.path.isabs(path) else os.path.join(root, path)


def _stem(path):
    return os.path.splitext(os.path.basename(path))[0]


class _EdgeDataset(Dataset):
    """Common loading logic for image/edge-map datasets."""

    def __init__(self, root, split, crop_size=None):
        if split not in ("train", "test"):
            raise ValueError("split must be 'train' or 'test', got {}".format(split))
        if not os.path.isdir(root):
            raise FileNotFoundError("Dataset root not found: {}".format(root))
        self.root = root
        self.split = split
        self.crop_size = crop_size
        self.img_list = []
        self.lbl_list = []
        self.names = []
        self._train_transform = None
        self._build()

    def _build(self):
        raise NotImplementedError

    def __len__(self):
        return len(self.img_list)

    def _set_from_pairs(self, pairs):
        self.img_list = [_resolve(self.root, image) for image, _ in pairs]
        self.lbl_list = [_resolve(self.root, label) if label else None for _, label in pairs]
        self.names = [_stem(image) for image, _ in pairs]

    def _set_from_images(self, images):
        self.img_list = list(images)
        self.lbl_list = [None] * len(images)
        self.names = [_stem(path) for path in images]

    def _read_image(self, path):
        return Image.open(path).convert("RGB")

    def _read_label(self, path):
        label = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
        return Image.fromarray(label)

    def _train_transforms(self):
        if self._train_transform is None:
            ops = []
            if self.crop_size:
                ops.append(RandomCrop(self.crop_size))
            ops.extend([ToTensor(), Normalize(IMAGENET_MEAN, IMAGENET_STD)])
            self._train_transform = Compose(ops)
        return self._train_transform

    def __getitem__(self, index):
        image = self._read_image(self.img_list[index])
        if self.split == "train":
            sample = {"images": image, "labels": self._read_label(self.lbl_list[index])}
            return self._train_transforms()(sample)

        tensor = TF.normalize(TF.to_tensor(image), IMAGENET_MEAN, IMAGENET_STD)
        return {"images": tensor}


class BSDS500Dataset(_EdgeDataset):
    """BSDS500 / augmented BSDS500.

    Training expects ``image-train.lst``.  Testing prefers ``image-test.lst``
    and falls back to ``images/test/``.
    """

    def _build(self):
        if self.split == "train":
            self._set_from_pairs(read_pair_list(os.path.join(self.root, "image-train.lst")))
            return

        list_path = os.path.join(self.root, "image-test.lst")
        if os.path.isfile(list_path):
            self._set_from_pairs(read_pair_list(list_path))
        else:
            images = []
            for pattern in ("*.jpg", "*.JPG", "*.png"):
                images.extend(glob.glob(os.path.join(self.root, "images", "test", pattern)))
            self._set_from_images(sorted(images))
        if not self.img_list:
            raise RuntimeError("No test images found under {}".format(self.root))


class NYUDv2Dataset(_EdgeDataset):
    """NYUD-v2 RGB or HHA images.

    Args:
        modality: ``"rgb"`` (``images/`` and ``image-*.lst``) or ``"hha"``
            (``hha/`` and ``hha-*.lst``).
    """

    def __init__(self, root, split="train", modality="rgb", crop_size=None):
        if modality not in ("rgb", "hha"):
            raise ValueError("modality must be 'rgb' or 'hha', got {}".format(modality))
        self.modality = modality
        super().__init__(root, split, crop_size)

    def _build(self):
        prefix = "image" if self.modality == "rgb" else "hha"
        if self.split == "train":
            self._set_from_pairs(read_pair_list(os.path.join(self.root, "{}-train.lst".format(prefix))))
            return

        list_path = os.path.join(self.root, "{}-test.lst".format(prefix))
        if os.path.isfile(list_path):
            self._set_from_pairs(read_pair_list(list_path))
        else:
            folder = "images" if self.modality == "rgb" else "hha"
            images = sorted(glob.glob(os.path.join(self.root, folder, "test", "*.png")))
            self._set_from_images(images)
        if not self.img_list:
            raise RuntimeError("No test images found under {}".format(self.root))


class BIPEDDataset(_EdgeDataset):
    """BIPED dataset (``edges/imgs`` + ``edges/edge_maps``)."""

    def _build(self):
        if self.split == "train":
            self._set_from_pairs(read_pair_list(os.path.join(self.root, "image-train.lst")))
            return

        list_path = os.path.join(self.root, "image-test.lst")
        if os.path.isfile(list_path):
            self._set_from_pairs(read_pair_list(list_path))
        else:
            images = sorted(glob.glob(os.path.join(self.root, "edges", "imgs", "test", "rgbr", "*.jpg")))
            self._set_from_images(images)
        if not self.img_list:
            raise RuntimeError("No test images found under {}".format(self.root))


_DATASETS = {
    "bsds500": BSDS500Dataset,
    "bsds": BSDS500Dataset,
    "nyud": NYUDv2Dataset,
    "nyud-v2": NYUDv2Dataset,
    "biped": BIPEDDataset,
}


def build_dataset(name, root, split, crop_size=None, modality="rgb"):
    key = name.lower()
    if key not in _DATASETS:
        raise ValueError("Unknown dataset '{}'. Choose from {}.".format(name, sorted(_DATASETS)))
    cls = _DATASETS[key]
    if cls is NYUDv2Dataset:
        return cls(root, split=split, modality=modality, crop_size=crop_size)
    return cls(root, split=split, crop_size=crop_size)
