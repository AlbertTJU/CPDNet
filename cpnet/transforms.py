"""Paired geometric transforms for image/edge-label pairs.

Only the transforms needed by the data pipeline live here.  Data augmentation
(random flips, 90-degree rotations, 15-degree rotations and crops) is performed
off-line.
"""

import torchvision.transforms as T
import torchvision.transforms.functional as TF

__all__ = ["Compose", "RandomCrop", "ToTensor", "Normalize"]


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, sample):
        for transform in self.transforms:
            sample = transform(sample)
        return sample

    def __repr__(self):
        lines = [self.__class__.__name__ + "("]
        for transform in self.transforms:
            lines.append("    " + repr(transform))
        lines.append(")")
        return "\n".join(lines)


class RandomCrop:
    """Crop ``images`` and ``labels`` at the same random location."""

    def __init__(self, size):
        self.size = (size, size) if isinstance(size, int) else tuple(size)

    def __call__(self, sample):
        i, j, h, w = T.RandomCrop.get_params(sample["images"], self.size)
        return {
            "images": TF.crop(sample["images"], i, j, h, w),
            "labels": TF.crop(sample["labels"], i, j, h, w),
        }


class ToTensor:
    def __call__(self, sample):
        return {
            "images": TF.to_tensor(sample["images"]),
            "labels": TF.to_tensor(sample["labels"]),
        }


class Normalize:
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, sample):
        return {
            "images": TF.normalize(sample["images"], self.mean, self.std),
            "labels": sample["labels"],
        }
