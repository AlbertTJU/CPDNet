#!/usr/bin/env python
"""Predict edge maps for an image or a directory.

Outputs 8-bit PNG files with the predicted probability scaled to [0, 255].
"""

import argparse
import glob
import os
import sys

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cpnet.datasets import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from cpnet.engine import slide_sample  # noqa: E402
from cpnet.model import CPDNet  # noqa: E402
from cpnet.utils import count_parameters, load_checkpoint  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Predict edge maps with CPD-Net")
    parser.add_argument("--input", required=True, help="image file or directory")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="runs/predict")
    parser.add_argument("--sliding-window", action="store_true")
    parser.add_argument("--crop-size", default=320, type=int)
    parser.add_argument("--stride", default=240, type=int)
    return parser.parse_args()


def collect_images(path):
    if os.path.isfile(path):
        return [path]
    images = []
    for pattern in ("*.jpg", "*.JPG", "*.jpeg", "*.png", "*.bmp"):
        images.extend(glob.glob(os.path.join(path, pattern)))
    return sorted(images)


def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CPDNet().to(device)
    load_checkpoint(model, args.checkpoint, map_location=device)
    model.eval()
    print("Parameters: {:.3f}M".format(count_parameters(model)))

    images = collect_images(args.input)
    if not images:
        raise SystemExit("No images found at {}".format(args.input))

    for path in images:
        image = Image.open(path).convert("RGB")
        tensor = TF.normalize(TF.to_tensor(image), IMAGENET_MEAN, IMAGENET_STD)
        tensor = tensor.unsqueeze(0).to(device)

        with torch.no_grad():
            if args.sliding_window:
                pred = slide_sample(
                    model,
                    tensor,
                    crop_size=(args.crop_size, args.crop_size),
                    stride=(args.stride, args.stride),
                )
            else:
                pred = model(tensor)

        pred = pred.detach().cpu().numpy().squeeze()
        name = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(args.output, "{}.png".format(name))
        Image.fromarray((np.clip(pred, 0, 1) * 255).astype(np.uint8)).save(out_path)
        print("{} -> {}".format(path, out_path))


if __name__ == "__main__":
    main()
