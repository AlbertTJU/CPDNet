#!/usr/bin/env python
"""Evaluate CPD-Net on the Contour Image Dataset (CID).

CID images are grayscale.  By default they are converted to RGB and passed
through the ImageNet-normalised RGB model.  With ``--grayscale`` the first
convolution is folded to a single input channel by averaging the RGB weights.
"""

import argparse
import glob
import os
import sys

import numpy as np
import scipy.io as sio
import torch
import torchvision.transforms.functional as TF
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cpnet.datasets import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from cpnet.engine import slide_sample  # noqa: E402
from cpnet.model import CPDNet  # noqa: E402
from cpnet.utils import load_checkpoint  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="CID inference")
    parser.add_argument("--images", required=True, help="directory with CID images")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="runs/cid")
    parser.add_argument("--grayscale", action="store_true")
    parser.add_argument("--no-normalize", action="store_true",
                        help="skip ImageNet normalization (used by the CID/BSDS+VOC extra experiment)")
    return parser.parse_args()


def adapt_first_conv_to_grayscale(model):
    """Replace the 3-channel input convolutions with 1-channel equivalents."""
    stem = model.stem_conv[0]
    new_stem = torch.nn.Conv2d(
        1, stem.out_channels, stem.kernel_size, stem.stride, stem.padding,
        bias=stem.bias is not None,
    ).to(device=stem.weight.device, dtype=stem.weight.dtype)
    new_stem.weight.data.copy_(stem.weight.data.mean(dim=1, keepdim=True))
    if stem.bias is not None:
        new_stem.bias.data.copy_(stem.bias.data)
    model.stem_conv[0] = new_stem

    lateral = model.convnext[0].conv
    new_lateral = torch.nn.Conv2d(
        1, lateral.out_channels, lateral.kernel_size, lateral.stride, lateral.padding,
        lateral.dilation, lateral.groups, bias=lateral.bias is not None,
    ).to(device=lateral.weight.device, dtype=lateral.weight.dtype)
    new_lateral.weight.data.copy_(lateral.weight.data.mean(dim=1, keepdim=True))
    if lateral.bias is not None:
        new_lateral.bias.data.copy_(lateral.bias.data)
    model.convnext[0].conv = new_lateral


def main():
    args = parse_args()
    png_dir = os.path.join(args.output, "png")
    mat_dir = os.path.join(args.output, "mat")
    os.makedirs(png_dir, exist_ok=True)
    os.makedirs(mat_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CPDNet().to(device)
    load_checkpoint(model, args.checkpoint, map_location=device)
    if args.grayscale:
        adapt_first_conv_to_grayscale(model)
    model.eval()

    images = sorted(glob.glob(os.path.join(args.images, "*.png")))
    if not images:
        raise SystemExit("No PNG images found in {}".format(args.images))

    for path in images:
        if args.grayscale:
            image = Image.open(path).convert("L")
            tensor = TF.to_tensor(image)
            if not args.no_normalize:
                tensor = TF.normalize(tensor, [0.485], [0.229])
        else:
            image = Image.open(path).convert("RGB")
            tensor = TF.to_tensor(image)
            if not args.no_normalize:
                tensor = TF.normalize(tensor, IMAGENET_MEAN, IMAGENET_STD)

        tensor = tensor.unsqueeze(0).to(device)
        with torch.no_grad():
            pred = slide_sample(model, tensor)

        pred = pred.detach().cpu().numpy().squeeze()
        name = os.path.splitext(os.path.basename(path))[0]
        sio.savemat(os.path.join(mat_dir, "{}.mat".format(name)), {"result": pred})
        Image.fromarray((np.clip(pred, 0, 1) * 255).astype(np.uint8)).save(
            os.path.join(png_dir, "{}.png".format(name))
        )
        print("processed", name)


if __name__ == "__main__":
    main()
