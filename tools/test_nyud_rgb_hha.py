#!/usr/bin/env python
"""NYUD-v2 RGB / HHA / RGB-HHA inference.

``hha-test.lst`` and ``image-test.lst`` must list the same samples in the same
order.  Predictions are averaged when both modalities are provided, which is
the RGB-HHA setting reported in the paper.
"""

import argparse
import os
import sys
import time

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
    parser = argparse.ArgumentParser(description="NYUD-v2 RGB/HHA inference")
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--rgb-checkpoint", required=True)
    parser.add_argument("--hha-checkpoint", default="",
                        help="optional HHA model; omit to run RGB only")
    parser.add_argument("--output", default="runs/nyud")
    parser.add_argument("--save-components", action="store_true",
                        help="also save the RGB-only and HHA-only predictions")
    return parser.parse_args()


def read_list(path):
    with open(path, "r") as file:
        return [line.strip() for line in file if line.strip()]


def load_tensor(path, device):
    image = Image.open(path).convert("RGB")
    tensor = TF.normalize(TF.to_tensor(image), IMAGENET_MEAN, IMAGENET_STD)
    return tensor.unsqueeze(0).to(device)


def save_prediction(pred, name, output_dir):
    png_dir = os.path.join(output_dir, "png")
    mat_dir = os.path.join(output_dir, "mat")
    os.makedirs(png_dir, exist_ok=True)
    os.makedirs(mat_dir, exist_ok=True)
    array = pred.detach().cpu().numpy().squeeze()
    sio.savemat(os.path.join(mat_dir, "{}.mat".format(name)), {"result": array})
    Image.fromarray((np.clip(array, 0, 1) * 255).astype(np.uint8)).save(
        os.path.join(png_dir, "{}.png".format(name))
    )


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    image_list = read_list(os.path.join(args.data_path, "image-test.lst"))
    hha_list = read_list(os.path.join(args.data_path, "hha-test.lst")) if args.hha_checkpoint else []
    if args.hha_checkpoint and len(image_list) != len(hha_list):
        raise SystemExit("image-test.lst and hha-test.lst have different lengths")

    rgb_model = CPDNet().to(device)
    load_checkpoint(rgb_model, args.rgb_checkpoint, map_location=device)
    rgb_model.eval()

    hha_model = None
    if args.hha_checkpoint:
        hha_model = CPDNet().to(device)
        load_checkpoint(hha_model, args.hha_checkpoint, map_location=device)
        hha_model.eval()

    total_time = 0.0
    with torch.no_grad():
        for index, image_name in enumerate(image_list):
            name = os.path.splitext(os.path.basename(image_name))[0]
            start = time.time()

            rgb_tensor = load_tensor(os.path.join(args.data_path, image_name), device)
            fused = slide_sample(rgb_model, rgb_tensor)
            if args.save_components:
                save_prediction(fused, name, os.path.join(args.output, "rgb"))

            if hha_model is not None:
                hha_tensor = load_tensor(os.path.join(args.data_path, hha_list[index]), device)
                hha_pred = slide_sample(hha_model, hha_tensor)
                if args.save_components:
                    save_prediction(hha_pred, name, os.path.join(args.output, "hha"))
                fused = (fused + hha_pred) / 2.0

            if device.type == "cuda":
                torch.cuda.synchronize()
            total_time += time.time() - start
            save_prediction(fused, name, os.path.join(args.output, "fused"))
            if (index + 1) % 50 == 0:
                print("processed {}/{}".format(index + 1, len(image_list)))

    print("{:.2f} FPS".format(len(image_list) / max(total_time, 1e-9)))


if __name__ == "__main__":
    main()
