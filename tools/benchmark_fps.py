#!/usr/bin/env python
"""Measure inference speed (images/second) on random input.

Example:
    python tools/benchmark_fps.py --checkpoint checkpoints/bsds500_voc_c64_epoch10.pt \
        --input-size 320 320 --batch-size 16 --iterations 200
"""

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cpnet.model import CPDNet  # noqa: E402
from cpnet.utils import count_parameters, load_checkpoint  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="CPD-Net FPS benchmark")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input-size", default=[320, 320], type=int, nargs=2)
    parser.add_argument("--batch-size", default=16, type=int)
    parser.add_argument("--iterations", default=200, type=int)
    parser.add_argument("--warmup", default=10, type=int)
    parser.add_argument("--convert-standard-conv", action="store_true",
                        help="fold CPDC layers before timing")
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.cpu or not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device("cuda")

    model = CPDNet().to(device)
    load_checkpoint(model, args.checkpoint, map_location=device)
    if args.convert_standard_conv:
        model.convert_to_standard_conv()
    model.eval()
    print("device: {}  parameters: {:.3f}M".format(device, count_parameters(model)))

    height, width = args.input_size
    dummy = torch.randn(args.batch_size, 3, height, width, device=device)

    with torch.no_grad():
        for _ in range(args.warmup):
            model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(args.iterations):
            model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

    images = args.iterations * args.batch_size
    print("{}x{} input, batch {}: {:.2f} images/s ({:.2f} ms/image)".format(
        height, width, args.batch_size, images / elapsed, elapsed / images * 1000
    ))


if __name__ == "__main__":
    main()
