#!/usr/bin/env python
"""Run CPD-Net inference and write PNG/MAT edge maps.

Examples:
    python test.py --checkpoint checkpoints/bsds500_c64_epoch25.pt \
        --dataset bsds500 --data-path data/BSDS500 --save-dir runs/eval_bsds
    python test.py ... --multi-scale --sliding-window
"""

import argparse
import os

import torch
from torch.utils.data import DataLoader

from cpnet.datasets import build_dataset
from cpnet.engine import evaluate
from cpnet.model import CPDNet
from cpnet.utils import count_parameters, get_logger, load_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate CPD-Net")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", default="bsds500",
                        choices=["bsds500", "bsds", "nyud", "nyud-v2", "biped"])
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--modality", default="rgb", choices=["rgb", "hha"])
    parser.add_argument("--save-dir", default="runs/eval")
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--multi-scale", action="store_true")
    parser.add_argument("--sliding-window", action="store_true")
    parser.add_argument("--crop-size", default=320, type=int, help="sliding-window size")
    parser.add_argument("--stride", default=240, type=int, help="sliding-window stride")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    logger = get_logger(os.path.join(args.save_dir, "test_log.txt"))
    logger.info("Arguments: %s", args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CPDNet().to(device)
    load_checkpoint(model, args.checkpoint, map_location=device)
    logger.info("Parameters: %.3fM", count_parameters(model))

    dataset = build_dataset(
        args.dataset, args.data_path, split="test", crop_size=None, modality=args.modality
    )
    loader = DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=args.workers, pin_memory=True
    )
    logger.info("Test images: %d", len(dataset))

    results = evaluate(
        model,
        loader,
        device,
        save_dir=args.save_dir,
        logger=logger,
        multi_scale=args.multi_scale,
        sliding_window=args.sliding_window,
        crop_size=(args.crop_size, args.crop_size),
        stride=(args.stride, args.stride),
    )
    logger.info("Done: %.2f FPS (%.4f s/image)", results["fps"], results["avg_time"])


if __name__ == "__main__":
    main()
