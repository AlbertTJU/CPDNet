#!/usr/bin/env python
"""Train CPD-Net on BSDS500, NYUD-v2 or BIPED.

Examples:
    python train.py --dataset bsds500 --data-path data/BSDS500
    python train.py --dataset nyud --modality rgb --data-path data/NYUD
"""

import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, RandomSampler

from cpnet.datasets import build_dataset
from cpnet.engine import train_one_epoch
from cpnet.losses import HybridFocalLoss
from cpnet.model import CPDNet
from cpnet.utils import count_parameters, get_logger, load_checkpoint, save_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description="Train CPD-Net for edge detection")
    parser.add_argument("--dataset", default="bsds500",
                        choices=["bsds500", "bsds", "nyud", "nyud-v2", "biped"])
    parser.add_argument("--data-path", required=True, help="dataset root")
    parser.add_argument("--modality", default="rgb", choices=["rgb", "hha"],
                        help="NYUD-v2 input modality")

    # Optimisation (paper defaults)
    parser.add_argument("--epochs", default=25, type=int)
    parser.add_argument("--batch-size", default=8, type=int)
    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--lr-stepsize", default=5, type=int, help="StepLR period in epochs")
    parser.add_argument("--lr-gamma", default=0.1, type=float)
    parser.add_argument("--weight-decay", default=5e-4, type=float)

    # Data
    parser.add_argument("--crop-size", default=320, type=int,
                        help="random crop size for training; 0 disables cropping")
    parser.add_argument("--max-samples", default=30000, type=int,
                        help="random samples per epoch; <=0 uses the full list")
    parser.add_argument("--workers", default=8, type=int)

    # Runtime
    parser.add_argument("--save-dir", default="runs/cpdnet_bsds500")
    parser.add_argument("--resume", default="")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--print-freq", default=50, type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    if args.seed > 0:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    logger = get_logger(os.path.join(args.save_dir, "log.txt"))
    logger.info("Arguments: %s", args)

    model = CPDNet()
    model.to(device)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    logger.info("Trainable parameters: %.3fM", count_parameters(model))

    dataset = build_dataset(
        args.dataset,
        args.data_path,
        split="train",
        crop_size=args.crop_size or None,
        modality=args.modality,
    )
    if args.max_samples > 0:
        sampler = RandomSampler(
            dataset,
            replacement=args.max_samples > len(dataset),
            num_samples=args.max_samples,
        )
    else:
        sampler = None
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        shuffle=sampler is None,
        drop_last=True,
        num_workers=args.workers,
        pin_memory=True,
    )
    if len(loader) == 0:
        raise ValueError("No training batches: max-samples must be at least the batch size")

    criterion = HybridFocalLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    lr_scheduler = optim.lr_scheduler.StepLR(
        optimizer, step_size=args.lr_stepsize, gamma=args.lr_gamma
    )

    start_epoch = 0
    if args.resume:
        checkpoint = load_checkpoint(model, args.resume, map_location=device)
        if "opt" in checkpoint:
            optimizer.load_state_dict(checkpoint["opt"])
            # Older PyTorch versions keep Adam's step counter on CUDA after a
            # resume, which conflicts with capturable=False. Move it to CPU.
            for state in optimizer.state.values():
                step = state.get("step")
                if torch.is_tensor(step) and step.is_cuda:
                    state["step"] = step.cpu()
        if "lr_scheduler" in checkpoint:
            lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
        start_epoch = checkpoint.get("epoch", -1) + 1
        logger.info("Resumed from %s at epoch %d", args.resume, start_epoch + 1)

    for epoch in range(start_epoch, args.epochs):
        train_loss = train_one_epoch(
            model,
            loader,
            optimizer,
            criterion,
            device,
            epoch,
            args.epochs,
            logger=logger,
            print_freq=args.print_freq,
            lr_scheduler=lr_scheduler,
        )
        lr_scheduler.step()
        logger.info("epoch %d/%d finished, mean loss %.6f", epoch + 1, args.epochs, train_loss)

        checkpoint_path = os.path.join(args.save_dir, "epoch-{}-ckpt.pt".format(epoch + 1))
        save_checkpoint(
            model, checkpoint_path, epoch=epoch, optimizer=optimizer, lr_scheduler=lr_scheduler
        )
        save_checkpoint(
            model,
            os.path.join(args.save_dir, "latest.pt"),
            epoch=epoch,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
        )
        logger.info("Saved checkpoint to %s", checkpoint_path)


if __name__ == "__main__":
    main()
