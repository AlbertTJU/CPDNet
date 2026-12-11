"""Logging, checkpoint and model utilities."""

import logging
import os
import os.path as osp

import torch

__all__ = [
    "AverageMeter",
    "count_parameters",
    "get_logger",
    "load_checkpoint",
    "save_checkpoint",
    "unwrap_model",
]


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)


def count_parameters(model):
    """Number of trainable parameters in millions."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6


def get_logger(filename, name=None, verbosity=1):
    level = {0: logging.DEBUG, 1: logging.INFO, 2: logging.WARNING}[verbosity]
    logger = logging.getLogger(name or filename)
    logger.setLevel(level)
    logger.propagate = False

    # Avoid duplicated handlers when a logger is created twice in one process.
    for handler in list(logger.handlers):
        logger.removeHandler(handler)

    formatter = logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s")

    directory = osp.dirname(osp.abspath(filename))
    if directory:
        os.makedirs(directory, exist_ok=True)
    file_handler = logging.FileHandler(filename, "w")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger


def unwrap_model(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def _clean_state_dict(state_dict):
    cleaned = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module."):]
        # Legacy checkpoints were saved after CPDC folding and therefore contain
        # both the learnable template and the folded standard convolution.
        # The template weights are always present, so the folded copy can be
        # dropped and the model reloaded without conversion.
        if ".standard_conv." in key:
            continue
        cleaned[key] = value
    return cleaned


def save_checkpoint(model, path, epoch=None, optimizer=None, lr_scheduler=None):
    checkpoint = {"model": unwrap_model(model).state_dict()}
    if epoch is not None:
        checkpoint["epoch"] = epoch
    if optimizer is not None:
        checkpoint["opt"] = optimizer.state_dict()
    if lr_scheduler is not None:
        checkpoint["lr_scheduler"] = lr_scheduler.state_dict()
    directory = osp.dirname(osp.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    torch.save(checkpoint, path)


def load_checkpoint(model, path, strict=True, map_location="cpu"):
    """Load a checkpoint saved by :func:`save_checkpoint` or by the original code."""
    if not osp.isfile(path):
        raise FileNotFoundError("Checkpoint not found: {}".format(path))
    checkpoint = torch.load(path, map_location=map_location)
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
    state_dict = _clean_state_dict(state_dict)
    target = model.module if isinstance(model, torch.nn.DataParallel) else model
    target.load_state_dict(state_dict, strict=strict)
    return checkpoint
