"""Training and inference loops."""

import os
import time

import numpy as np
import PIL.Image as Image
import scipy.io as sio
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .utils import AverageMeter

__all__ = ["train_one_epoch", "evaluate", "slide_sample"]


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    epoch,
    num_epochs,
    logger=None,
    print_freq=50,
    lr_scheduler=None,
):
    model.train()
    loss_meter = AverageMeter()

    progress = tqdm(loader, desc="Epoch {}/{}".format(epoch + 1, num_epochs))
    for batch_index, data in enumerate(progress):
        images = data["images"].to(device, non_blocking=True)
        labels = data["labels"].to(device, non_blocking=True)

        optimizer.zero_grad()
        preds = model(images)
        loss = criterion(preds, labels)
        loss.backward()
        optimizer.step()

        loss_meter.update(loss.item(), images.size(0))
        progress.set_postfix(loss="{:.4f}".format(loss_meter.avg))

        if logger is not None and print_freq > 0 and batch_index % print_freq == print_freq - 1:
            lr = lr_scheduler.get_last_lr() if lr_scheduler is not None else [optimizer.param_groups[0]["lr"]]
            logger.info(
                "epoch %d/%d  batch %d/%d  loss %.6f  avg_loss %.6f  lr %s",
                epoch + 1,
                num_epochs,
                batch_index + 1,
                len(loader),
                loss_meter.val,
                loss_meter.avg,
                lr,
            )

    return loss_meter.avg


def _forward(model, images, sliding_window, crop_size, stride):
    if sliding_window:
        return slide_sample(model, images, crop_size=crop_size, stride=stride)
    return model(images)


@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    save_dir=None,
    logger=None,
    multi_scale=False,
    sliding_window=False,
    crop_size=(320, 320),
    stride=(240, 240),
):
    """Run inference and write PNG/MAT predictions under ``save_dir``.

    Returns a dict with average FPS and average time per image.
    """
    model.eval()
    if loader.batch_size != 1:
        raise ValueError("evaluate() expects batch_size=1")

    png_dir = mat_dir = None
    if save_dir is not None:
        png_dir = os.path.join(save_dir, "png")
        mat_dir = os.path.join(save_dir, "mat")
        os.makedirs(png_dir, exist_ok=True)
        os.makedirs(mat_dir, exist_ok=True)

    names = getattr(loader.dataset, "names", None)
    total_time = 0.0
    total_images = 0

    for batch_index, data in enumerate(tqdm(loader, desc="Inference")):
        images = data["images"].to(device, non_blocking=True)
        height, width = images.shape[2:]

        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.time()

        preds = _forward(model, images, sliding_window, crop_size, stride)
        if multi_scale:
            images_2x = F.interpolate(images, scale_factor=2, mode="bilinear", align_corners=True)
            images_half = F.interpolate(images, scale_factor=0.5, mode="bilinear", align_corners=True)
            preds_2x = _forward(model, images_2x, sliding_window, crop_size, stride)
            preds_half = _forward(model, images_half, sliding_window, crop_size, stride)
            preds = (
                preds
                + F.interpolate(preds_2x, size=(height, width), mode="bilinear", align_corners=True)
                + F.interpolate(preds_half, size=(height, width), mode="bilinear", align_corners=True)
            ) / 3.0

        if device.type == "cuda":
            torch.cuda.synchronize()
        duration = time.time() - start

        total_time += duration
        total_images += 1

        pred = preds.detach().cpu().numpy().squeeze()
        name = names[batch_index] if names is not None else str(batch_index).zfill(3)
        if mat_dir is not None:
            sio.savemat(os.path.join(mat_dir, "{}.mat".format(name)), {"result": pred})
        if png_dir is not None:
            Image.fromarray((pred * 255).astype(np.uint8)).save(
                os.path.join(png_dir, "{}.png".format(name))
            )

    avg_time = total_time / max(total_images, 1)
    fps = total_images / max(total_time, 1e-9)
    if logger is not None:
        logger.info("inference: %d images, %.4f s/image, %.2f FPS", total_images, avg_time, fps)
    return {"fps": fps, "avg_time": avg_time, "num_images": total_images}


@torch.no_grad()
def slide_sample(model, inputs, crop_size=(320, 320), stride=(240, 240)):
    """Sliding-window inference with overlapping crops.

    Args:
        inputs: tensor of shape (N, C, H, W).
        crop_size: (height, width) of each window.
        stride: (height, width) step between windows.
    """
    h_stride, w_stride = stride
    h_crop, w_crop = crop_size

    batch_size, _, h_img, w_img = inputs.size()
    out_channels = 1

    h_grids = max(h_img - h_crop + h_stride - 1, 0) // h_stride + 1
    w_grids = max(w_img - w_crop + w_stride - 1, 0) // w_stride + 1

    preds = inputs.new_zeros((batch_size, out_channels, h_img, w_img))
    count_mat = inputs.new_zeros((batch_size, 1, h_img, w_img))

    for h_idx in range(h_grids):
        for w_idx in range(w_grids):
            y1 = h_idx * h_stride
            x1 = w_idx * w_stride
            y2 = min(y1 + h_crop, h_img)
            x2 = min(x1 + w_crop, w_img)
            # Shift the last window backwards so that it stays inside the image.
            y1 = max(y2 - h_crop, 0)
            x1 = max(x2 - w_crop, 0)

            crop = inputs[:, :, y1:y2, x1:x2]
            preds += F.pad(
                model(crop),
                (int(x1), int(preds.shape[3] - x2), int(y1), int(preds.shape[2] - y2)),
            )
            count_mat[:, :, y1:y2, x1:x2] += 1

    if (count_mat == 0).any():
        raise RuntimeError("Sliding-window inference left uncovered pixels")
    return preds / count_mat
