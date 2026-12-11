#!/usr/bin/env python
"""Lightweight sanity checks that do not need any dataset.

Run with:
    python tests/smoke_test.py
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cpnet.blocks import CPDCBlock  # noqa: E402
from cpnet.losses import HybridFocalLoss  # noqa: E402
from cpnet.model import CPDNet  # noqa: E402


def check(name, condition):
    if not condition:
        raise AssertionError(name)
    print("ok -", name)


def main():
    model = CPDNet()
    params = sum(p.numel() for p in model.parameters()) / 1e6
    check("model has 9.750M parameters", abs(params - 9.750) < 0.01)

    model = CPDNet().eval()
    with torch.no_grad():
        output = model(torch.randn(1, 3, 64, 64))
    check("even-size forward pass", tuple(output.shape) == (1, 1, 64, 64))
    check("output is a probability map", float(output.min()) >= 0.0 and float(output.max()) <= 1.0)

    with torch.no_grad():
        output = model(torch.randn(1, 3, 321, 481))
    check("odd-size forward pass", tuple(output.shape) == (1, 1, 321, 481))

    block = CPDCBlock(16).eval()
    x = torch.randn(1, 16, 32, 32)
    with torch.no_grad():
        before = block(x)
    block.convert_to_standard_conv()
    with torch.no_grad():
        after = block(x)
    check("CPDC folds into a standard convolution", torch.allclose(before, after, atol=1e-5))

    preds = torch.rand(2, 1, 32, 32)
    labels = (torch.rand(2, 1, 32, 32) > 0.9).float()
    hfl = HybridFocalLoss()(preds, labels)
    check("HFL is finite", torch.isfinite(hfl).item())

    print("\nAll smoke tests passed.")


if __name__ == "__main__":
    main()
