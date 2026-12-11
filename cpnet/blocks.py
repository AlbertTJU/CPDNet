"""Cycle pixel difference convolutions and the CPDC building block.

CPD-Net computes pixel differences along four directions:

    d   diagonal (CPDC_d)
    v   vertical (CPDC_v)
    h   horizontal (CPDC_h)
    c   cross    (CPDC_c)

Each operator is an ordinary 3x3 convolution whose kernel is derived from a
learnable 3x3 template.  Because the derived kernel is a linear function of the
template, a trained CPDC layer can later be folded into a single standard
convolution with ``convert_to_standard_conv``.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["Conv2d_v", "Conv2d_h", "Conv2d_c", "Conv2d_d", "ConvFac", "CPDCBlock"]


class _PixelDifferenceConv2d(nn.Module):
    """Base class for a 3x3 convolution with a derived pixel-difference kernel."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = False,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias
        )

    def get_weight(self):
        raise NotImplementedError


class Conv2d_v(_PixelDifferenceConv2d):
    """Vertical cycle pixel difference: I(x) - I(x shifted along the columns)."""

    def get_weight(self):
        weight = self.conv.weight
        shape = weight.shape
        weight = weight.reshape(shape[0], shape[1], -1)
        weight = weight - weight[:, :, [6, 7, 8, 0, 1, 2, 3, 4, 5]]
        return weight.reshape(shape), self.conv.bias


class Conv2d_h(_PixelDifferenceConv2d):
    """Horizontal cycle pixel difference: I(x) - I(x shifted along the rows)."""

    def get_weight(self):
        weight = self.conv.weight
        shape = weight.shape
        weight = weight.reshape(shape[0], shape[1], -1)
        weight = weight - weight[:, :, [2, 0, 1, 5, 3, 4, 8, 6, 7]]
        return weight.reshape(shape), self.conv.bias


class Conv2d_c(_PixelDifferenceConv2d):
    """Cross pixel difference (center plus the four edge neighbours)."""

    def get_weight(self):
        weight = self.conv.weight
        shape = weight.shape
        weight = weight.reshape(shape[0], shape[1], -1).clone()
        weight[:, :, [1, 3, 5, 7]] = weight[:, :, [1, 3, 5, 7]] - weight[:, :, [7, 5, 4, 4]]
        weight[:, :, [4]] = 2 * weight[:, :, [4]] - weight[:, :, [3]] - weight[:, :, [1]]
        weight[:, :, [0, 2, 6, 8]] = 0
        return weight.reshape(shape), self.conv.bias


class Conv2d_d(_PixelDifferenceConv2d):
    """Diagonal pixel difference (center plus the four corner neighbours)."""

    def get_weight(self):
        weight = self.conv.weight
        shape = weight.shape
        weight = weight.reshape(shape[0], shape[1], -1).clone()
        weight[:, :, [0, 2, 4, 6]] = weight[:, :, [0, 2, 4, 6]] - weight[:, :, [8, 6, 4, 4]]
        weight[:, :, [4]] = 2 * weight[:, :, [4]] - weight[:, :, [0]] - weight[:, :, [2]]
        weight[:, :, [1, 3, 5, 7]] = 0
        return weight.reshape(shape), self.conv.bias


class ConvFac(nn.Module):
    """Convolution wrapper that optionally folds into a standard convolution.

    Once :meth:`convert_to_standard_conv` is called, inference uses a regular
    ``nn.Conv2d`` with the same effective kernel.
    """

    def __init__(
        self,
        op_type,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.padding = padding
        self.groups = groups
        self.op_type = op_type(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )
        self.standard_conv = None

    def forward(self, x):
        if self.standard_conv is None:
            weight, bias = self.op_type.get_weight()
            return F.conv2d(
                x,
                weight=weight,
                bias=bias,
                stride=self.stride,
                padding=self.padding,
                groups=self.groups,
            )
        return self.standard_conv(x)

    def convert_to_standard_conv(self):
        """Materialise the derived kernel as a regular convolution (inference only)."""
        if self.standard_conv is not None:
            return
        weight, bias = self.op_type.get_weight()
        conv = nn.Conv2d(
            self.in_channels,
            self.out_channels,
            weight.size(2),
            stride=self.stride,
            padding=self.padding,
            groups=self.groups,
            bias=bias is not None,
        )
        conv.weight.data.copy_(weight)
        if bias is not None:
            conv.bias.data.copy_(bias)
        self.standard_conv = conv


class CPDCBlock(nn.Module):
    """Building block of the backbone (Fig. 4 in the paper).

    Four pixel-difference branches are computed in parallel, each producing
    ``C / 4`` channels.  The branches are concatenated, fused by a 3x3 and a
    1x1 convolution, and added to the input through a skip connection.
    """

    def __init__(self, in_channels: int):
        super().__init__()
        # Attribute names are part of the released checkpoints: keep them fixed.
        self.conv_d = self._make_branch(Conv2d_d, in_channels)
        self.conv_v = self._make_branch(Conv2d_v, in_channels)
        self.conv_h = self._make_branch(Conv2d_h, in_channels)
        self.conv_c = self._make_branch(Conv2d_c, in_channels)

        self.conv3x3 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(True),
        )
        self.conv1x1 = nn.Conv2d(in_channels, in_channels, 1, 1, 0)
        self._init_weights()

    @staticmethod
    def _make_branch(op_type, in_channels: int) -> nn.Sequential:
        out_channels = in_channels // 4
        return nn.Sequential(
            ConvFac(op_type, in_channels, out_channels, 3, 1, 1, groups=out_channels),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),
        )

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5))
                if module.bias is not None:
                    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(module.weight)
                    bound = 1 / math.sqrt(fan_in)
                    nn.init.uniform_(module.bias, -bound, bound)

    def forward(self, x):
        residual = x
        x_d = self.conv_d(x)
        x_v = self.conv_v(x)
        x_h = self.conv_h(x)
        x_c = self.conv_c(x)

        x = torch.cat([x_d, x_v, x_h, x_c], dim=1)
        x = self.conv3x3(x)
        x = self.conv1x1(x)
        return x + residual

    def convert_to_standard_conv(self):
        for module in self.modules():
            if isinstance(module, ConvFac):
                module.convert_to_standard_conv()
