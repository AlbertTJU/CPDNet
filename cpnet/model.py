"""CPD-Net: Cycle Pixel Difference Network for Crisp Edge Detection.

Architecture (Fig. 1 of the paper):

    stem:        two 3x3 convolutions
    backbone:    four stages of CPDC blocks, channels (C, 2C, 4C, 4C)
    skip:        multi-scale information enhancement module (MSEM) per stage
    decoder:     dual residual connection-based (DRC) decoder, 3 -> 1
    lateral:     ConvNeXt-V2 block on the input image, concatenated with the
                 decoder output before the final 1x1/3x3 prediction head

The model returns an edge probability map in [0, 1] (sigmoid output), as in
the reference implementation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import CPDCBlock

__all__ = ["CPDNet"]


class BaseConv(nn.Module):
    """Conv2d with optional BatchNorm and activation."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        activation=None,
        use_bn=False,
    ):
        super().__init__()
        self.use_bn = use_bn
        self.activation = activation
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride, kernel_size // 2
        )
        self.conv.weight.data.normal_(0, 0.01)
        self.conv.bias.data.zero_()
        # Kept for checkpoint compatibility with the original implementation.
        self.bn = nn.BatchNorm2d(out_channels)
        self.bn.weight.data.fill_(1)
        self.bn.bias.data.zero_()

    def forward(self, x):
        x = self.conv(x)
        if self.use_bn:
            x = self.bn(x)
        if self.activation:
            x = self.activation(x)
        return x


class GRN(nn.Module):
    """Global Response Normalization layer from ConvNeXt-V2."""

    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))

    def forward(self, x):
        gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * nx) + self.beta + x


class ConvNeXtV2Block(nn.Module):
    """ConvNeXt-V2 block used on the lateral input branch."""

    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.grn = GRN(4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)

    def forward(self, x):
        shortcut = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x)
        x = x.permute(0, 3, 1, 2)
        return shortcut + x


class SqueezeExcitation(nn.Module):
    def __init__(self, channel, reduction_ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction_ratio),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction_ratio, channel),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class MSEM(nn.Module):
    """Multi-Scale Information Enhancement Module (Fig. 5, Eq. 2).

    Four parallel branches with dilation rates 1, 2, 3 and 4 capture local and
    long-range context.  The concatenated features are fused by a 1x1
    convolution, re-weighted by squeeze-and-excitation, and added to the input.
    """

    def __init__(self, dim):
        super().__init__()
        self.branch1 = self._make_branch(dim, dilation=1)
        self.branch2 = self._make_branch(dim, dilation=2)
        self.branch3 = self._make_branch(dim, dilation=3)
        self.branch4 = self._make_branch(dim, dilation=4)
        self.conv1x1 = nn.Conv2d(dim, dim, 1, 1, 0)
        self.attn = SqueezeExcitation(dim)

    @staticmethod
    def _make_branch(dim, dilation):
        return nn.Sequential(
            nn.Conv2d(dim, dim // 4, 1, 1, 0),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 4, dim // 4, 3, 1, dilation, dilation=dilation),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        residual = x
        out = torch.cat(
            [self.branch1(x), self.branch2(x), self.branch3(x), self.branch4(x)], dim=1
        )
        out = self.conv1x1(out)
        out = self.attn(out)
        return out + residual


class DownSample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.down = nn.Conv2d(in_channels, in_channels, 3, 2, 1, bias=False)
        self.conv1x1 = nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False)

    def forward(self, x):
        return self.conv1x1(self.down(x))


class UpSample(nn.Module):
    def __init__(self, in_channels, out_channels, scale_factor=2):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1, 1, 0, bias=False)
        self.up = nn.Upsample(scale_factor=scale_factor, mode="bilinear", align_corners=True)

    def forward(self, x):
        return self.up(self.conv(x))


class DRCDecoder(nn.Module):
    """Dual residual connection-based decoder (Fig. 6).

    The inner residual path keeps fine details from the 3x3 branch; the outer
    residual path carries the decoder input around the whole block.
    """

    def __init__(self, in_channels):
        super().__init__()
        self.conv0 = BaseConv(in_channels, in_channels, 3, 1, activation=nn.ReLU(inplace=True), use_bn=True)
        self.conv1 = BaseConv(in_channels, in_channels // 2, 1, 1, activation=nn.ReLU(inplace=True), use_bn=True)
        self.conv2 = BaseConv(in_channels // 2, in_channels // 2, 3, 1, activation=nn.ReLU(inplace=True), use_bn=True)
        self.conv3 = BaseConv(in_channels // 2, in_channels, 1, 1, activation=None, use_bn=True)
        self.conv4 = BaseConv(in_channels, in_channels, 3, 1, use_bn=True)

    def forward(self, x):
        residual = x
        x0 = self.conv0(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = F.relu(x + x0)
        x = self.conv4(x)
        return F.relu(x + residual)


class CPDNet(nn.Module):
    """Cycle Pixel Difference Network.

    Args:
        width: channel width C of the first stage.  The paper's model uses
            C=64, which has 9.75M parameters.
    """

    def __init__(self, width=64):
        super().__init__()
        self.width = width
        self.in_channels = [width, width * 2, width * 4, width * 4]

        self.stem_conv = nn.Sequential(
            nn.Conv2d(3, self.in_channels[0], 3, 1, 1, bias=False),
            nn.Conv2d(self.in_channels[0], self.in_channels[0], 3, 1, 1, bias=False),
        )

        self.stage1 = self._make_layer(self.in_channels[0], 4)
        self.stage2 = self._make_layer(self.in_channels[1], 4)
        self.stage3 = self._make_layer(self.in_channels[2], 4)
        self.stage4 = self._make_layer(self.in_channels[3], 4)

        self.down2 = DownSample(self.in_channels[0], self.in_channels[1])
        self.down3 = DownSample(self.in_channels[1], self.in_channels[2])
        self.down4 = DownSample(self.in_channels[2], self.in_channels[3])

        self.mscm4 = MSEM(self.in_channels[3])
        self.mscm3 = MSEM(self.in_channels[2])
        self.mscm2 = MSEM(self.in_channels[1])
        self.mscm1 = MSEM(self.in_channels[0])

        self.de3 = DRCDecoder(self.in_channels[2])
        self.de2 = DRCDecoder(self.in_channels[1])
        self.de1 = DRCDecoder(self.in_channels[0])

        self.up4 = UpSample(self.in_channels[3], self.in_channels[2])
        self.up3 = UpSample(self.in_channels[2], self.in_channels[1])
        self.up2 = UpSample(self.in_channels[1], self.in_channels[0])

        # Lateral branch: ConvNeXt-V2 block on the input image.
        self.convnext = nn.Sequential(
            BaseConv(3, self.in_channels[0], 3, 1, activation=nn.ReLU(inplace=True), use_bn=True),
            ConvNeXtV2Block(self.in_channels[0]),
        )

        self.output_layer = nn.Sequential(
            BaseConv(2 * self.in_channels[0], self.in_channels[0], 1, 1, activation=nn.ReLU(inplace=True)),
            BaseConv(self.in_channels[0], 1, 3, 1),
        )

    def _make_layer(self, dim, block_nums):
        return nn.Sequential(*[CPDCBlock(dim) for _ in range(block_nums)])

    @staticmethod
    def _match_size(x, reference):
        """Align an upsampled feature map with its skip connection.

        Stride-2 downsampling followed by bilinear upsampling can produce a
        one-pixel mismatch for odd input sizes.  For even sizes this is a no-op.
        """
        if x.shape[-2:] != reference.shape[-2:]:
            x = F.interpolate(x, size=reference.shape[-2:], mode="bilinear", align_corners=True)
        return x

    def forward(self, x):
        lateral = self.convnext(x)

        conv_stem = self.stem_conv(x)
        conv1 = self.stage1(conv_stem)  # C
        conv2 = self.stage2(self.down2(conv1))  # 2C
        conv3 = self.stage3(self.down3(conv2))  # 4C
        conv4 = self.stage4(self.down4(conv3))  # 4C

        mscm4 = self.mscm4(conv4)
        mscm4_up = self._match_size(self.up4(mscm4), conv3)

        mscm3 = self.mscm3(conv3)
        de3 = self.de3(mscm3 + mscm4_up)
        de3_up = self._match_size(self.up3(de3), conv2)

        mscm2 = self.mscm2(conv2)
        de2 = self.de2(mscm2 + de3_up)
        de2_up = self._match_size(self.up2(de2), conv1)

        mscm1 = self.mscm1(conv1)
        de1 = self.de1(mscm1 + de2_up)

        output = self.output_layer(torch.cat([de1, lateral], dim=1))
        return torch.sigmoid(output)

    def convert_to_standard_conv(self):
        """Fold every CPDC layer into a standard convolution (see blocks.py)."""
        for module in self.modules():
            if isinstance(module, CPDCBlock):
                module.convert_to_standard_conv()


if __name__ == "__main__":
    model = CPDNet(width=64)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print("width=64  params={:.3f}M".format(n_params))
    model.eval()
    with torch.no_grad():
        print("output:", tuple(model(torch.randn(1, 3, 320, 480)).shape))
