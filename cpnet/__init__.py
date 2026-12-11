"""CPD-Net: Cycle Pixel Difference Network for Crisp Edge Detection."""

from .blocks import CPDCBlock
from .model import CPDNet

__version__ = "0.1.0"
__all__ = ["CPDNet", "CPDCBlock"]
