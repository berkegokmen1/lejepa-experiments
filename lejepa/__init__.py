# LeJEPA: Minimal Self-Supervised Learning
# Based on: https://arxiv.org/abs/2511.08544

from .models import ViTEncoder, SIGReg
from .data import ImageNetDataset

__version__ = "0.1.0"
__all__ = ["ViTEncoder", "SIGReg", "ImageNetDataset"]
