"""
ViT Encoder with Projector for LeJEPA.

Uses timm for flexible backbone selection with a configurable MLP projector head.
"""

import torch
import torch.nn as nn
import timm
from torchvision.ops import MLP


class ViTEncoder(nn.Module):
    """
    Vision Transformer encoder with MLP projector for self-supervised learning.
    
    The encoder uses a timm backbone and adds a projector head that maps
    the backbone embeddings to a lower-dimensional space for the SIGReg loss.
    
    Args:
        backbone: Name of the timm model to use (default: "vit_small_patch8_224")
        proj_dim: Output dimension of the projector (default: 128)
        embed_dim: Intermediate embedding dimension from backbone (default: 512)
        proj_hidden: Hidden dimensions for the projector MLP (default: [2048, 2048])
        img_size: Input image size (default: 224)
        drop_path_rate: Stochastic depth rate (default: 0.1)
        pretrained: Whether to use pretrained backbone weights (default: False)
    """
    
    def __init__(
        self,
        backbone: str = "vit_small_patch8_224",
        proj_dim: int = 128,
        embed_dim: int = 512,
        proj_hidden: list = None,
        img_size: int = 224,
        drop_path_rate: float = 0.1,
        pretrained: bool = False,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        
        if proj_hidden is None:
            proj_hidden = [2048, 2048]
        
        # Create backbone
        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=embed_dim,
            drop_path_rate=drop_path_rate,
            img_size=img_size,
        )
        
        # Enable gradient checkpointing if requested
        if gradient_checkpointing:
            self.backbone.set_grad_checkpointing(enable=True)
        
        # MLP projector
        self.proj = MLP(
            embed_dim,
            proj_hidden + [proj_dim],
            norm_layer=nn.BatchNorm1d,
        )
        
        self.embed_dim = embed_dim
        self.proj_dim = proj_dim
    
    def forward(self, x: torch.Tensor) -> tuple:
        """
        Forward pass through encoder and projector.
        
        Args:
            x: Input images of shape (N, V, C, H, W) where:
               N = batch size
               V = number of views
               C = channels
               H, W = spatial dimensions
        
        Returns:
            Tuple of:
                - emb: Backbone embeddings of shape (N*V, embed_dim)
                - proj: Projected representations of shape (V, N, proj_dim)
        """
        N, V = x.shape[:2]
        
        # Flatten batch and views for backbone
        x_flat = x.flatten(0, 1)  # (N*V, C, H, W)
        
        # Get embeddings
        emb = self.backbone(x_flat)  # (N*V, embed_dim)
        
        # Project embeddings
        proj = self.proj(emb)  # (N*V, proj_dim)
        
        # Reshape: (N*V, proj_dim) -> (N, V, proj_dim) -> (V, N, proj_dim)
        proj = proj.reshape(N, V, -1).transpose(0, 1)
        
        return emb, proj
    
    def get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get backbone embeddings without projection.
        
        Args:
            x: Input images of shape (N, V, C, H, W) or (N, C, H, W)
        
        Returns:
            Embeddings of shape (N*V, embed_dim) or (N, embed_dim)
        """
        if x.dim() == 5:
            x = x.flatten(0, 1)
        return self.backbone(x)


def build_encoder(cfg) -> ViTEncoder:
    """
    Build encoder from config.
    
    Args:
        cfg: Configuration object with encoder parameters
    
    Returns:
        Configured ViTEncoder instance
    """
    return ViTEncoder(
        backbone=getattr(cfg, "backbone", "vit_small_patch8_224"),
        proj_dim=getattr(cfg, "proj_dim", 128),
        embed_dim=getattr(cfg, "embed_dim", 512),
        img_size=getattr(cfg, "img_size", 224),
        drop_path_rate=getattr(cfg, "drop_path_rate", 0.1),
        pretrained=getattr(cfg, "pretrained", False),
    )
