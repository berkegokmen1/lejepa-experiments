"""
PCA visualization utilities for LeJEPA feature inspection.
"""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image


def get_patch_features(model, images: torch.Tensor) -> torch.Tensor:
    """
    Extract patch-level features from ViT backbone.
    
    Args:
        model: ViTEncoder model (unwrapped)
        images: Input images (N, C, H, W)
    
    Returns:
        Patch features (N, num_patches, embed_dim)
    """
    backbone = model.backbone
    
    # Get patch embeddings before the head
    x = backbone.patch_embed(images)
    x = backbone._pos_embed(x)
    x = backbone.patch_drop(x)
    x = backbone.norm_pre(x)
    x = backbone.blocks(x)
    x = backbone.norm(x)
    
    # Remove CLS token if present
    if hasattr(backbone, 'num_prefix_tokens') and backbone.num_prefix_tokens > 0:
        x = x[:, backbone.num_prefix_tokens:]
    
    return x


def pca_features(features: torch.Tensor, n_components: int = 3) -> torch.Tensor:
    """
    Apply PCA to reduce features to n_components.
    
    Args:
        features: (N, num_patches, D) patch features
        n_components: Number of PCA components (default 3 for RGB)
    
    Returns:
        PCA-reduced features (N, num_patches, n_components)
    """
    N, P, D = features.shape
    
    # Flatten for PCA
    flat = features.reshape(-1, D).float()
    
    # Center
    mean = flat.mean(dim=0, keepdim=True)
    centered = flat - mean
    
    # Compute covariance and eigenvectors
    cov = centered.T @ centered / (centered.shape[0] - 1)
    _, _, V = torch.linalg.svd(cov)
    
    # Project onto top components
    components = V[:n_components].T
    projected = centered @ components
    
    # Normalize to [0, 1] for visualization
    projected = projected.reshape(N, P, n_components)
    for i in range(n_components):
        pmin = projected[..., i].min()
        pmax = projected[..., i].max()
        if pmax > pmin:
            projected[..., i] = (projected[..., i] - pmin) / (pmax - pmin)
    
    return projected


def create_pca_visualization(
    model,
    images: torch.Tensor,
    img_size: int = 224,
    patch_size: int = 8,
) -> list:
    """
    Create PCA visualizations for a batch of images.
    
    Args:
        model: ViTEncoder model (unwrapped)
        images: Input images (N, C, H, W) normalized
        img_size: Original image size
        patch_size: ViT patch size
    
    Returns:
        List of PIL images with original and PCA side by side
    """
    device = images.device
    N = images.shape[0]
    
    # Get patch features
    with torch.inference_mode():
        patch_feats = get_patch_features(model, images)
    
    # Apply PCA
    pca_feats = pca_features(patch_feats, n_components=3)
    
    # Reshape to spatial grid
    grid_size = img_size // patch_size
    pca_maps = pca_feats.reshape(N, grid_size, grid_size, 3)
    
    # Upscale to original resolution
    pca_maps = pca_maps.permute(0, 3, 1, 2)  # (N, 3, H, W)
    pca_maps = F.interpolate(pca_maps, size=(img_size, img_size), mode='bilinear', align_corners=False)
    
    # Denormalize original images for visualization
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    orig_imgs = images * std + mean
    orig_imgs = orig_imgs.clamp(0, 1)
    
    # Create side-by-side visualizations
    results = []
    for i in range(N):
        orig = (orig_imgs[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        pca = (pca_maps[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        
        # Concatenate side by side
        combined = np.concatenate([orig, pca], axis=1)
        results.append(Image.fromarray(combined))
    
    return results


def log_pca_visualizations(
    model,
    dataloader,
    accelerator,
    epoch: int,
    n_images: int = 10,
    img_size: int = 224,
    patch_size: int = 8,
):
    """
    Log PCA visualizations to wandb.
    
    Args:
        model: ViTEncoder (wrapped by accelerator)
        dataloader: Validation dataloader
        accelerator: Accelerator instance
        epoch: Current epoch
        n_images: Number of images to visualize
        img_size: Image size
        patch_size: Patch size
    """
    import wandb
    
    if not accelerator.is_main_process:
        return
    
    # Get unwrapped model
    unwrapped = accelerator.unwrap_model(model)
    unwrapped.eval()
    
    # Collect first n_images
    images_collected = []
    labels_collected = []
    
    for views, labels in dataloader:
        # views is (N, 1, C, H, W) for val
        imgs = views.squeeze(1) if views.dim() == 5 else views
        
        for i in range(imgs.shape[0]):
            if len(images_collected) < n_images:
                images_collected.append(imgs[i:i+1])
                labels_collected.append(labels[i].item())
        
        if len(images_collected) >= n_images:
            break
    
    if not images_collected:
        return
    
    # Stack images and move to model device
    images = torch.cat(images_collected, dim=0)
    device = next(unwrapped.parameters()).device
    images = images.to(device)
    
    # Determine patch size from model
    if hasattr(unwrapped.backbone, 'patch_embed'):
        ps = unwrapped.backbone.patch_embed.patch_size
        patch_size = ps[0] if isinstance(ps, tuple) else ps
    
    # Create visualizations
    vis_images = create_pca_visualization(
        unwrapped,
        images,
        img_size=img_size,
        patch_size=patch_size,
    )
    
    # Log to wandb
    wandb_images = [wandb.Image(img, caption=f"class_{labels_collected[i]}") for i, img in enumerate(vis_images)]
    wandb.log({
        "val/pca_features": wandb_images,
        "epoch": epoch + 1,
    })
