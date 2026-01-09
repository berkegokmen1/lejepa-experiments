"""
ImageNet Dataset loader for LeJEPA training.

Supports multi-view augmentation for self-supervised learning with
standard ImageNet train/val/test splits.
"""

import os
from pathlib import Path
from typing import Optional, Tuple, List

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import v2
from torchvision.datasets import ImageFolder


class ImageNetDataset(Dataset):
    """
    ImageNet dataset with multi-view augmentation for self-supervised learning.
    
    Args:
        root: Root directory of ImageNet (containing train/, val/, test/ folders)
        split: Dataset split ('train', 'val', or 'test')
        num_views: Number of augmented views to generate per image (default: 1)
        img_size: Target image size (default: 224)
        augment: Whether to apply augmentations (default: True for train)
    """
    
    def __init__(
        self,
        root: str,
        split: str = "train",
        num_views: int = 1,
        img_size: int = 224,
        augment: Optional[bool] = None,
    ):
        super().__init__()
        
        self.root = Path(root)
        self.split = split
        self.num_views = num_views
        self.img_size = img_size
        
        # Determine split directory
        split_dir = self.root / split
        if not split_dir.exists():
            raise ValueError(f"Split directory not found: {split_dir}")
        
        # Load dataset using ImageFolder
        self.dataset = ImageFolder(str(split_dir))
        self.classes = self.dataset.classes
        self.num_classes = len(self.classes)
        
        # Set augmentation mode
        if augment is None:
            augment = (split == "train")
        
        # ImageNet normalization
        self.normalize = v2.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
        
        # Training augmentations (multi-view SSL style)
        self.train_transform = v2.Compose([
            v2.RandomResizedCrop(img_size, scale=(0.08, 1.0)),
            v2.RandomApply([v2.ColorJitter(0.8, 0.8, 0.8, 0.2)], p=0.8),
            v2.RandomGrayscale(p=0.2),
            v2.RandomApply([v2.GaussianBlur(kernel_size=7, sigma=(0.1, 2.0))]),
            v2.RandomApply([v2.RandomSolarize(threshold=128)], p=0.2),
            v2.RandomHorizontalFlip(),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            self.normalize,
        ])
        
        # Validation/test transforms
        self.eval_transform = v2.Compose([
            v2.Resize(int(img_size * 256 / 224)),  # Resize to standard ratio
            v2.CenterCrop(img_size),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            self.normalize,
        ])
        
        self.transform = self.train_transform if augment else self.eval_transform
        self.augment = augment
    
    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        """
        Get a sample from the dataset.
        
        Args:
            index: Sample index
        
        Returns:
            Tuple of:
                - views: Tensor of shape (V, C, H, W) with V augmented views
                - label: Class label
        """
        img, label = self.dataset[index]
        
        # Convert to RGB if needed
        if img.mode != "RGB":
            img = img.convert("RGB")
        
        # Generate views
        views = torch.stack([self.transform(img) for _ in range(self.num_views)])
        
        return views, label
    
    def __len__(self) -> int:
        return len(self.dataset)


def build_dataloaders(
    data_path: str,
    batch_size: int = 256,
    num_views: int = 4,
    img_size: int = 224,
    num_workers: int = 8,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """
    Build train and validation dataloaders.
    
    Args:
        data_path: Root path to ImageNet dataset
        batch_size: Batch size for training
        num_views: Number of augmented views for training
        img_size: Input image size
        num_workers: Number of data loading workers
        pin_memory: Whether to pin memory for faster GPU transfer
    
    Returns:
        Tuple of (train_loader, val_loader)
    """
    train_dataset = ImageNetDataset(
        root=data_path,
        split="train",
        num_views=num_views,
        img_size=img_size,
        augment=True,
    )
    
    val_dataset = ImageNetDataset(
        root=data_path,
        split="val",
        num_views=1,
        img_size=img_size,
        augment=False,
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size * 2,  # Can use larger batch for eval
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    
    return train_loader, val_loader


def build_viz_loader(
    data_path: str,
    n_images: int = 10,
    img_size: int = 224,
) -> DataLoader:
    """
    Build a deterministic visualization dataloader with first N sorted test images.
    Test folder can be flat (no class subfolders) - just for PCA visualization.
    
    Args:
        data_path: Root path to ImageNet dataset
        n_images: Number of images to include
        img_size: Input image size
    
    Returns:
        DataLoader with first N sorted test images
    """
    from pathlib import Path
    from PIL import Image
    from torchvision.transforms import v2
    
    root = Path(data_path)
    
    # Try test first, fall back to val
    if (root / "test").exists():
        test_dir = root / "test"
    else:
        test_dir = root / "val"
    
    # Get all image files, sorted for determinism
    extensions = {'.jpg', '.jpeg', '.png', '.JPEG', '.JPG', '.PNG'}
    image_paths = sorted([
        p for p in test_dir.rglob("*") 
        if p.suffix in extensions
    ])[:n_images]
    
    # Transform
    transform = v2.Compose([
        v2.Resize(int(img_size * 256 / 224)),
        v2.CenterCrop(img_size),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    class SimpleImageDataset(torch.utils.data.Dataset):
        def __init__(self, paths, transform):
            self.paths = paths
            self.transform = transform
        
        def __getitem__(self, idx):
            img = Image.open(self.paths[idx]).convert("RGB")
            return self.transform(img).unsqueeze(0), 0  # (1, C, H, W), dummy label
        
        def __len__(self):
            return len(self.paths)
    
    dataset = SimpleImageDataset(image_paths, transform)
    
    return DataLoader(
        dataset,
        batch_size=n_images,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=True,
    )
