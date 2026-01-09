"""
Checkpoint utilities for saving and loading training state.
"""

import os
from pathlib import Path
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler


def save_checkpoint(
    output_dir: str,
    epoch: int,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: Optional[_LRScheduler] = None,
    probe: Optional[nn.Module] = None,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    best_acc: float = 0.0,
    is_best: bool = False,
    accelerator=None,
    **kwargs,
) -> str:
    """
    Save training checkpoint.
    
    Args:
        output_dir: Directory to save checkpoints
        epoch: Current epoch number
        model: Model to save
        optimizer: Optimizer state
        scheduler: Optional learning rate scheduler
        probe: Optional linear probe model
        scaler: Optional gradient scaler for mixed precision
        best_acc: Best validation accuracy so far
        is_best: Whether this is the best checkpoint
        accelerator: Optional Accelerate accelerator for unwrapping
        **kwargs: Additional items to save
    
    Returns:
        Path to saved checkpoint
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Unwrap model if using accelerator
    if accelerator is not None:
        model_state = accelerator.unwrap_model(model).state_dict()
        if probe is not None:
            probe_state = accelerator.unwrap_model(probe).state_dict()
        else:
            probe_state = None
    else:
        model_state = model.state_dict()
        probe_state = probe.state_dict() if probe is not None else None
    
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model_state,
        "optimizer_state_dict": optimizer.state_dict(),
        "best_acc": best_acc,
    }
    
    if scheduler is not None:
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()
    
    if probe_state is not None:
        checkpoint["probe_state_dict"] = probe_state
    
    if scaler is not None:
        checkpoint["scaler_state_dict"] = scaler.state_dict()
    
    # Add any extra items
    checkpoint.update(kwargs)
    
    # Save regular checkpoint
    ckpt_path = output_dir / f"checkpoint_epoch_{epoch:04d}.pt"
    torch.save(checkpoint, ckpt_path)
    
    # Save latest checkpoint (for easy resume)
    latest_path = output_dir / "checkpoint_latest.pt"
    torch.save(checkpoint, latest_path)
    
    # Save best checkpoint if applicable
    if is_best:
        best_path = output_dir / "checkpoint_best.pt"
        torch.save(checkpoint, best_path)
    
    return str(ckpt_path)


def load_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    optimizer: Optional[Optimizer] = None,
    scheduler: Optional[_LRScheduler] = None,
    probe: Optional[nn.Module] = None,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    strict: bool = True,
    map_location: str = "cpu",
) -> Dict[str, Any]:
    """
    Load training checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        model: Model to load state into
        optimizer: Optional optimizer to restore
        scheduler: Optional scheduler to restore
        probe: Optional probe model to restore
        scaler: Optional gradient scaler to restore
        strict: Whether to strictly enforce state dict matching
        map_location: Device to map tensors to
    
    Returns:
        Dictionary with checkpoint metadata (epoch, best_acc, etc.)
    """
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    
    # Load model state
    model.load_state_dict(checkpoint["model_state_dict"], strict=strict)
    
    # Load optimizer state
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    
    # Load scheduler state
    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    
    # Load probe state
    if probe is not None and "probe_state_dict" in checkpoint:
        probe.load_state_dict(checkpoint["probe_state_dict"], strict=strict)
    
    # Load scaler state
    if scaler is not None and "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    
    return {
        "epoch": checkpoint.get("epoch", 0),
        "best_acc": checkpoint.get("best_acc", 0.0),
    }


def get_latest_checkpoint(output_dir: str) -> Optional[str]:
    """
    Find the latest checkpoint in the output directory.
    
    Args:
        output_dir: Directory to search for checkpoints
    
    Returns:
        Path to latest checkpoint, or None if not found
    """
    output_dir = Path(output_dir)
    
    # First check for explicit latest checkpoint
    latest_path = output_dir / "checkpoint_latest.pt"
    if latest_path.exists():
        return str(latest_path)
    
    # Otherwise find the highest epoch checkpoint
    checkpoints = list(output_dir.glob("checkpoint_epoch_*.pt"))
    if not checkpoints:
        return None
    
    # Sort by epoch number
    checkpoints.sort(key=lambda p: int(p.stem.split("_")[-1]))
    return str(checkpoints[-1])
