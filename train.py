"""
LeJEPA Training Script with Multi-GPU Support via HuggingFace Accelerate.

Based on: LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics
https://arxiv.org/abs/2511.08544

Usage:
    Single GPU:
        python train.py --config-path=configs --config-name=default
    
    Multi-GPU (after running `accelerate config`):
        accelerate launch train.py --config-path=configs --config-name=default
"""

import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

import hydra
from omegaconf import DictConfig, OmegaConf
import wandb
import tqdm

from accelerate import Accelerator
from accelerate.utils import set_seed

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from lejepa.models import ViTEncoder, SIGReg
from lejepa.models.sigreg import InvarianceLoss
from lejepa.data import ImageNetDataset, build_viz_loader
from lejepa.data.imagenet import build_dataloaders
from lejepa.utils import save_checkpoint, load_checkpoint, get_latest_checkpoint, log_pca_visualizations


def create_scheduler(optimizer, warmup_steps: int, total_steps: int, min_lr: float = 1e-6):
    """Create learning rate scheduler with warmup and cosine decay."""
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=0.01,
        total_iters=warmup_steps,
    )
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=total_steps - warmup_steps,
        eta_min=min_lr,
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_steps],
    )
    return scheduler


@hydra.main(version_base=None, config_path="configs", config_name="default")
def main(cfg: DictConfig):
    """Main training function."""
    
    # Initialize Accelerator
    accelerator = Accelerator(
        mixed_precision="bf16" if cfg.get("mixed_precision", True) else "no",
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 1),
    )
    
    # Set seed for reproducibility
    set_seed(cfg.get("seed", 42))
    
    # Initialize wandb on main process only
    if accelerator.is_main_process:
        wandb.init(
            project=cfg.get("wandb_project", "LeJEPA"),
            name=cfg.get("run_name", None),
            config=OmegaConf.to_container(cfg, resolve=True),
        )
    
    # Wait for all processes to sync after wandb init
    accelerator.wait_for_everyone()
    
    # Print config
    if accelerator.is_main_process:
        print("=" * 60)
        print("LeJEPA Training")
        print("=" * 60)
        print(OmegaConf.to_yaml(cfg))
        print("=" * 60)
    
    # Build dataloaders
    train_loader, val_loader = build_dataloaders(
        data_path=cfg.data_path,
        batch_size=cfg.bs,
        num_views=cfg.V,
        img_size=cfg.get("img_size", 224),
        num_workers=cfg.get("num_workers", 8),
    )
    
    # Build visualization loader (first N deterministic test images for PCA)
    viz_loader = build_viz_loader(
        data_path=cfg.data_path,
        n_images=cfg.get("n_vis_images", 10),
        img_size=cfg.get("img_size", 224),
    )
    
    # Build model
    net = ViTEncoder(
        backbone=cfg.get("backbone", "vit_small_patch8_224"),
        proj_dim=cfg.proj_dim,
        embed_dim=cfg.get("embed_dim", 512),
        img_size=cfg.get("img_size", 224),
        pretrained=cfg.get("pretrained", False),
        gradient_checkpointing=cfg.get("gradient_checkpointing", False),
    )
    
    # Build online linear probe
    num_classes = train_loader.dataset.num_classes
    probe = nn.Sequential(
        nn.LayerNorm(cfg.get("embed_dim", 512)),
        nn.Linear(cfg.get("embed_dim", 512), num_classes),
    )
    
    # Build loss functions
    sigreg = SIGReg(
        knots=cfg.get("sigreg_knots", 17),
        n_projections=cfg.get("sigreg_projections", 256),
    )
    invariance = InvarianceLoss()
    
    # Optimizer with separate param groups
    optimizer = torch.optim.AdamW([
        {"params": net.parameters(), "lr": cfg.lr, "weight_decay": cfg.get("weight_decay", 5e-2)},
        {"params": probe.parameters(), "lr": cfg.get("probe_lr", 1e-3), "weight_decay": 1e-7},
    ])
    
    # Learning rate scheduler
    total_steps = len(train_loader) * cfg.epochs
    warmup_steps = cfg.get("warmup_epochs", 1) * len(train_loader)
    scheduler = create_scheduler(
        optimizer,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        min_lr=cfg.get("min_lr", 1e-6),
    )
    
    # Prepare for distributed training
    net, probe, sigreg, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
        net, probe, sigreg, optimizer, train_loader, val_loader, scheduler
    )
    
    # Resume from checkpoint if specified
    start_epoch = 0
    best_acc = 0.0
    
    output_dir = Path(cfg.get("output_dir", "./outputs"))
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if cfg.get("resume_from"):
        resume_path = cfg.resume_from
    elif cfg.get("auto_resume", True):
        resume_path = get_latest_checkpoint(output_dir)
    else:
        resume_path = None
    
    if resume_path and Path(resume_path).exists():
        if accelerator.is_main_process:
            print(f"Resuming from checkpoint: {resume_path}")
        
        # Load checkpoint on unwrapped model
        checkpoint_info = load_checkpoint(
            resume_path,
            accelerator.unwrap_model(net),
            optimizer,
            scheduler,
            probe=accelerator.unwrap_model(probe),
        )
        start_epoch = checkpoint_info["epoch"] + 1
        best_acc = checkpoint_info["best_acc"]
    
    # Sync before training
    accelerator.wait_for_everyone()
    
    if accelerator.is_main_process:
        print("Starting training...")
    
    # Training loop
    for epoch in range(start_epoch, cfg.epochs):
        # Training
        net.train()
        probe.train()
        
        train_metrics = {
            "probe_loss": 0.0,
            "lejepa_loss": 0.0,
            "sigreg_loss": 0.0,
            "inv_loss": 0.0,
        }
        num_batches = 0
        
        progress_bar = tqdm.tqdm(
            train_loader,
            desc=f"Epoch {epoch+1}/{cfg.epochs}",
            disable=not accelerator.is_main_process,
        )
                
        for batch_idx, (views, labels) in enumerate(progress_bar):
            with accelerator.accumulate(net, probe):
                # Forward pass
                emb, proj = net(views)
                
                # LeJEPA losses
                inv_loss = (proj.mean(0) - proj).square().mean()
                sigreg_loss = sigreg(proj)
                lejepa_loss = sigreg_loss * cfg.lamb + inv_loss * (1 - cfg.lamb)
                
                # Online probe loss
                labels_repeated = labels.repeat_interleave(cfg.V)
                probe_logits = probe(emb.detach())
                probe_loss = F.cross_entropy(probe_logits, labels_repeated)
                
                # Total loss
                loss = lejepa_loss + probe_loss
                
                # Backward pass
                accelerator.backward(loss)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            
            # Accumulate metrics
            train_metrics["probe_loss"] += probe_loss.item()
            train_metrics["lejepa_loss"] += lejepa_loss.item()
            train_metrics["sigreg_loss"] += sigreg_loss.item()
            train_metrics["inv_loss"] += inv_loss.item()
            num_batches += 1
            
            # Update progress bar
            progress_bar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "lr": f"{scheduler.get_last_lr()[0]:.2e}",
            })
            
            # Log to wandb
            if accelerator.is_main_process and batch_idx % cfg.get("log_every", 50) == 0:
                wandb.log({
                    "train/probe_loss": probe_loss.item(),
                    "train/lejepa_loss": lejepa_loss.item(),
                    "train/sigreg_loss": sigreg_loss.item(),
                    "train/inv_loss": inv_loss.item(),
                    "train/lr": scheduler.get_last_lr()[0],
                    "train/step": epoch * len(train_loader) + batch_idx,
                })
            
            # Early eval after first step for quick debugging
            if epoch == 0 and batch_idx == 0 and cfg.get("early_eval", True):
                if accelerator.is_main_process:
                    print("\n[Early eval] Running quick validation after first step...")
                net.eval()
                probe.eval()
                with torch.inference_mode():
                    early_correct = 0
                    early_total = 0
                    for ev_idx, (ev_views, ev_labels) in enumerate(val_loader):
                        if ev_idx >= 5:  # Only 5 batches for quick check
                            break
                        ev_emb, _ = net(ev_views)
                        ev_logits = probe(ev_emb)
                        ev_preds = ev_logits.argmax(dim=1)
                        ev_preds, ev_labels = accelerator.gather_for_metrics((ev_preds, ev_labels))
                        early_correct += (ev_preds == ev_labels).sum().item()
                        early_total += ev_labels.size(0)
                    early_acc = early_correct / early_total if early_total > 0 else 0.0
                    if accelerator.is_main_process:
                        print(f"[Early eval] Accuracy on 5 batches: {early_acc*100:.2f}%")
                        wandb.log({"val/early_accuracy": early_acc, "train/step": 0})
                        
                        # Log PCA visualizations for early eval
                        log_pca_visualizations(
                            model=net,
                            dataloader=viz_loader,
                            accelerator=accelerator,
                            epoch=-1,  # Use -1 to indicate early eval
                            n_images=cfg.get("n_vis_images", 10),
                            img_size=cfg.get("img_size", 224),
                        )
                net.train()
                probe.train()
        
        # Average training metrics
        for key in train_metrics:
            train_metrics[key] /= num_batches
        
        # Validation
        net.eval()
        probe.eval()
        
        correct = 0
        total = 0
        
        with torch.inference_mode():
            for views, labels in tqdm.tqdm(
                val_loader,
                desc="Validation",
                disable=not accelerator.is_main_process,
            ):
                # Get embeddings (use forward to avoid DDP issues)
                emb, _ = net(views)
                logits = probe(emb)
                preds = logits.argmax(dim=1)
                
                # Gather predictions from all processes
                preds, labels = accelerator.gather_for_metrics((preds, labels))
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        
        val_acc = correct / total if total > 0 else 0.0
        is_best = val_acc > best_acc
        if is_best:
            best_acc = val_acc
        
        # Log epoch metrics
        if accelerator.is_main_process:
            print(f"\nEpoch {epoch+1}/{cfg.epochs}")
            print(f"  Train - LeJEPA: {train_metrics['lejepa_loss']:.4f}, Probe: {train_metrics['probe_loss']:.4f}")
            print(f"  Val Accuracy: {val_acc*100:.2f}% (Best: {best_acc*100:.2f}%)")
            
            wandb.log({
                "epoch": epoch + 1,
                "train/epoch_probe_loss": train_metrics["probe_loss"],
                "train/epoch_lejepa_loss": train_metrics["lejepa_loss"],
                "train/epoch_sigreg_loss": train_metrics["sigreg_loss"],
                "train/epoch_inv_loss": train_metrics["inv_loss"],
                "val/accuracy": val_acc,
                "val/best_accuracy": best_acc,
            })
            
            # Log PCA visualizations (uses deterministic test images)
            log_pca_visualizations(
                model=net,
                dataloader=viz_loader,
                accelerator=accelerator,
                epoch=epoch,
                n_images=cfg.get("n_vis_images", 10),
                img_size=cfg.get("img_size", 224),
            )
        
        # Save checkpoint
        if accelerator.is_main_process:
            save_every = cfg.get("save_every", 10)
            if (epoch + 1) % save_every == 0 or is_best or (epoch + 1) == cfg.epochs:
                ckpt_path = save_checkpoint(
                    output_dir=output_dir,
                    epoch=epoch,
                    model=net,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    probe=probe,
                    best_acc=best_acc,
                    is_best=is_best,
                    accelerator=accelerator,
                    config=OmegaConf.to_container(cfg, resolve=True),
                )
                print(f"  Saved checkpoint: {ckpt_path}")
    
    # Finish
    if accelerator.is_main_process:
        print("\n" + "=" * 60)
        print(f"Training complete! Best accuracy: {best_acc*100:.2f}%")
        print("=" * 60)
        wandb.finish()


if __name__ == "__main__":
    main()
