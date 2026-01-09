"""
SIGReg: Statistical Independence via Gaussian Regularization
Core component of LeJEPA for preventing representation collapse.

Based on: LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics
https://arxiv.org/abs/2511.08544
"""

import torch
import torch.nn as nn


class SIGReg(nn.Module):
    """
    SIGReg (Statistical Independence via Gaussian Regularization) loss.
    
    Uses characteristic function comparison to encourage representations
    to follow a standard Gaussian distribution, preventing collapse while
    allowing for rich feature learning.
    
    The implementation leverages the symmetric property of the ECF/CF to
    improve quadrature efficiency (integrate on [0, t_max] and double,
    instead of integrating on [-t_max, t_max]).
    
    Args:
        knots: Number of quadrature points for numerical integration (default: 17)
        t_max: Maximum integration limit (default: 3.0)
        n_projections: Number of random projections for Monte Carlo estimation (default: 256)
    """
    
    def __init__(self, knots: int = 17, t_max: float = 3.0, n_projections: int = 256):
        super().__init__()
        self.n_projections = n_projections
        
        # Quadrature nodes and weights
        t = torch.linspace(0, t_max, knots, dtype=torch.float32)
        dt = t_max / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt  # Trapezoidal rule endpoints
        
        # Gaussian characteristic function (target)
        window = torch.exp(-t.square() / 2.0)
        
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)
    
    def forward(self, proj: torch.Tensor) -> torch.Tensor:
        """
        Compute SIGReg loss.
        
        Args:
            proj: Projected representations of shape (V, N, D) where:
                  V = number of views
                  N = batch size
                  D = projection dimension
        
        Returns:
            Scalar loss value
        """
        # Random projection matrix for Monte Carlo estimation
        A = torch.randn(proj.size(-1), self.n_projections, device=proj.device, dtype=proj.dtype)
        A = A.div_(A.norm(p=2, dim=0))
        
        # Project representations and compute characteristic function
        x_t = (proj @ A).unsqueeze(-1) * self.t  # (V, N, n_proj, knots)
        
        # Empirical characteristic function vs Gaussian CF
        ecf_real = x_t.cos().mean(dim=-3)  # Average over batch
        ecf_imag = x_t.sin().mean(dim=-3)
        
        # Squared error between ECF and Gaussian CF
        err = (ecf_real - self.phi).square() + ecf_imag.square()
        
        # Weighted integration
        statistic = (err @ self.weights) * proj.size(-2)  # Scale by batch size
        
        return statistic.mean()


class InvarianceLoss(nn.Module):
    """
    Invariance loss for multi-view consistency.
    
    Encourages representations of different views of the same image
    to be similar (prediction/invariance component of LeJEPA).
    """
    
    def forward(self, proj: torch.Tensor) -> torch.Tensor:
        """
        Compute invariance loss.
        
        Args:
            proj: Projected representations of shape (V, N, D) where:
                  V = number of views
                  N = batch size  
                  D = projection dimension
        
        Returns:
            Scalar loss value
        """
        # Mean representation across views
        mean_proj = proj.mean(dim=0, keepdim=True)
        # MSE between each view and the mean
        return (mean_proj - proj).square().mean()


class LeJEPALoss(nn.Module):
    """
    Combined LeJEPA loss: SIGReg + Invariance.
    
    Args:
        lamb: Weight for SIGReg loss (default: 0.02)
              The invariance loss is weighted by (1 - lamb)
        knots: Number of quadrature points for SIGReg (default: 17)
        n_projections: Number of random projections for SIGReg (default: 256)
    """
    
    def __init__(self, lamb: float = 0.02, knots: int = 17, n_projections: int = 256):
        super().__init__()
        self.lamb = lamb
        self.sigreg = SIGReg(knots=knots, n_projections=n_projections)
        self.invariance = InvarianceLoss()
    
    def forward(self, proj: torch.Tensor) -> dict:
        """
        Compute LeJEPA loss components.
        
        Args:
            proj: Projected representations of shape (V, N, D)
        
        Returns:
            Dictionary with 'total', 'sigreg', and 'invariance' loss values
        """
        sigreg_loss = self.sigreg(proj)
        inv_loss = self.invariance(proj)
        total_loss = sigreg_loss * self.lamb + inv_loss * (1 - self.lamb)
        
        return {
            "total": total_loss,
            "sigreg": sigreg_loss,
            "invariance": inv_loss,
        }
