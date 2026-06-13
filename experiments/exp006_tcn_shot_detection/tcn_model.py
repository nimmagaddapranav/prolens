"""
tcn_model.py — TCN architecture for shot detection.

ShotTCN:
  input  [B, T, 15] → output [B, T] probabilities

Architecture:
  - Linear projection: 15 → 32 + LayerNorm
  - 4 TCN blocks with dilations [1, 2, 4, 8], kernel=7, hidden=32
  - Each block: DilatedConv1D + LayerNorm + ReLU + residual
  - Output: Conv1d(32→1, k=1) + Sigmoid

Receptive field: 91 frames (~3.1s at 29fps)
Parameter count: ~29K (very small — low overfitting risk)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Focal BCE loss ─────────────────────────────────────────────────────────────

def focal_bce(pred: torch.Tensor, target: torch.Tensor,
               alpha: float = 0.25, gamma: float = 2.0,
               eps: float = 1e-6) -> torch.Tensor:
    """
    Focal binary cross-entropy for class imbalance.

    Parameters
    ----------
    pred   : [B, T] tensor of probabilities (after sigmoid)
    target : [B, T] tensor of soft labels in [0, 1]
    alpha  : weighting factor for positive class
    gamma  : focusing parameter (2.0 recommended)
    eps    : numerical stability clamp

    Returns
    -------
    scalar loss tensor
    """
    pred = pred.clamp(eps, 1.0 - eps)

    # Binary cross-entropy per element
    bce = -(target * torch.log(pred) + (1.0 - target) * torch.log(1.0 - pred))

    # Focal weight: down-weight easy examples
    p_t = pred * target + (1.0 - pred) * (1.0 - target)
    focal_weight = (1.0 - p_t) ** gamma

    # Alpha weighting: higher weight on positive frames
    alpha_t = alpha * target + (1.0 - alpha) * (1.0 - target)

    loss = alpha_t * focal_weight * bce
    return loss.mean()


# ── TCN building block ─────────────────────────────────────────────────────────

class TCNBlock(nn.Module):
    """
    Single dilated TCN block.

    Non-causal (padding='same') for offline / post-hoc processing.
    Residual connection: identity (no projection needed — same dim throughout).

    Structure:
        x → Conv1d(dilation=d) → LayerNorm → ReLU → Dropout → + x
    """

    def __init__(self, hidden_dim: int, kernel_size: int,
                 dilation: int, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim  = hidden_dim
        self.kernel_size = kernel_size
        self.dilation    = dilation

        # Same-padding for non-causal conv
        self.padding = (kernel_size - 1) * dilation // 2

        self.conv = nn.Conv1d(
            in_channels  = hidden_dim,
            out_channels = hidden_dim,
            kernel_size  = kernel_size,
            dilation      = dilation,
            padding       = self.padding,
        )
        self.norm    = nn.LayerNorm(hidden_dim)
        self.relu    = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : [B, C, T]  (channels-first for Conv1d)

        Returns
        -------
        out : [B, C, T]
        """
        residual = x

        out = self.conv(x)           # [B, C, T]

        # LayerNorm expects [B, T, C] — transpose, norm, transpose back
        out = out.transpose(1, 2)    # [B, T, C]
        out = self.norm(out)
        out = out.transpose(1, 2)    # [B, C, T]

        out = self.relu(out)
        out = self.dropout(out)

        return out + residual


# ── Full ShotTCN model ─────────────────────────────────────────────────────────

class ShotTCN(nn.Module):
    """
    Temporal Convolutional Network for shot detection.

    Input:  [B, T, F]  — batch, time, features (F=15 by default)
    Output: [B, T]     — per-frame shot probability in [0, 1]

    Architecture:
        1. Linear projection  F → hidden_dim + LayerNorm
        2. 4 × TCNBlock with dilations [1, 2, 4, 8]
        3. Conv1d(hidden_dim → 1, k=1) + Sigmoid
    """

    DILATIONS = [1, 2, 4, 8]

    def __init__(self,
                 input_dim:  int   = 15,
                 hidden_dim: int   = 32,
                 n_blocks:   int   = 4,
                 kernel_size: int  = 7,
                 dropout:    float = 0.1):
        super().__init__()

        self.input_dim  = input_dim
        self.hidden_dim = hidden_dim
        self.n_blocks   = n_blocks
        self.kernel_size = kernel_size

        # ── Input projection ──────────────────────────────────────────────────
        self.proj      = nn.Linear(input_dim, hidden_dim)
        self.proj_norm = nn.LayerNorm(hidden_dim)

        # ── TCN blocks ────────────────────────────────────────────────────────
        dilations = self.DILATIONS[:n_blocks]
        self.blocks = nn.ModuleList([
            TCNBlock(
                hidden_dim  = hidden_dim,
                kernel_size = kernel_size,
                dilation    = d,
                dropout     = dropout,
            )
            for d in dilations
        ])

        # ── Output head ───────────────────────────────────────────────────────
        self.output_conv = nn.Conv1d(hidden_dim, 1, kernel_size=1)
        self.sigmoid     = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : [B, T, F]

        Returns
        -------
        probs : [B, T]  — shot probability per frame
        """
        # Project features: [B, T, F] → [B, T, H]
        x = self.proj(x)       # [B, T, H]
        x = self.proj_norm(x)  # [B, T, H]

        # TCN blocks expect [B, C, T] (channels-first)
        x = x.transpose(1, 2)  # [B, H, T]
        for block in self.blocks:
            x = block(x)       # [B, H, T]

        # Output head: [B, H, T] → [B, 1, T] → [B, T]
        x = self.output_conv(x)   # [B, 1, T]
        x = self.sigmoid(x)       # [B, 1, T]
        x = x.squeeze(1)          # [B, T]

        return x

    @property
    def receptive_field(self) -> int:
        """Total temporal receptive field in frames."""
        # Each TCNBlock: RF = (kernel_size - 1) * dilation
        # Total RF = sum of each block's additional reach + 1
        rf = 1
        for d in self.DILATIONS[:self.n_blocks]:
            rf += (self.kernel_size - 1) * d
        return rf

    @property
    def n_params(self) -> int:
        """Total trainable parameter count."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Quick sanity check ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    model = ShotTCN()
    print(f"ShotTCN summary:")
    print(f"  Input dim:        {model.input_dim}")
    print(f"  Hidden dim:       {model.hidden_dim}")
    print(f"  N blocks:         {model.n_blocks}")
    print(f"  Kernel size:      {model.kernel_size}")
    print(f"  Dilations:        {model.DILATIONS[:model.n_blocks]}")
    print(f"  Receptive field:  {model.receptive_field} frames")
    print(f"  Total parameters: {model.n_params:,}")

    # Forward pass test
    B, T, F = 1, 1529, 15
    x    = torch.randn(B, T, F)
    out  = model(x)
    print(f"\n  Input shape:  {list(x.shape)}")
    print(f"  Output shape: {list(out.shape)}")
    print(f"  Output range: [{out.min().item():.4f}, {out.max().item():.4f}]")
    assert out.shape == (B, T), f"Unexpected output shape: {out.shape}"
    print("  Shape check: PASSED")

    # Focal BCE test
    pred   = torch.sigmoid(torch.randn(B, T))
    target = torch.zeros(B, T)
    target[:, 100:110] = 1.0
    loss   = focal_bce(pred, target)
    print(f"\n  Focal BCE test loss: {loss.item():.4f}")
    print("  All checks PASSED.")
