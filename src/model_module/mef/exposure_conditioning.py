"""FiLM-style exposure conditioning module.

Modulates feature channels based on exposure time via Feature-wise Linear
Modulation (FiLM): gamma * features + beta, where gamma/beta are predicted
from log(delta_t).
"""

import torch
import torch.nn as nn
from torch import Tensor

__all__ = ["ExposureConditioning"]

# Default minimum exposure time to prevent log(0)
DEFAULT_MIN_EXPOSURE = 1e-8


class ExposureConditioning(nn.Module):
    """FiLM-style exposure conditioning.

    Given log(delta_t), produces per-channel scale (gamma) and shift (beta)
    to modulate feature maps, enabling the same decoder to handle different
    exposure levels.

    Args:
        num_features: Number of feature channels to modulate.
        hidden_dim: Hidden layer size in the MLP predictor.
        min_exposure: Minimum exposure time for clamping (prevents log(0)).
    """

    def __init__(
        self,
        num_features: int = 64,
        hidden_dim: int = 32,
        min_exposure: float = DEFAULT_MIN_EXPOSURE,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.min_exposure = min_exposure

        # MLP: log(delta_t) -> (gamma, beta)
        self.mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.gamma_head = nn.Linear(hidden_dim, num_features)
        self.beta_head = nn.Linear(hidden_dim, num_features)

        # Initialize to identity modulation (gamma=1, beta=0)
        nn.init.normal_(self.gamma_head.weight, std=0.01)
        nn.init.ones_(self.gamma_head.bias)
        nn.init.zeros_(self.beta_head.weight)
        nn.init.zeros_(self.beta_head.bias)

    def forward(
        self,
        features: Tensor,
        delta_t: Tensor,
    ) -> Tensor:
        """Apply FiLM-style exposure conditioning to features.

        Args:
            features: Input features (B, C, H, W).
            delta_t: Exposure time (B,) or (B, 1). Must be positive.

        Returns:
            Modulated features (B, C, H, W), same shape as input.
        """
        if delta_t.dim() == 1:
            delta_t = delta_t.unsqueeze(-1)  # (B, 1)

        # Use log(delta_t) for better numerical range
        log_dt = torch.log(delta_t.clamp(min=self.min_exposure))

        hidden = self.mlp(log_dt)  # (B, hidden_dim)
        gamma = self.gamma_head(hidden)  # (B, num_features)
        beta = self.beta_head(hidden)  # (B, num_features)

        # Reshape for broadcasting: (B, C, 1, 1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)

        return gamma * features + beta
