"""Plain ReLU SAE baseline matching KANSAE in every respect except the activation.

Implements the LIN-SAE of Cheon (2026), eqs. (2)-(3): z = ReLU(W_enc(x - b_pre) + b_enc),
x_hat = W_dec z + b_pre, loss = ||x - x_hat||^2 + lambda * ||z||_1.
"""

import math
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn


def _positive_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


class ReLUSAE(nn.Module):
    def __init__(
        self, d_in: int, latent: int, *,
        normalize_inputs: bool = True, normalization_eps: float = 1e-6,
    ):
        super().__init__()
        _positive_integer("d_in", d_in)
        _positive_integer("latent", latent)
        if not isinstance(normalize_inputs, bool):
            raise ValueError("normalize_inputs must be True or False.")
        if not math.isfinite(normalization_eps) or normalization_eps <= 0:
            raise ValueError("normalization_eps must be finite and positive.")
        self.d_in = d_in
        self.latent = latent
        self.normalize_inputs = normalize_inputs
        self.normalization_eps = normalization_eps
        self.enc = nn.Linear(d_in, latent, bias=False)
        self.dec = nn.Linear(latent, d_in, bias=False)
        self.b_pre = nn.Parameter(torch.zeros(d_in))
        self.b_enc = nn.Parameter(torch.zeros(latent))
        # Kept so training/checkpoint code written for KANSAE works unchanged.
        self.register_buffer("grid_initialized", torch.tensor(False))
        with torch.no_grad():
            nn.init.normal_(self.dec.weight, std=1 / math.sqrt(d_in))
            self.renormalize_decoder_()
            self.enc.weight.copy_(self.dec.weight.T)  # same init as KANSAE

    def config(self) -> Dict:
        return dict(
            d_in=self.d_in, latent=self.latent,
            normalize_inputs=self.normalize_inputs,
            normalization_eps=self.normalization_eps,
        )

    def reconstruction_target(self, x: Tensor) -> Tensor:
        if x.ndim != 2 or x.shape[1] != self.d_in or not x.is_floating_point():
            raise ValueError(f"Expected floating-point inputs with shape (batch, {self.d_in}).")
        if not self.normalize_inputs:
            return x
        centered = x - x.mean(dim=1, keepdim=True)
        return centered / centered.norm(dim=1, keepdim=True).clamp_min(self.normalization_eps)

    @torch.no_grad()
    def initialize_from_data(
        self, calibration_data: Tensor, *, training_mean: Optional[Tensor] = None, **_ignored,
    ) -> None:
        """Set b_pre from training data (no spline grids to calibrate for ReLU).

        Extra keyword arguments (quantiles, feature_chunk_size, ...) are accepted
        and ignored so the KAN training script can call this unchanged.
        """
        if bool(self.grid_initialized):
            raise RuntimeError("Initialize a fresh model.")
        if not len(calibration_data) or not torch.isfinite(calibration_data).all():
            raise ValueError("Calibration requires a nonempty, finite training sample.")
        targets = self.reconstruction_target(calibration_data.to(self.enc.weight))
        mean = targets.mean(dim=0) if training_mean is None else torch.as_tensor(
            training_mean, dtype=targets.dtype, device=targets.device,
        )
        if mean.shape != (self.d_in,) or not torch.isfinite(mean).all():
            raise ValueError("training_mean must be a finite vector of length d_in.")
        self.b_pre.copy_(mean)
        self.grid_initialized.fill_(True)

    def encode(self, x: Tensor) -> Tensor:
        if not bool(self.grid_initialized):
            raise RuntimeError("Call initialize_from_data() with training data before encoding.")
        h = self.enc(self.reconstruction_target(x) - self.b_pre) + self.b_enc
        return torch.relu(h)

    def decode(self, code: Tensor) -> Tensor:
        if code.ndim != 2 or code.shape[1] != self.latent:
            raise ValueError(f"Expected codes with shape (batch, {self.latent}).")
        return self.dec(code) + self.b_pre

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        code = self.encode(x)
        return self.decode(code), code

    def loss(self, x: Tensor, reconstruction: Tensor, code: Tensor, *, l1_weight: float) -> Dict[str, Tensor]:
        if not math.isfinite(l1_weight) or l1_weight < 0:
            raise ValueError("l1_weight must be finite and nonnegative.")
        target = self.reconstruction_target(x)
        if not len(x) or reconstruction.shape != target.shape or code.shape != (len(x), self.latent):
            raise ValueError("Loss requires a nonempty batch and matching shapes.")
        reconstruction_loss = (target - reconstruction).square().sum(dim=1).mean()
        l1_loss = code.abs().sum(dim=1).mean()
        return dict(loss=reconstruction_loss + l1_weight * l1_loss,
                    reconstruction_loss=reconstruction_loss, l1_loss=l1_loss)

    @torch.no_grad()
    def renormalize_decoder_(self) -> None:
        norms = self.dec.weight.norm(dim=0, keepdim=True)
        if not torch.isfinite(norms).all() or not (norms > 0).all():
            raise ValueError("Cannot normalize a zero or nonfinite decoder column.")
        self.dec.weight.div_(norms)
