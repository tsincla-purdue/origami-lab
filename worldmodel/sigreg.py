"""Masked adaptation of LeWorldModel's Sketch Isotropic Gaussian Regularizer.

Upstream module.py at lucas-maes/le-wm, commit 8edfeb336732b5f3ce7b8b210d0ba370a09e2cac.
Copyright (c) 2026 Lucas Maes. MIT license in LeWorldModel-LICENSE.txt.
"""

import torch


class SIGReg(torch.nn.Module):
    def __init__(self, knots=17, projections=128):
        super().__init__()
        if knots < 2 or projections < 1:
            raise ValueError("SIGReg needs at least two knots and one projection.")
        self.projections = projections
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, latent, mask, generator=None):
        """Apply the upstream Epps–Pulley statistic to valid examples at each time."""
        directions = torch.randn(latent.size(-1), self.projections, device=latent.device,
                                 dtype=latent.dtype, generator=generator)
        directions = directions.div_(directions.norm(p=2, dim=0))
        group = mask.nonzero(as_tuple=True)[1]
        counts = mask.sum(0)
        active = counts > 0
        if not group.numel():
            return latent.sum() * 0
        phases = (latent[mask] @ directions).unsqueeze(-1) * self.t
        shape = (mask.size(1), self.projections, self.t.numel())
        divisor = counts[active, None, None]
        cosine = phases.new_zeros(shape).index_add_(0, group, phases.cos())[active] / divisor
        sine = phases.new_zeros(shape).index_add_(0, group, phases.sin())[active] / divisor
        error = (cosine - self.phi).square() + sine.square()
        return ((error @ self.weights) * counts[active, None]).mean()
