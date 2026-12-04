"""Stage 1.5 sensorimotor model, with a visually conditioned tactile-only target."""

import torch
from torch import nn
from torch.nn import functional as F

from .observation import ACTIONS, ACTION_DIM
from .retinal_data import CAMERA
from .spatial_memory import SpatialConfig
from .spatial_model import SpatialWorldModel
from .spatial_sensory import SCHEMA

KIND = "clydie-wm-visuotactile"
VISUAL_DIM = 32
FIELD_DIM = 8


class RetinaEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        centers = (torch.arange(64) + .5) / 32 - 1
        y, x = torch.meshgrid(centers, centers, indexing="ij")
        self.register_buffer("grid", torch.stack((x, y), dim=-1), persistent=False)
        self.convolve = nn.Sequential(nn.Conv2d(4, 8, 3, padding=1), nn.SiLU(),
                                      nn.Conv2d(8, FIELD_DIM, 3, stride=2, padding=1), nn.SiLU())
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(FIELD_DIM * 16, VISUAL_DIM))

    def forward(self, retina):
        original = retina.available.shape
        available = retina.available.reshape(-1)
        # Padded or unavailable observations contribute zeros to both visual paths.
        pixels = retina.pixels.reshape(-1, 4, 64, 64)[available]
        offset = retina.offsets.reshape(-1, 4, 2)[available]
        field = offset.new_zeros((len(available), FIELD_DIM, 16, 16))
        embedding = offset.new_zeros((len(available), VISUAL_DIM))
        if len(pixels):
            # Receptor (i,j) measured (i+dx,j+dy). Invert that displacement before
            # combining all four measurements in fixed camera coordinates.
            grid = self.grid - offset.reshape(-1, 1, 1, 2) / 32
            registered = F.grid_sample(pixels.reshape(-1, 1, 64, 64).float() / 255, grid,
                                       align_corners=False, padding_mode="border")
            fused = registered.reshape(-1, 4, 64, 64).mean(dim=1, keepdim=True)
            encoded = self.convolve(F.pixel_unshuffle(fused, 2))
            field[available], embedding[available] = encoded, self.pool(encoded)
        return embedding.reshape(*original, VISUAL_DIM), field.reshape(*original, FIELD_DIM, 16, 16)


class Visuotactile(SpatialWorldModel):
    def __init__(self, config=None):
        super().__init__(config, grounding=True)
        self.vision = RetinaEncoder()
        previous = self.history
        self.history = nn.GRU(previous.input_size + VISUAL_DIM, 128, batch_first=True)
        with torch.no_grad():
            self.history.weight_ih_l0[:, :previous.input_size].copy_(previous.weight_ih_l0)
            self.history.weight_hh_l0.copy_(previous.weight_hh_l0)
            self.history.bias_ih_l0.copy_(previous.bias_ih_l0)
            self.history.bias_hh_l0.copy_(previous.bias_hh_l0)
        self.visual_query_dim = (FIELD_DIM + 1) * (2 + self.config.bins)
        self.visual_query = nn.Linear(self.visual_query_dim, 128, bias=False)
        self.visual_prediction = nn.Linear(128, VISUAL_DIM)

    def tactile_streams(self, batch):
        target = batch.motor.new_zeros((*batch.present.shape, 64))
        observed = batch.motor.new_zeros((*batch.present.shape, 48))
        if batch.tokens:
            target[batch.present], observed[batch.present] = self.encode(batch.tokens, batch.spatial)
        return target, observed

    def context(self, batch, retina, *, touch_memory=True, misregister=False):
        tactile, observed = self.tactile_streams(batch)
        visual, field = self.vision(retina)
        local, query = batch.local[:, :-1], batch.query
        if not touch_memory:
            local, query = torch.zeros_like(local), torch.zeros_like(query)
        inputs = torch.cat((observed[:, :-1], batch.previous[:, :-1], batch.motor[:, :-1],
                            self.memory(local), visual[:, :-1]), dim=-1)
        state = self.history(inputs)[0]
        visual_query = self.query_vision(field[:, :-1], retina.available[:, :-1], batch.motor[:, :-1],
                                         batch.actions, misregister=misregister)
        action = torch.cat((batch.actions, query, visual_query), dim=-1)
        return state, action, tactile, visual

    def query_vision(self, field, available, motor, action, *, misregister=False):
        original = action.shape[:-1]
        start = motor[..., :2] * 1.5 + .5
        end = action[..., -2:] * 1.5 + .5
        positioned = action[..., :3].any(dim=-1)
        continuous = (action[..., ACTIONS.index("move")] > 0) & (motor[..., 2] == 0)
        count = (torch.linalg.vector_norm(end - start, dim=-1) / self.config.step).ceil().clamp(min=1)
        bins = torch.arange(self.config.bins + 1, device=count.device)
        limits = (count[..., None] * bins / self.config.bins).ceil()
        present = (limits[..., 1:] > limits[..., :-1]) & continuous[..., None]
        midpoint = (limits[..., 1:] + limits[..., :-1] + 1) / (2 * count[..., None])
        path = start[..., None, :] + (end - start)[..., None, :] * midpoint[..., None]
        xy = torch.cat((start[..., None, :], end[..., None, :], path), dim=-2)
        if misregister:
            xy = xy + xy.new_tensor([.375, -.25])
        grid = torch.stack((xy[..., 0] - CAMERA["minX"], CAMERA["maxY"] - xy[..., 1]), dim=-1)
        grid = grid * (2 / CAMERA["extent"]) - 1
        mask = (torch.cat((torch.ones_like(positioned)[..., None], positioned[..., None], present), dim=-1)
                & available[..., None] & (grid.abs() <= 1).all(dim=-1))
        # The first convolution is centered at pixel index 0 before stride two.
        # Correct its half-cell origin shift relative to ordinary 16 x 16 centers.
        grid = (grid + 1 / 32).reshape(-1, 1, 2 + self.config.bins, 2)
        sampled = F.grid_sample(field.reshape(-1, FIELD_DIM, 16, 16), grid,
                                align_corners=False, padding_mode="border")
        sampled = sampled.squeeze(-2).transpose(-1, -2).reshape(*original, -1, FIELD_DIM)
        return torch.cat((sampled * mask[..., None], mask[..., None]), dim=-1).flatten(-2)

    def predict_both(self, state, action_inputs):
        tactile, visual = action_inputs[..., :-self.visual_query_dim], action_inputs[..., -self.visual_query_dim:]
        action = self.predict.action(tactile[..., :ACTION_DIM])
        query = self.predict.query(tactile[..., ACTION_DIM:])
        joint = self.predict.input(torch.cat((state, action, query), dim=-1)) + self.visual_query(visual)
        hidden = F.silu(joint)
        hidden = hidden + self.predict.residual(hidden)
        return self.predict.output(hidden), self.visual_prediction(hidden)

    def forward(self, batch, retina, **intervention):
        state, action, tactile, visual = self.context(batch, retina, **intervention)
        touch, appearance = self.predict_both(state, action)
        return touch, tactile, appearance, visual

    def advance(self, experience, previous, local, state=None, *, retina):
        tactile = experience.tactile
        if len(tactile.tokens):
            latent, observed = self.encode([tactile.tokens], [experience.spatial])
            latent, observed = latent[0], observed[0]
        else:
            latent, observed = previous.new_zeros(64), previous.new_zeros(48)
        visual, field = self.vision(retina)
        inputs = torch.cat((observed, previous, tactile.motor, self.memory(local), visual))
        return self.history(inputs.view(1, 1, -1), state)[1], latent, field

    def candidate_inputs(self, motors, touch, retina, field, motor, **intervention):
        n = len(motors)
        query = self.query_vision(field.expand(n, -1, -1, -1), retina.available.expand(n),
                                  motor.expand(n, -1), motors, **intervention)
        return torch.cat((motors, touch, query), dim=-1)


def restore(saved):
    if saved["sensorySchema"] != SCHEMA or saved["camera"] != CAMERA:
        raise ValueError("Unsupported visuotactile sensory schema or camera.")
    model = Visuotactile(SpatialConfig(**saved["spatialConfig"]))
    model.load_state_dict(saved["model"])
    return model.eval().requires_grad_(False)
