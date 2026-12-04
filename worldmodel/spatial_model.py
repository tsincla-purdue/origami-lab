"""One-step JEPA with a tactile-only target and a spatially grounded context."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_sequence

from .observation import ACTION_DIM, GROUND_DIM, MOTOR_DIM, TOKEN_DIM
from .spatial_memory import SpatialConfig
from .spatial_sensory import SCHEMA, SensoryDecoder

KIND = "clydie-wm-spatial"


class SpatialPredictor(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.query = nn.Sequential(nn.Linear(config.query_dim, 48), nn.SiLU())
        self.action = nn.Sequential(nn.Linear(ACTION_DIM, 24), nn.SiLU())
        self.input = nn.Linear(128 + 48 + 24, 128)
        self.residual = nn.Sequential(nn.Linear(128, 128), nn.SiLU())
        self.output = nn.Linear(128, 64)

    def forward(self, state, action_inputs):
        action = self.action(action_inputs[..., :ACTION_DIM])
        query = self.query(action_inputs[..., ACTION_DIM:])
        hidden = torch.nn.functional.silu(self.input(torch.cat((state, action, query), dim=-1)))
        return self.output(hidden + self.residual(hidden))


class SpatialWorldModel(nn.Module):
    def __init__(self, config=None, *, grounding=False):
        super().__init__()
        self.config = config or SpatialConfig()
        self.samples = nn.Sequential(nn.Linear(TOKEN_DIM, 40), nn.SiLU(), nn.Linear(40, 40), nn.SiLU())
        self.target = nn.GRU(40, 40, batch_first=True)
        self.embedding = nn.Linear(40, 64)
        self.binding = nn.Sequential(nn.Linear(40 + GROUND_DIM, 40), nn.SiLU())
        self.grounded = nn.GRU(40, 48, batch_first=True)
        self.memory = nn.Sequential(nn.Linear(self.config.context_dim, 32), nn.SiLU())
        self.history = nn.GRU(48 + ACTION_DIM + MOTOR_DIM + 32, 128, batch_first=True)
        self.predict = SpatialPredictor(self.config)
        self.sensory_decoder = SensoryDecoder() if grounding else None

    def encode(self, tactile, spatial):
        # Both packs use the same token counts, sort order and event positions.
        packed = pack_sequence(tactile, enforce_sorted=False)
        ground = pack_sequence(spatial, enforce_sorted=False)
        sensory = self.samples(packed.data)
        target = self.embedding(self.target(packed._replace(data=sensory))[1][0])
        bound = self.binding(torch.cat((sensory, ground.data), dim=-1))
        context = self.grounded(packed._replace(data=bound))[1][0]
        return target, context

    def context(self, batch):
        target = batch.motor.new_zeros((*batch.present.shape, 64))
        observed = batch.motor.new_zeros((*batch.present.shape, 48))
        if batch.tokens:
            target[batch.present], observed[batch.present] = self.encode(batch.tokens, batch.spatial)
        inputs = torch.cat((observed[:, :-1], batch.previous[:, :-1], batch.motor[:, :-1],
                            self.memory(batch.local[:, :-1])), dim=-1)
        return self.history(inputs)[0], target

    def forward(self, batch):
        states, target = self.context(batch)
        return self.predict(states, torch.cat((batch.actions, batch.query), dim=-1)), target

    def advance(self, experience, previous, local, state=None):
        tactile = experience.tactile
        if len(tactile.tokens):
            latent, observed = self.encode([tactile.tokens], [experience.spatial])
            latent, observed = latent[0], observed[0]
        else:
            latent, observed = previous.new_zeros(64), previous.new_zeros(48)
        inputs = torch.cat((observed, previous, tactile.motor, self.memory(local)))
        return self.history(inputs.view(1, 1, -1), state)[1], latent


def restore(saved):
    schema = saved.get("sensorySchema")
    if schema is not None and schema != SCHEMA:
        raise ValueError("Unsupported spatial sensory decoder schema.")
    model = SpatialWorldModel(SpatialConfig(**saved["spatialConfig"]), grounding=schema is not None)
    model.load_state_dict(saved["model"])
    return model.eval().requires_grad_(False)
