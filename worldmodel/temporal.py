"""Shared temporal transition for imagination and assimilation of actual evidence."""

from dataclasses import dataclass, fields

import torch
from torch import nn
from torch.nn import functional as F

from . import checkpoint, visuotactile
from .bayes_init import fingerprint
from .observation import ACTION_DIM, action_tensor, encode_grounded
from .retinal_data import CAMERA
from .spatial_memory import SpatialMemory

KIND = "clydie-wm-temporal"


@dataclass(frozen=True)
class Belief:
    h: torch.Tensor
    field: torch.Tensor
    motor: torch.Tensor
    observed: torch.Tensor

    def __getitem__(self, index):
        return Belief(*(getattr(self, field.name)[index] for field in fields(self)))


@dataclass(frozen=True)
class Forecast:
    belief: Belief
    tactile: torch.Tensor
    visual: torch.Tensor
    mode_logits: torch.Tensor

    def __getitem__(self, index):
        return Forecast(self.belief[index], self.tactile[index], self.visual[index], self.mode_logits[index])


class Dynamics(nn.Module):
    def __init__(self, touch_size, visual_size):
        super().__init__()
        self.touch = nn.Sequential(nn.Linear(touch_size, 40), nn.SiLU())
        self.visual = nn.Sequential(nn.Linear(visual_size, 24), nn.SiLU())
        self.context = nn.GRUCell(ACTION_DIM + 5 + 40 + 24 + 8 + 2, 128)
        self.tactile = nn.Sequential(nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 64))
        self.mode = nn.Linear(128, 3)
        self.field_context = nn.Sequential(nn.Linear(256 + ACTION_DIM, 64), nn.SiLU(), nn.Linear(64, 32))
        self.field_delta = nn.Conv2d(8 + 2 + 2, 8, 3, padding=1)
        self.correction = nn.Sequential(nn.Linear(128 + 64 + 5, 64), nn.SiLU(), nn.Linear(64, 24))
        self.correction_delta = nn.Conv2d(8 + 2 + 1, 8, 3, padding=1)
        for layer in (self.field_delta, self.correction_delta):
            nn.init.normal_(layer.weight, std=.003)
            nn.init.zeros_(layer.bias)


class Temporal(nn.Module):
    def __init__(self, foundation):
        super().__init__()
        self.base = foundation.eval().requires_grad_(False)
        self.dynamics = Dynamics(foundation.config.query_dim, foundation.visual_query_dim)
        # Field index 0 is the first stride-two convolution center in Stage 1.5.
        u = (torch.arange(16) * 4 + 1) / 64 * CAMERA["extent"]
        y, x = torch.meshgrid(CAMERA["maxY"] - u, CAMERA["minX"] + u, indexing="ij")
        self.register_buffer("grid", (torch.stack((x, y)) - .5) / 1.5, persistent=False)

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def pool(self, field):
        return self.base.vision.pool(field)

    def query(self, belief, action):
        # The recurrent transition retains mode probabilities. Candidate path
        # sampling uses the most likely mode and the existing ordered query.
        mode = F.one_hot(belief.motor[:, 2:].argmax(-1), 3).to(belief.motor)
        motor = torch.cat((belief.motor[:, :2], mode), -1)
        return self.base.query_vision(belief.field, torch.ones_like(belief.observed), motor, action)

    def relative(self, xy):
        return self.grid - xy[:, :, None, None]

    def transition(self, belief, action, touch=None, touch_available=None):
        """Batched prospective inputs only. A missing memory query has its own bit."""
        d = self.dynamics
        if touch is None:
            touch = belief.h.new_zeros((len(action), self.base.config.query_dim))
            touch_available = torch.zeros_like(belief.observed)
        elif touch_available is None:
            touch_available = torch.ones_like(belief.observed)
        position = torch.where(action[:, :3].any(-1, keepdim=True), action[:, -2:], belief.motor[:, :2])
        context = torch.cat((action, belief.motor, d.touch(touch) * touch_available[:, None],
                             d.visual(self.query(belief, action)), belief.field.mean((-2, -1)),
                             belief.observed[:, None], touch_available[:, None]), dim=-1)
        h = d.context(context, belief.h)
        gain, bias, spatial_gain, offset = d.field_context(torch.cat((belief.h, h, action), -1)).chunk(4, -1)
        from_hand = self.relative(belief.motor[:, :2])
        to_hand = self.relative(position)
        local = torch.exp(-8 * torch.cat((from_hand.square().sum(1, keepdim=True),
                                         to_hand.square().sum(1, keepdim=True)), dim=1))
        delta = d.field_delta(torch.cat((belief.field, self.grid.expand(len(action), -1, -1, -1), local), 1))
        appearance = (belief.field + .25 * (delta * (1 + gain[:, :, None, None].tanh())
                      + bias[:, :, None, None] * local[:, :1]
                      + spatial_gain[:, :, None, None] * local[:, 1:] + .1 * offset[:, :, None, None]))
        logits = d.mode(h)
        motor = torch.cat((position, logits.softmax(-1)), -1)
        next_belief = Belief(h, appearance, motor, torch.zeros_like(belief.observed))
        return Forecast(next_belief, d.tactile(h), self.pool(appearance), logits)

    def correct(self, field, actual_h, tactile, motor):
        gain, bias, offset = self.dynamics.correction(torch.cat((actual_h, tactile, motor), -1)).chunk(3, -1)
        relative = self.relative(motor[:, :2])
        local = torch.exp(-8 * relative.square().sum(1, keepdim=True))
        delta = self.dynamics.correction_delta(torch.cat((field, relative, local), 1))
        return field + .2 * (delta * (1 + gain[:, :, None, None].tanh())
                             + bias[:, :, None, None] * local + .1 * offset[:, :, None, None])

    def rollout(self, belief, actions, touch=None):
        """Actions are [batch, time, action]. Later steps use only predicted evidence."""
        predictions = []
        for index, action in enumerate(actions.unbind(dim=1)):
            forecast = self.transition(belief, action, touch if index == 0 else None)
            predictions.append(forecast)
            belief = forecast.belief
        return predictions


def load_foundation(path):
    return visuotactile.restore(checkpoint.load(path, visuotactile.KIND))


def restore(path, foundation_path):
    saved = checkpoint.load(path, KIND)
    if saved["provenance"]["foundation"] != fingerprint(foundation_path):
        raise ValueError("Temporal checkpoint requires its exact Stage 1.5 foundation.")
    model = Temporal(load_foundation(foundation_path))
    model.dynamics.load_state_dict(saved["dynamics"])
    return model.eval().requires_grad_(False)


class Experience:
    """Actual tactile memory and frozen observer, with a non-mutating imagine operation."""

    @torch.no_grad()
    def __init__(self, model, initial, retina):
        self.model = model
        self.memory = SpatialMemory(model.base.config)
        self.belief = self._observe(initial, torch.zeros(ACTION_DIM), retina)

    @torch.no_grad()
    def _observe(self, observation, motor_action, retina, action=None, proposal=None):
        experience = encode_grounded(observation, self.memory.position, action)
        if action is not None:
            self.memory.observe(action, observation)
        state, tactile, field = self.model.base.advance(experience, motor_action,
            torch.from_numpy(self.memory.local()), getattr(self, "observer", None), retina=retina)
        self.observer = state
        h, motor = state[0], experience.tactile.motor[None]
        field = field[None]
        available = retina.available.reshape(1)
        if not bool(available[0]) and proposal is not None:
            field = self.model.correct(proposal.belief.field, h, tactile[None], motor)
        return Belief(h, field, motor, available)

    @torch.no_grad()
    def imagine(self, actions):
        if not actions:
            return []
        motors = torch.stack([action_tensor(action) for action in actions])[None]
        touch = torch.from_numpy(self.memory.query(actions[:1]))
        return self.model.rollout(self.belief, motors, touch)

    @torch.no_grad()
    def assimilate(self, executed_action, actual_observation, retina):
        proposal = self.imagine([executed_action])[0]
        self.belief = self._observe(actual_observation, action_tensor(executed_action), retina, executed_action, proposal)
        return proposal, self.belief

    @classmethod
    def observe(cls, model, initial, history, retinas):
        if len(retinas.available) != len(history) + 1:
            raise ValueError("Actual tactile and visual histories must have the same boundaries.")
        world = cls(model, initial, retinas[0])
        for index, row in enumerate(history):
            world.assimilate(row["action"], row["next"], retinas[index + 1])
        return world
