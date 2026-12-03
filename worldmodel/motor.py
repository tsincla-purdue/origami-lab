"""A causal motor repertoire with its own tactile and recurrent state."""

import math

import torch
from torch import nn
from torch.nn.utils.rnn import pack_sequence

from .observation import ACTION_DIM, ACTIONS, MOTOR_DIM, TOKEN_DIM

KIND = "clydie-wm-motor"


class MotorPolicy(nn.Module):
    def __init__(self, sample=32, tactile=40, state=64, mixtures=4):
        super().__init__()
        self.config = {"sample": sample, "tactile": tactile, "state": state, "mixtures": mixtures}
        self.samples = nn.Sequential(nn.Linear(TOKEN_DIM, sample), nn.SiLU())
        self.tactile = nn.GRU(sample, tactile, batch_first=True)
        self.history = nn.GRU(tactile + MOTOR_DIM + ACTION_DIM, state, batch_first=True)
        self.action = nn.Linear(state, len(ACTIONS))
        self.destination = nn.Linear(state, 3 * mixtures * 5)

    def encode(self, tokens):
        packed = pack_sequence(tokens, enforce_sorted=False)
        packed = packed._replace(data=self.samples(packed.data))
        return self.tactile(packed)[1][0]

    def advance(self, observation, previous, state=None):
        tactile = (self.encode([observation.tokens])[0] if observation.tokens.numel()
                   else previous.new_zeros(self.config["tactile"]))
        inputs = torch.cat((tactile, observation.motor, previous))
        return self.history(inputs.view(1, 1, -1), state)[1]

    def context(self, batch):
        tactile = batch.motor.new_zeros((*batch.present.shape, self.config["tactile"]))
        if batch.tokens:
            tactile[batch.present] = self.encode(batch.tokens)
        inputs = torch.cat((tactile[:, :-1], batch.motor[:, :-1], batch.previous[:, :-1]), dim=-1)
        return self.history(inputs)[0]

    def mixture(self, state, kinds):
        parameters = self.destination(state).reshape(-1, 3, self.config["mixtures"], 5)
        selected = parameters[torch.arange(len(kinds)), kinds]
        return selected[:, :, 0], selected[:, :, 1:3], selected[:, :, 3:].clamp(-6., 1.5) - 1.5

    @staticmethod
    def unconstrained(coords):
        return torch.atanh(coords.clamp(-.9999, .9999))

    def losses(self, state, motor, actions):
        kinds = actions[:, :len(ACTIONS)].argmax(-1)
        logits = self.action(state)
        cross_entropy = nn.functional.cross_entropy(logits, kinds, reduction="none")
        positioned = kinds < 3
        spatial_state = state[positioned]
        weights, means, log_sd = self.mixture(spatial_state, kinds[positioned])
        targets = actions[positioned, -2:].clamp(-.9999, .9999)
        position = self.unconstrained(motor[positioned, :2])
        displacement = self.unconstrained(targets) - position
        x = (displacement[:, None, :] - means) / log_sd.exp()
        log_density = (-.5 * (x.square() + math.log(2 * math.pi)) - log_sd).sum(-1)
        log_density = torch.logsumexp(weights.log_softmax(-1) + log_density, dim=-1)
        # Change variables through tanh so the likelihood is on normalized destinations.
        nll = -log_density + torch.log1p(-targets.square()).sum(-1)
        return cross_entropy, nll, logits.argmax(-1)

    @torch.no_grad()
    def sample(self, state, motor, count, generator):
        hidden = state.flatten()
        kinds = torch.multinomial(self.action(hidden).softmax(-1), count, replacement=True, generator=generator)
        actions = [{"action": ACTIONS[kind]} for kind in kinds.tolist()]
        indexes = (kinds < 3).nonzero(as_tuple=True)[0]
        if len(indexes):
            weights, means, log_sd = self.mixture(hidden.expand(len(indexes), -1), kinds[indexes])
            component = torch.multinomial(weights.softmax(-1), 1, generator=generator).flatten()
            rows = torch.arange(len(indexes))
            displacement = means[rows, component] + log_sd[rows, component].exp() * torch.randn(
                (len(indexes), 2), generator=generator)
            coords = (self.unconstrained(motor[:2]) + displacement).tanh() * 1.5 + .5
            for index, (x, y) in zip(indexes.tolist(), coords.tolist(), strict=True):
                actions[index]["at"] = {"x": x, "y": y}
        return actions


def restore(saved):
    result = MotorPolicy(**saved["config"])
    result.load_state_dict(saved["motor"])
    return result.eval().requires_grad_(False)
