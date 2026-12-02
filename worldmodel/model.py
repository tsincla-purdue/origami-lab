"""Recurrent joint embedding prediction using only tactile and motor inputs."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.utils.rnn import pack_sequence

from .observation import ACTION_DIM, MOTOR_DIM, TOKEN_DIM


@dataclass
class Config:
    sample: int = 48
    tactile: int = 64
    latent: int = 64
    state: int = 128
    action: int = 24
    predictor: int = 128


class Predictor(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.motor = nn.Sequential(nn.Linear(ACTION_DIM, config.action), nn.SiLU())
        self.input = nn.Linear(config.state + config.action, config.predictor)
        self.residual = nn.Sequential(nn.Linear(config.predictor, config.predictor), nn.SiLU())
        self.output = nn.Linear(config.predictor, config.latent)

    def forward(self, state, action):
        hidden = torch.nn.functional.silu(self.input(torch.cat((state, self.motor(action)), dim=-1)))
        return self.output(hidden + self.residual(hidden))


class WorldModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.samples = nn.Sequential(nn.Linear(TOKEN_DIM, config.sample), nn.SiLU(),
                                     nn.Linear(config.sample, config.sample), nn.SiLU())
        self.tactile = nn.GRU(config.sample, config.tactile, batch_first=True)
        self.embedding = nn.Linear(config.tactile, config.latent)
        self.world = nn.GRU(config.latent + ACTION_DIM + MOTOR_DIM, config.state, batch_first=True)
        self.predict = Predictor(config)

    def encode(self, tokens):
        packed = pack_sequence(tokens, enforce_sorted=False)
        packed = packed._replace(data=self.samples(packed.data))
        _, hidden = self.tactile(packed)
        return self.embedding(hidden[0])

    def advance(self, observation, previous, state=None):
        latent = self.encode([observation.tokens])[0] if observation.tokens.numel() else previous.new_zeros(self.config.latent)
        inputs = torch.cat((latent, previous, observation.motor))
        _, hidden = self.world(inputs.view(1, 1, -1), state)
        return hidden, latent

    def context(self, batch, history=True):
        latent = batch.motor.new_zeros((*batch.present.shape, self.config.latent))
        if batch.tokens:
            latent[batch.present] = self.encode(batch.tokens)
        previous = batch.previous[:, :-1]
        if not history:
            previous = torch.zeros_like(previous)
        inputs = torch.cat((latent[:, :-1], previous, batch.motor[:, :-1]), dim=-1)
        if history:
            states, _ = self.world(inputs)
        else:
            states, _ = self.world(inputs.flatten(0, 1).unsqueeze(1))
            states = states.reshape(*inputs.shape[:2], self.config.state)
        return states, latent

    def forward(self, batch):
        state, latent = self.context(batch)
        return self.predict(state, batch.actions), latent
