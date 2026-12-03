"""Episode-bootstrap predictors in a shared, frozen latent coordinate system."""

import torch
from torch import nn

from .dataset import collate
from .model import Predictor


@torch.no_grad()
def representations(model, episodes):
    rows = []
    for episode in episodes:
        batch = collate([(episode.observations, episode.actions, torch.zeros(episode.actions.shape[-1]), 0)])
        states, latent = model.context(batch)
        rows.append((states[0], episode.actions, latent[0, 1:]))
    return rows


def concatenate(rows):
    return tuple(torch.cat(parts) for parts in zip(*rows))


def head_update(head, optimizer, rows):
    state, action, target = rows
    loss = (head(state, action) - target).square().mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite prediction-head loss.")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(head.parameters(), 5, error_if_nonfinite=True)
    optimizer.step()
    return loss.item()


def fit_heads(model, rows, seed, count, epochs, lr, batch_size=256, factory=None):
    make_head = factory or Predictor
    heads = nn.ModuleList(make_head(model.config) for _ in range(count))
    generator = torch.Generator().manual_seed(seed)
    results = []
    for head in heads:
        bootstrap = torch.randint(len(rows), (len(rows),), generator=generator).tolist()
        features = concatenate([rows[index] for index in bootstrap])
        optimizer = torch.optim.AdamW(head.parameters(), lr=lr)
        history = []
        for _ in range(epochs):
            batches = torch.randperm(len(features[0]), generator=generator).split(batch_size)
            total = sum(len(indices) * head_update(head, optimizer, tuple(x[indices] for x in features))
                        for indices in batches)
            history.append(total / len(features[0]))
        results.append({"episodeIndices": bootstrap, "predictionLoss": history})
    return heads, results


def ensemble_predictions(heads, state, actions):
    return torch.stack([head(state, actions) for head in heads])


def disagreement(predictions):
    return (predictions - predictions.mean(0)).square().sum(-1).mean(0)
