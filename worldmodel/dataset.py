"""Whole-episode splits, ordered transition windows and padding masks."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .observation import ACTION_DIM, MOTOR_DIM, SENSORY_VERSION, VERSION, Encoded, action_tensor, encode, fields


@dataclass
class Episode:
    id: str
    observations: list[Encoded]
    actions: torch.Tensor


def load(path):
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    fields(data, ("schemaVersion", "sensoryVersion", "engineRevision", "sourceRevision", "seed", "policy",
                  "settings", "splits", "episodes"))
    if data["schemaVersion"] != VERSION or data["sensoryVersion"] != SENSORY_VERSION:
        raise ValueError("Unsupported experience schema or tactile version.")
    fields(data["settings"], ("maxDecisions", "maxCommands"), ("step", "trajectoryLimit"))
    fields(data["splits"], ("train", "validation", "test"))
    episodes = {}
    for row in data.pop("episodes"):
        fields(row, ("id", "seed", "initial", "transitions"))
        if row["id"] in episodes or not row["transitions"] or row["initial"]["readings"]:
            raise ValueError("Expected unique, nonempty episodes starting without sensory readings.")
        observations, actions = [encode(row["initial"])], []
        for index, transition in enumerate(row["transitions"]):
            fields(transition, ("decision", "action", "next"))
            if type(transition["decision"]) is not int or transition["decision"] != index or not transition["next"]["readings"]:
                raise ValueError("Expected contiguous executed transitions with sensory readings.")
            observations.append(encode(transition["next"]))
            actions.append(action_tensor(transition["action"]))
        episodes[row["id"]] = Episode(row["id"], observations, torch.stack(actions))
    ids = [item for split in data["splits"].values() for item in split]
    if len(ids) != len(set(ids)) or set(ids) != episodes.keys() or not all(data["splits"].values()):
        raise ValueError("Splits must be nonempty and partition the episodes.")
    data["sha256"] = hashlib.sha256(raw).hexdigest()
    return data, {split: [episodes[id_] for id_ in members] for split, members in data["splits"].items()}


class Windows(Dataset):
    def __init__(self, episodes, length, burn):
        if length < 1 or burn < 0:
            raise ValueError("Sequence length must be positive and burn-in nonnegative.")
        self.windows = []
        for episode in episodes:
            for start in range(0, len(episode.actions), length):
                context = max(0, start - burn)
                self.windows.append((episode, context, start, min(start + length, len(episode.actions))))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        episode, context, start, end = self.windows[index]
        return (
            episode.observations[context:end + 1], episode.actions[context:end],
            episode.actions[context - 1] if context else torch.zeros(ACTION_DIM), start - context,
        )


@dataclass
class Batch:
    tokens: list[torch.Tensor]
    motor: torch.Tensor
    previous: torch.Tensor
    actions: torch.Tensor
    valid: torch.Tensor
    score: torch.Tensor
    present: torch.Tensor


def collate(windows):
    size = len(windows)
    length = max(len(row[1]) for row in windows)
    tokens = []
    motors = torch.zeros(size, length + 1, MOTOR_DIM)
    previous = torch.zeros(size, length + 1, ACTION_DIM)
    actions = torch.zeros(size, length, ACTION_DIM)
    valid = torch.zeros(size, length, dtype=torch.bool)
    score = torch.zeros_like(valid)
    present = torch.zeros(size, length + 1, dtype=torch.bool)
    for index, (observations, choices, first_previous, burn) in enumerate(windows):
        count = len(choices)
        valid[index, :count] = True
        score[index, burn:count] = True
        previous[index, 0] = first_previous
        previous[index, 1:count + 1] = choices
        actions[index, :count] = choices
        for time, observation in enumerate(observations):
            motors[index, time] = observation.motor
            if observation.tokens.numel():
                tokens.append(observation.tokens)
                present[index, time] = True
    return Batch(tokens, motors, previous, actions, valid, score, present)
