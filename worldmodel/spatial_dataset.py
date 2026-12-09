"""Episode-prefix spatial readouts for chronological training and replay."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from . import checkpoint
from .dataset import Batch, collate
from .observation import ACTION_DIM, Encoded, Grounded, SENSORY_VERSION, VERSION, action_tensor, encode_grounded, fields
from .spatial_memory import SpatialMemory
from .spatial_sensory import extract_targets

CACHE_KIND = "clydie-wm-spatial-prefix-cache"


@dataclass
class SpatialEpisode:
    id: str
    observations: list[Grounded]
    actions: torch.Tensor
    local: torch.Tensor
    query: torch.Tensor
    grounding: tuple[torch.Tensor, torch.Tensor] | None = None


def prepare_episode(episode, config, *, continued=False, memory=None):
    first = episode["initial"]
    state = (SpatialMemory.from_checkpoint(config, memory) if memory is not None
             else SpatialMemory(config, origin=first if continued else None))
    if not continued and (first["readings"] or first["handMode"] != "idle" or first["motor"] != state.position):
        raise ValueError("A training episode must start with an empty memory and centered reset motor state.")
    observations = [encode_grounded(first, state.position)]
    local, queries, actions = [state.local()], [], []
    for index, row in enumerate(episode["transitions"]):
        fields(row, ("decision", "action", "next"))
        if type(row["decision"]) is not int or row["decision"] != index or not row["next"]["readings"]:
            raise ValueError("Spatial training requires contiguous completed decisions.")
        action, observation = row["action"], row["next"]
        actions.append(action_tensor(action))
        # The forecast queries strictly precede the target's motor readings.
        queries.append(state.query([action])[0])
        observations.append(encode_grounded(observation, state.position, action))
        state.observe(action, observation)
        local.append(state.local())
    if not actions:
        raise ValueError("Spatial training needs nonempty episodes.")
    return {
        "id": episode["id"], "tokens": torch.cat([item.tactile.tokens for item in observations]),
        "ground": torch.cat([item.spatial for item in observations]),
        "lengths": [len(item.spatial) for item in observations],
        "motor": torch.stack([item.tactile.motor for item in observations]),
        "targets": torch.stack([item.tactile.targets for item in observations]),
        "local": torch.from_numpy(np.stack(local)), "query": torch.from_numpy(np.stack(queries)),
        "actions": torch.stack(actions), "peakCells": state.peak_cells,
    }


def load(path, spatial_config, cache_path=None, *, grounding=False):
    raw = Path(path).read_bytes()
    fingerprint = sha256(raw).hexdigest()
    config = spatial_config.describe()
    if cache_path and Path(cache_path).exists():
        cached = checkpoint.load(cache_path, CACHE_KIND)
        if cached["provenance"]["sha256"] != fingerprint or cached["spatialConfig"] != config:
            raise ValueError("Spatial cache belongs to different observations or memory settings.")
        provenance, stored = cached["provenance"], cached["episodes"]
        episodes = json.loads(raw)["episodes"] if grounding else []
    else:
        data = json.loads(raw)
        del raw
        fields(data, ("schemaVersion", "sensoryVersion", "engineRevision", "sourceRevision", "seed", "policy",
                      "settings", "splits", "episodes"))
        if (data["schemaVersion"] != VERSION or data["sensoryVersion"] != SENSORY_VERSION
                or data["settings"].get("step") != spatial_config.step or data["policy"] != "developmental-bouts-v1"):
            raise ValueError("Use a fine-resolution developmental corpus with the same movement step.")
        fields(data["splits"], ("train", "validation", "test"))
        episodes = data.pop("episodes")
        ids = [item for split in data["splits"].values() for item in split]
        if (len(ids) != len(set(ids)) or len(ids) != len(episodes)
                or set(ids) != {episode["id"] for episode in episodes} or not all(data["splits"].values())):
            raise ValueError("Spatial splits must partition complete, nonempty episodes.")
        provenance = {**data, "sha256": fingerprint}
        stored = [prepare_episode(episode, spatial_config) for episode in episodes]
        if not grounding:
            episodes = []
        if cache_path:
            checkpoint.save({"kind": CACHE_KIND, "version": 1, "provenance": provenance, "spatialConfig": config,
                             "episodes": stored}, cache_path)
    public_targets = {}
    if grounding:
        for episode in episodes:
            target, mask = zip(*(extract_targets(row) for row in episode["transitions"]))
            public_targets[episode["id"]] = (torch.stack(target), torch.stack(mask))
    del episodes
    packed = {}
    for row in stored:
        observations = [Grounded(Encoded(tokens, motor, labels), spatial) for tokens, motor, labels, spatial in zip(
            row["tokens"].split(row["lengths"]), row["motor"], row["targets"],
            row["ground"].split(row["lengths"]), strict=True)]
        packed[row["id"]] = SpatialEpisode(row["id"], observations, row["actions"], row["local"], row["query"],
                                            public_targets.get(row["id"]))
    stats = {"tokens": sum(len(row["tokens"]) for row in stored),
             "peakOccupiedCells": max(row["peakCells"] for row in stored),
             "maxTokensPerDecision": max(max(row["lengths"]) for row in stored)}
    return provenance, {split: [packed[item] for item in ids] for split, ids in provenance["splits"].items()}, stats


class Windows(Dataset):
    def __init__(self, episodes, length, burn):
        if length < 1 or burn < 0:
            raise ValueError("Invalid recurrent window.")
        self.windows = [(ep, max(0, start - burn), start, min(start + length, len(ep.actions)))
                        for ep in episodes for start in range(0, len(ep.actions), length)]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        return self.windows[index]


@dataclass
class SpatialBatch(Batch):
    spatial: list[torch.Tensor]
    local: torch.Tensor
    query: torch.Tensor
    grounding: tuple[torch.Tensor, torch.Tensor] | None = None


def spatial_collate(windows):
    basic, spatial = [], []
    for ep, start, score, end in windows:
        observations = ep.observations[start:end + 1]
        basic.append(([row.tactile for row in observations], ep.actions[start:end],
                      ep.actions[start - 1] if start else torch.zeros(ACTION_DIM), score - start))
        spatial.extend(row.spatial for row in observations if len(row.spatial))
    padded = collate(basic)
    template = windows[0][0]
    rows, count = padded.actions.shape[:2]
    local = torch.zeros(rows, count + 1, template.local.shape[-1])
    queries = torch.zeros(rows, count, template.query.shape[-1])
    grounding = None
    if template.grounding is not None:
        grounding = tuple(values.new_zeros((rows, count, values.shape[-1])) for values in template.grounding)
    for i, (ep, start, _, end) in enumerate(windows):
        local[i, :end - start + 1], queries[i, :end - start] = ep.local[start:end + 1], ep.query[start:end]
        if grounding is not None:
            for output, values in zip(grounding, ep.grounding, strict=True):
                output[i, :end - start] = values[start:end]
    return SpatialBatch(**vars(padded), spatial=spatial, local=local, query=queries, grounding=grounding)


@torch.no_grad()
def representations(model, episodes):
    rows = []
    for ep in episodes:
        batch = spatial_collate([(ep, 0, 0, len(ep.actions))])
        state, target = model.context(batch)
        rows.append((state[0], torch.cat((ep.actions, ep.query), dim=-1), target[0, 1:]))
    return rows
