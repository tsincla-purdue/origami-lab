"""Local checkpoints for training and continual play."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from .model import Config, WorldModel


def save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load(path, kind):
    contents = torch.load(path, map_location="cpu", weights_only=True)
    if contents.get("version") != 1 or contents.get("kind") != kind:
        raise ValueError(f"Unsupported {kind} checkpoint.")
    return contents


def restore_model(checkpoint):
    model = WorldModel(Config(**checkpoint["modelConfig"]))
    model.load_state_dict(checkpoint["model"])
    return model.eval().requires_grad_(False)
