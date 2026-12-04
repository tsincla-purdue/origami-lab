"""Read fingerprinted retinal sidecars and the live receptor wire format."""

from dataclasses import dataclass
import base64
import json
from pathlib import Path

import numpy as np
import torch

from .bayes_init import fingerprint
from .spatial_dataset import spatial_collate

CAMERA = {"resolution": 64, "minX": -1.0625, "maxY": 2.0625, "extent": 3.125, "exposures": 4, "version": 1}
SHAPE = (4, 64, 64)
RECORD = np.dtype([("available", "u1"), ("offsets", "<f4", (4, 2)), ("pixels", "u1", SHAPE)])


@dataclass
class Retina:
    pixels: torch.Tensor
    offsets: torch.Tensor
    available: torch.Tensor

    def __getitem__(self, index):
        return Retina(self.pixels[index], self.offsets[index], self.available[index])

    def unsqueeze(self, axis):
        return Retina(self.pixels.unsqueeze(axis), self.offsets.unsqueeze(axis), self.available.unsqueeze(axis))

    def repeated(self):
        return Retina(self.pixels[..., :1, :, :].expand_as(self.pixels),
                      self.offsets[..., :1, :].expand_as(self.offsets), self.available)


def tensors(records):
    return Retina(torch.from_numpy(records["pixels"].copy()), torch.from_numpy(records["offsets"].copy()),
                  torch.from_numpy(records["available"].astype(bool)))


def validate(records):
    offsets = records["offsets"]
    quadrants = (offsets[..., 0] >= 0).astype(int) + 2 * (offsets[..., 1] >= 0)
    if (not np.isfinite(offsets).all() or (np.abs(offsets) > .5).any()
            or not (np.sort(quadrants, axis=-1) == np.arange(4)).all()
            or (records["available"] > 1).any()):
        raise ValueError("Invalid retinal offsets or availability.")


def decode_frame(value):
    if not isinstance(value, str):
        raise ValueError("Expected a recorded retinal observation.")
    data = base64.b64decode(value, validate=True)
    if len(data) != RECORD.itemsize:
        raise ValueError("Invalid retinal frame size.")
    record = np.frombuffer(data, dtype=RECORD)
    validate(record)
    return tensors(record)[0]


class Sidecar:
    def __init__(self, directory, provenance, episodes):
        directory = Path(directory)
        self.manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        m = self.manifest
        if (m["version"] != 1 or m["camera"] != CAMERA or m["datasetSha256"] != provenance["sha256"]
                or m["recordBytes"] != RECORD.itemsize or set(m["splits"]) != set(provenance["splits"])):
            raise ValueError("Retinal sidecar is incompatible with the tactile dataset or camera.")
        for split, ids in m["splits"].items():
            expected = provenance["splits"][split]
            if not ids or ids != (expected[:len(ids)] if m["subset"] else expected):
                raise ValueError("Retinal partitions must preserve the tactile episode partitions.")
        ids = {item for split in m["splits"].values() for item in split}
        self.records = m["records"]
        if ids != self.records.keys():
            raise ValueError("Retinal episode index disagrees with its partitions.")
        expected_counts = {ep.id: len(ep.observations) for split in episodes.values() for ep in split}
        cursor = 0
        for name, meta in sorted(self.records.items(), key=lambda entry: entry[1]["start"]):
            if (meta["start"] != cursor or meta["count"] != expected_counts[name]
                    or len(meta["sceneChanges"]) != meta["count"] - 1
                    or len(meta["transformations"]) != meta["count"] - 1):
                raise ValueError("Retinal episode range does not align with tactile observations.")
            cursor += meta["count"]
        path = directory / "retina.bin"
        if (cursor != m["count"] or path.stat().st_size != m["bytes"] or m["bytes"] != cursor * RECORD.itemsize
                or fingerprint(path) != m["retinalSha256"]):
            raise ValueError("Retinal recordings failed size or fingerprint verification.")
        self.frames = np.memmap(path, dtype=RECORD, mode="r")
        validate(self.frames)

    def episode(self, name):
        row = self.records[name]
        return tensors(self.frames[row["start"]:row["start"] + row["count"]])

    def collate(self, windows):
        batch = spatial_collate(windows)
        shape = batch.present.shape
        records = np.zeros(shape, dtype=RECORD)
        scene = torch.full(batch.valid.shape, -1, dtype=torch.int8)
        transformed = torch.zeros_like(batch.valid)
        for i, (ep, start, _, end) in enumerate(windows):
            row = self.records[ep.id]
            offset = row["start"]
            records[i, :end - start + 1] = self.frames[offset + start:offset + end + 1]
            scene[i, :end - start] = torch.tensor(
                [-1 if flag is None else int(flag) for flag in row["sceneChanges"][start:end]], dtype=torch.int8)
            transformed[i, :end - start] = torch.tensor(row["transformations"][start:end])
        return batch, tensors(records), scene, transformed
