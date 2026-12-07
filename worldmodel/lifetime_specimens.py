"""Outcome-independent observation archive. Nothing here is used for learning."""

import json
import os
import shutil

from .bayes_init import fingerprint
from .lifetime_store import atomic_bytes, json_bytes, sync_directory


PERIODIC = tuple(start + offset for start in range(0, 1_000_000, 100_000) for offset in (20_000, 80_000))
EXPERIENCE_FILES = ("experience.json.gz", "retina.bin.gz")
SPECIMEN_FILES = ("episode.json.gz", "worldmodel.json.gz", "experiment.json.gz", "retina.json.gz",
                  *EXPERIENCE_FILES, "predictions.pt", "adaptive-before.pt")


def selection(index, start, end, milestones):
    reasons = ["firstEpisode"] if index == 1 else []
    reasons.extend(f"milestone:{mark}" for mark in milestones if start < mark <= end)
    reasons.extend(f"periodic:{mark}" for mark in PERIODIC if start < mark <= end)
    return reasons


def preserve(store, index, reasons, trace, entry):
    """Link immutable artifacts already written by the canonical capture/verification path."""
    if not reasons:
        return None
    folder = store.root / "specimens" / f"{index:08}"
    if (folder / "manifest.json").is_file():
        return folder.relative_to(store.root).as_posix()
    files = {}
    for name in SPECIMEN_FILES:
        source = store.root / trace / name if trace else None
        if (source is None or not source.is_file()) and entry and name in EXPERIENCE_FILES:
            source = store.root / entry["directory"] / name
        if source is None or not source.is_file():
            continue
        digest = fingerprint(source)
        if entry and name in EXPERIENCE_FILES and digest != entry["fingerprints"][name]:
            raise ValueError(f"Specimen input disagrees with committed experience: {source}")
        files[name] = (source, digest)
    if not files:
        return None
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir()
    for name, (source, _) in files.items():
        os.link(source, folder / name)
    atomic_bytes(folder / "manifest.json", json_bytes({
        "episode": index, "selection": reasons, "sha256": {n: digest for n, (_, digest) in files.items()},
        "unavailable": [n for n in SPECIMEN_FILES if n not in files],
    }))
    sync_directory(folder.parent)
    return folder.relative_to(store.root).as_posix()


def migrate(store):
    """Archive surviving historical specimens before future rolling retention can age them out."""
    for index, raw in store.journal(1):
        record = json.loads(raw)
        end = record["decisions"]
        reasons = selection(index, end - record["completed"], end, store.config["milestones"])
        if reasons:
            preserve(store, index, reasons, record["trace"], record["experience"])
