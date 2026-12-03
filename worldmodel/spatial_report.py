"""Rebuild public spatial replay frames and assemble the Stage 1 report."""

import argparse
import json
from pathlib import Path

import numpy as np

from .bayes_init import fingerprint
from .development_metrics import episode_metrics, totals_with_rates
from .spatial_memory import SpatialConfig, SpatialMemory
from .train_spatial import STAGE


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, report, indent=None):
    path.write_text(json.dumps(report, indent=indent, allow_nan=False), encoding="utf-8")


def replay(directory, stride=10):
    log = read(directory / "worldmodel.json")
    rows = read(directory / "projected.json")
    config = SpatialConfig(**log["final"]["settings"]["spatialConfig"])
    memory = SpatialMemory(config)
    actions = {row["decision"]: row for row in rows}
    if list(actions) != sorted(actions) or len(actions) != len(rows):
        raise ValueError("Projected observations must have unique chronological decision indices.")
    frames, paths, times = [], [], []
    tokens = 0
    prior_epoch = -1
    for decision in log["decisions"]:
        index = decision["decision"]
        recorded = decision["spatial"]
        if (recorded["epoch"], recorded["traceCells"], recorded["manipulationCells"]) != (
                memory.epoch, memory.trace.size, memory.manipulation.size):
            raise ValueError("Recorded memory differs from replay of public sensations.")
        if index % stride == 0 or memory.epoch != prior_epoch:
            frames.append({"decision": index, "memory": memory.snapshot()})
            prior_epoch = memory.epoch
        selected = memory.path(decision["selectedAction"])
        if json.loads(json.dumps(selected)) != recorded["selectedPath"]:
            raise ValueError("Replayed path differs from the recorded candidate query.")
        paths.append({"decision": index, "selected": selected, "candidatePaths": recorded.get("paths", [])})
        times.append(recorded["queryMilliseconds"])
        tokens += decision.get("sensoryTokens", 0)
        if index in actions:
            row = actions[index]
            if row["action"] != decision["selectedAction"]:
                raise ValueError("Actual projected feedback does not match the selected action.")
            memory.observe(row["action"], row["next"])
    frames.append({"decision": len(log["decisions"]), "memory": memory.snapshot()})
    write(directory / "spatial-replay.json", {
        "version": 1, "config": config.describe(), "keyframeStride": stride,
        "frames": frames, "paths": paths, "observations": "projected.json", "experiment": "experiment.json",
    })
    stats = episode_metrics(rows)
    stats["completedDecisions"] = sum(row["complete"] for row in rows)
    host = read(directory / "episode.json")["worldmodelBehavior"]
    stats.update(marks=host["marksMade"], foldAttempts=host["foldAttempts"],
                 acceptedFolds=host["acceptedMaterialTransformations"].get("fold", 0),
                 openings=host["acceptedMaterialTransformations"].get("unfold", 0),
                 tracingProximityIncreases=stats["proximityChanges"]["tracing"]["increase"]["count"],
                 draggingProximityIncreases=stats["proximityChanges"]["dragging"]["increase"]["count"])
    return stats, times, tokens, memory.peak_cells, memory.trace.storage_bytes + memory.manipulation.storage_bytes


def summarize(root):
    training = read(root / "training.json")
    diagnostic = read(root / "diagnostic" / "evaluation.json")
    pilot = read(root / "pilot" / "collection.json") if (root / "pilot" / "collection.json").exists() else None
    collection = read(root / "collection" / "collection.json")
    census = read(root / "collection" / "developmental-census.json")
    manifest = read(root / "play" / "manifest.json")
    if (manifest["modelSha256"] != diagnostic["provenance"]["modelSha256"]
            or manifest["diagnosticSha256"] != fingerprint(root / "diagnostic" / "evaluation.json")):
        raise ValueError("Autonomous play and controlled diagnostics use different spatial checkpoints or data.")
    benchmark = {}
    for policy, episodes in manifest["controls"].items():
        if len(episodes) != manifest["episodes"]:
            raise ValueError("Play smoke test is incomplete.")
        experiences, query_times = [], []
        sensory_tokens = peak_cells = last_total = 0
        for entry in episodes:
            if fingerprint(root / entry["checkpoint"]) != entry["checkpointSha256"]:
                raise ValueError("Recorded posterior changed.")
            stats, times, tokens, peak, index_bytes = replay(root / entry["directory"])
            last_total += entry["completed"]
            initial_count = training["bayes"]["trainingObservations"]
            if (entry["posteriorObservations"] != initial_count + last_total
                    or entry["cumulativeExperience"] != last_total or stats["completedDecisions"] != entry["completed"]):
                raise ValueError("Each completed decision must contribute exactly one posterior observation.")
            stats["motorCommands"] = entry["commands"]
            experiences.append(stats)
            query_times.extend(times)
            sensory_tokens += tokens
            peak_cells = max(peak_cells, peak)
        benchmark[policy] = {
            **totals_with_rates(experiences), "completed": last_total, "sensoryTokens": sensory_tokens,
            "peakCells": peak_cells, "indexBufferBytes": index_bytes,
            "queryMillisecondsMedian": float(np.median(query_times)), "queryMillisecondsP95": float(np.percentile(query_times, 95)),
            "episodes": [{"directory": entry["directory"], "completed": entry["completed"], "ending": entry["ending"],
                          "motorCommands": entry["commands"], "movementPathLength": stats["movementPathLength"]}
                         for entry, stats in zip(episodes, experiences, strict=True)],
        }
    station = diagnostic["stationaryScores"]["all"]
    metrics = {phase: {name: scores["mse"] for name, scores in values["scores"].items()}
               for phase, values in station.items()}
    cache = root / "spatial-prefix-cache.pt"
    return {
        "phase": "spatial-stage1", "pilot": pilot, "collection": collection, "developmentalCensus": census["totals"],
        "training": {"config": training["spatial"], "options": training["options"], "corpus": training["corpus"],
                     "cacheSeconds": training["cacheSeconds"], "elapsedSeconds": training["elapsedSeconds"],
                     "prefixCacheBytes": cache.stat().st_size if cache.is_file() else None,
                     "finalTrainDecisionsPerSecond": training["history"][-1]["train"]["transitionsPerSecond"],
                     "modelBytes": training["modelBytes"]},
        "stationaryMse": metrics, "knownStationaryLocations": {phase: values["known"] for phase, values in station.items()},
        "revision": diagnostic["revisionScores"], "paired": {family: {"pairs": scores["pairs"],
                    "latent": scores["latentContrasts"]["genuine"], "sensory": scores["sensoryContrasts"]["genuine"]}
                    for family, scores in diagnostic["pairedScores"].items()},
        "play": benchmark,
        "artifacts": {"collection": "collection/collection.json", "census": "collection/developmental-census.json",
                      "training": "training.json", "diagnostic": "diagnostic/evaluation.json",
                      "forecasts": "diagnostic/forecasts.json", "play": "play/manifest.json",
                      "model": "spatial-model.pt", "bayes": "spatial-bayes.pt"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=STAGE)
    parser.add_argument("--episode", type=Path)
    parser.add_argument("--stride", type=int, default=10)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("Keyframe interval must be positive.")
    if args.episode:
        replay(args.episode, args.stride)
        print(args.episode / "spatial-replay.json")
    else:
        path = args.root / "summary.json"
        write(path, summarize(args.root), indent=2)
        print(path)


if __name__ == "__main__":
    main()
