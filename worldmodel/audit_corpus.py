"""Census the projected corpus, canonical host records and actual encoder tokens."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import torch

from .bayes_init import fingerprint
from .development_metrics import episode_metrics, totals_with_rates
from .observation import encode
from .train import DATASET


def audit(path, host):
    dataset = json.loads(path.read_text(encoding="utf-8"))
    step = dataset["settings"].get("step", .125)
    results = []
    pipeline = Counter()
    phenomenon_episodes = Counter()
    totals = defaultdict(Counter)
    for episode in dataset["episodes"]:
        rows = episode["transitions"]
        stats = episode_metrics(rows)
        stats.update(id=episode["id"], foldAttempts=0, motorCommands=stats["readings"])
        stats.update({mode + "ProximityIncreases": changes["increase"]["count"]
                      for mode, changes in stats["proximityChanges"].items()})
        canonical = json.loads((host / f"{episode['id']}.json").read_text(encoding="utf-8")) if host else None
        if canonical:
            attempts = canonical["experiment"]["attempts"][len(canonical["initial"]["attempts"]):]
            accepted = Counter(row.get("operation", "fold") for row in attempts if row["validation"]["status"] == "accepted")
            stats.update(acceptedFolds=accepted["fold"], openings=accepted["unfold"], marks=accepted["mark"])
            if canonical["trajectory"]["truncated"] or canonical["overflow"]:
                raise ValueError("The host record is incomplete.")
            if canonical["trajectory"]["pixelsPerUnit"] != 400 or canonical["settings"]["step"] != step:
                raise ValueError("The corpus uses a different sampling scale from this census.")
        before = episode["initial"]
        for index, row in enumerate(rows):
            if row["decision"] != index:
                raise ValueError("Nonchronological corpus.")
            readings = row["next"]["readings"]
            tokens = encode(row["next"]).tokens
            samples = tokens[tokens[:, 0] == 1]
            frames = torch.tensor([[r["sense"]["proximity"], r["sense"].get("landmark", {}).get("intensity", 0)]
                                   for r in readings], dtype=torch.float32)
            torch.testing.assert_close(samples[:, 1:3], frames, atol=0, rtol=0)
            pipeline["projectedReadings"] += len(readings)
            pipeline["encoderSampleTokens"] += len(samples)
            pipeline["encoderEventTokens"] += len(tokens) - len(samples)
            if row["action"]["action"] == "release" and before["handMode"] == "dragging":
                stats["foldAttempts"] += 1
            if canonical:
                decision = canonical["decisions"][index]
                entries = canonical["trajectory"]["entries"][decision["motorStart"]:decision["motorStart"] + decision["motorCount"]]
                previous_motor = before["motor"]
                for entry, projected in zip(entries, readings, strict=True):
                    raw, sense = entry["feedback"], projected["sense"]
                    for key in ("proximity", "motor", "snapped", "contact", "landmark"):
                        if raw.get(key) != sense.get(key):
                            raise ValueError(f"Host and projected sample differ in {key}.")
                    pipeline["rawFeedbackRecords"] += 1
                    pipeline["rawEvents"] += len(raw["events"])
                    pipeline["omittedProjectedEvents"] += sense["omittedEvents"]
                    # An offline estimate of the known engine loop. These readings were never logged.
                    if entry["command"]["kind"] == "move" and projected["handMode"] != "idle":
                        delta = math.hypot(*(raw["motor"][axis] - previous_motor[axis] for axis in ("x", "y")))
                        pipeline["estimatedInternalActiveMoveSamples"] += max(1, math.ceil(delta * 400 / 2))
                        pipeline["activeMoveEndpointReadings"] += 1
                    previous_motor = raw["motor"]
            before = row["next"]
        results.append(stats)
        for key in ("contactDecisions", "gripAttempts", "successfulGrips", "unsuccessfulGrips", "gripsWithMovement",
                    "sustainedGrips", "snapAcquisitions", "snapLosses", "snapBouts", "foldAttempts", "acceptedFolds",
                    "openings", "marks", "tracingProximityIncreases", "draggingProximityIncreases"):
            phenomenon_episodes[key] += bool(stats.get(key))
        for key in ("actions", "handModesBeforeDecision", "contactReadings", "landmarks", "events", "immediatelyAfterGrip",
                    "gripMovementHistogram", "grippedMoveLengthHistogram"):
            totals[key].update(stats[key])
        for key in ("contactReadings", "landmarks", "events"):
            for label in stats[key]:
                phenomenon_episodes[f"{key}/{label}"] += 1
        for mode in ("tracing", "dragging"):
            totals[mode + "ProximityHistogram"].update(stats["proximity"][mode]["histogram"])
    return {
        "datasetSha256": fingerprint(path), "episodes": len(results), "hasCanonicalRecords": bool(host),
        "totals": totals_with_rates(results), "distributions": dict(totals), "episodesWith": dict(phenomenon_episodes),
        "pipeline": dict(pipeline),
        "sampling": {"pixelsPerUnit": 400, "traceBandUnits": .03, "hostMoveStepMaximumUnits": step,
                     "engineInternalStepMaximumUnits": .005, "projectedEventsPerReadingMaximum": 8},
        "perEpisode": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--host", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    hosts = sorted(args.dataset.parent.glob("host-*"))
    result = audit(args.dataset, args.host or (hosts[0] if len(hosts) == 1 else None))
    target = args.output or args.dataset.with_name("developmental-census.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Audited {result['totals']['decisions']} decisions. Saved {target}.")


if __name__ == "__main__":
    main()
