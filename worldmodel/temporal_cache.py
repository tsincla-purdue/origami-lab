"""Fingerprint, census and cache the existing developmental perceptual history."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
import numpy as np

from . import checkpoint, visuotactile
from .bayes_init import fingerprint
from .retinal_data import Sidecar
from .spatial_dataset import load, spatial_collate
from .spatial_memory import MASK, READ_DIM
from .spatial_sensory import EVENTS, TARGETS

KIND = "clydie-wm-temporal-perception"
REJECTED_RELEASE = "unsuccessfulRelease"
EVENT_NAMES = (*EVENTS, REJECTED_RELEASE)


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as output:
        json.dump(value, output, indent=2, allow_nan=False)
        output.write("\n")


def read_json(path):
    return json.loads(Path(path).read_bytes())


def peak_rss():
    try:
        import resource
    except ImportError:
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def gaps(available):
    """Return inclusive visible anchors and exclusive limits for a trailing gap."""
    result = []
    start = None
    for index, visible in enumerate(available.tolist()):
        if not visible and start is None:
            start = index - 1
        if visible and start is not None:
            result.append((start, index, start >= 0))
            start = None
    if start is not None:
        result.append((start, len(available), False))
    return result


def observe_cached(base, episode, available=None, initial_h=None):
    """Recompute the complete frozen observer when retinal availability changes."""
    seen = episode["available"] if available is None else available
    if (seen & ~episode["available"]).any():
        raise ValueError("A withheld or missing retinal record cannot be supplied to the observer.")
    visual = torch.where(seen[:, None], episode["visual"], 0.)
    inputs = torch.cat((episode["grounded"], episode["previous"], episode["motor"],
                        base.memory(episode["local"]), visual), dim=-1)
    if initial_h is not None:
        # The hand observation at the computational boundary was already consumed.
        rest = base.history(inputs[None,1:], initial_h)[0][0]
        return torch.cat((initial_h[0], rest))
    return base.history(inputs[None])[0][0]


def cache_episode(base, ep, retina, public, scene, transformations, *, initial_h=None):
    batch = spatial_collate([(ep, 0, 0, len(ep.actions))])
    tactile, grounded = base.tactile_streams(batch)
    visual, field = base.vision(retina)
    senses, applicable = ep.grounding
    events = senses[:, [TARGETS.index(name) for name in EVENTS]].bool()
    unsuccessful = [row["action"]["action"] == "release" and any(
        reading["sense"]["outcome"] in ("rejected", "unverified") for reading in row["next"]["readings"])
        for row in public["transitions"]]
    transitions = public["transitions"]
    # A location is untouched only if its kernel is empty and no earlier active
    # motor reading was within two bandwidths, including pre-invalidation touch.
    untouched = torch.zeros(len(transitions), dtype=torch.bool)
    past = []
    for i, row in enumerate(transitions):
        if row["action"]["action"] == "beginTrace" and not ep.query[i, READ_DIM + MASK]:
            to = row["action"]["at"]
            destination = np.asarray([to["x"], to["y"]])
            untouched[i] = bool(not past or np.all(
                np.linalg.norm(np.asarray(past) - destination, axis=1) > 2 * base.config.bandwidth))
        past.extend((s["sense"]["motor"]["x"], s["sense"]["motor"]["y"]) for s in row["next"]["readings"]
                    if s["handMode"] != "idle")
    data = {"id": ep.id, "tactile": tactile[0], "grounded": grounded[0], "visual": visual, "field": field,
            "motor": batch.motor[0], "previous": batch.previous[0], "local": ep.local,
            "actions": ep.actions, "touch": ep.query, "available": retina.available,
            "senses": senses, "applicable": applicable, "untouched": untouched, "scene": scene,
            "transform": torch.tensor(transformations), "events": torch.cat((events, torch.tensor(unsuccessful)[:, None]), 1)}
    data["h"] = observe_cached(base, data, initial_h=initial_h)
    return data


def gap_records(episode, available=None):
    available = episode["available"] if available is None else available
    for start, end, complete in gaps(available):
        # Include events entering the gap and the transition on which vision returns.
        transitions = slice(max(0, start), end if complete else end - 1)
        changed = (episode["scene"][start] != episode["scene"][end]
                   if complete else None)
        yield {"start": start, "end": end, "complete": complete,
               "missingObservations": end - start - 1,
               "decisions": end - start if complete else end - start - 1,
               "events": episode["events"][transitions].sum(0).tolist(), "changed": changed,
               "endingTransformation": bool(complete and episode["transform"][end - 1]),
               "anyTransformation": bool(episode["transform"][transitions].any())}


def census(splits):
    output = {}
    for split, episodes in splits.items():
        records = [gap for episode in episodes for gap in gap_records(episode)]
        complete = [gap for gap in records if gap["complete"]]
        output[split] = {
            "episodes": len(episodes), "episodesWithGaps": sum(bool(gaps(row["available"])) for row in episodes),
            "complete": len(complete), "incomplete": len(records) - len(complete),
            "missingObservationCountsComplete": dict(sorted(Counter(row["missingObservations"] for row in complete).items())),
            "missingObservationCountsIncomplete": dict(sorted(Counter(row["missingObservations"]
                for row in records if not row["complete"]).items())),
            "completeLongerThanFourDecisions": sum(row["decisions"] > 4 for row in complete),
            "longestCompleteDecisions": max((row["decisions"] for row in complete), default=0),
            "changedEndpoint": sum(row["changed"] for row in complete),
            "endingTransformation": sum(row["endingTransformation"] for row in records),
            "eventDecisions": {name: sum(gap["events"][i] for gap in records) for i, name in enumerate(EVENT_NAMES)},
            "gapsWithEvent": {name: sum(gap["events"][i] > 0 for gap in records) for i, name in enumerate(EVENT_NAMES)},
        }
    return output


def variance(splits):
    """Mean within-coordinate variance, reduced to a single scalar by representation."""
    train = splits["train"]
    groups = {name: torch.cat([ep[name][ep["available"]] if name in ("field", "visual") else ep[name][1:]
                              for ep in train]) for name in ("h", "field", "visual")}
    return {name: max(1e-6, values.var(0, correction=0).mean().item()) for name, values in groups.items()}


@torch.no_grad()
def prepare(args):
    start = perf_counter()
    frozen = checkpoint.load(args.foundation, visuotactile.KIND)
    base = visuotactile.restore(frozen)
    provenance, splits, _ = load(args.dataset, base.config, args.prefix_cache, grounding=True)
    sidecar = Sidecar(args.retina, provenance, splits)
    if (frozen["provenance"]["sha256"] != provenance["sha256"]
            or frozen["provenance"]["splits"] != provenance["splits"]
            or frozen["retinalSha256"] != sidecar.manifest["retinalSha256"] or sidecar.manifest["subset"]):
        raise ValueError("Use the exact whole-episode recordings from Stage 1.5.")
    scenes = read_json(args.scenes)
    manifest_hash = fingerprint(args.retina / "manifest.json")
    if scenes["version"] != 1 or scenes["dataset"] != provenance["sha256"] or scenes["retinalManifest"] != manifest_hash:
        raise ValueError("Evaluator scene signatures must come from the same verified replay.")
    public = {ep["id"]: ep for ep in read_json(args.dataset)["episodes"]}
    packed = {}
    for split, episodes in splits.items():
        packed[split] = []
        for ep in episodes:
            retina = sidecar.episode(ep.id)
            scene = scenes["scenes"][ep.id]
            if [value is not None for value in scene] != retina.available.tolist():
                raise ValueError("Scene signatures and retinal availability disagree.")
            packed[split].append(cache_episode(base, ep, retina, public[ep.id], scene,
                                                sidecar.records[ep.id]["transformations"]))
    report = census(packed)
    scales = variance(packed)
    source = {"foundation": fingerprint(args.foundation), "dataset": provenance["sha256"],
              "retinal": sidecar.manifest["retinalSha256"], "retinalManifest": manifest_hash,
              "scenes": fingerprint(args.scenes), "splits": provenance["splits"]}
    checkpoint.save({"kind": KIND, "version": 1, "provenance": source, "variance": scales, "splits": packed,
                     "census": report}, args.output)
    write_json(args.census, {"provenance": source, "splits": report, "trainingVariance": scales,
                            "cacheSha256": fingerprint(args.output), "bytes": args.output.stat().st_size,
                            "elapsedSeconds": perf_counter() - start, "peakResidentBytes": peak_rss()})
    print(json.dumps(report), flush=True)


def load_cache(path, foundation):
    saved = checkpoint.load(path, KIND)
    if saved["provenance"]["foundation"] != fingerprint(foundation):
        raise ValueError("Perception cache requires its exact frozen checkpoint.")
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "retina", "foundation", "scenes", "prefix-cache", "output", "census"):
        parser.add_argument("--" + name, type=Path, required=name != "prefix-cache")
    args = parser.parse_args()
    if args.output.exists() or args.census.exists():
        raise FileExistsError("Use fresh temporal cache and census paths.")
    torch.set_num_threads(2)
    prepare(args)


if __name__ == "__main__":
    main()
