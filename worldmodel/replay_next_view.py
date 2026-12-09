"""Read-only next-view rescoring of recorded choices and their chronological feedback."""

import argparse
import base64
import gzip
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import checkpoint
from .agent import Agent, Proposal
from .bayes import HABITUATED
from .bayes_init import KIND as BAYES_KIND, fingerprint
from .lifetime_experience import PairedAgent
from .lifetime_store import KIND
from .next_view import VERSION, NextView
from .observation import ACTION_DIM
from .retinal_data import RECORD, validate
from .temporal import KIND as TEMPORAL_KIND, Temporal, load_foundation
from .temporal_cache import load_cache


def content(path):
    return gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()


@torch.no_grad()
def replay(args):
    base = load_foundation(args.foundation)
    reference = checkpoint.load(args.temporal, TEMPORAL_KIND)
    data = load_cache(args.cache, args.foundation)
    initialized = checkpoint.load(args.bayes, BAYES_KIND)
    fingerprints = {key: fingerprint(getattr(args, key)) for key in ("foundation", "temporal", "cache", "bayes")}
    adaptive, frozen = Temporal(base).eval(), Temporal(base).eval().requires_grad_(False)
    frozen.dynamics.load_state_dict(reference["dynamics"])
    manifest = json.loads(content(args.manifest))
    root = args.manifest.parent
    selected = {tuple(key) for key in manifest["select"]}
    agent = None
    sheet, previous, temporal_generation = None, None, None
    for episode in manifest["episodes"]:
        record = json.loads(content(root / episode["experience"]))
        index = record["episode"]
        if previous is not None and index != previous + 1:
            raise ValueError("Replay episodes must form a consecutive prefix.")
        previous = index
        state = None
        if episode.get("checkpoint"):
            state = checkpoint.load(root / episode["checkpoint"], KIND)
            if (state["index"] != index - 1 or state["decisions"] != record["lifetimeStart"]
                    or any(state["inputs"][key] != digest for key, digest in fingerprints.items())):
                raise ValueError("Expected the immediately preceding checkpoint and its original inputs.")
            adaptive.dynamics.load_state_dict(state["adaptive"])
            temporal_generation = state["index"]
        if agent is None:
            if state is None:
                raise ValueError("The first replay episode requires its preceding checkpoint.")
            seed = state["configuration"]["seed"]
            agent = PairedAgent({}, seed, initialized=initialized, mechanism=HABITUATED, spatial_model=base,
                                models=(adaptive, frozen))
            agent.base_fingerprint = fingerprints["foundation"]
            agent.initial_fingerprint = fingerprints["bayes"]
            agent.visual_curiosity = NextView.initialize(adaptive, data["splits"], seed)
            agent.social_catalogue = SimpleNamespace(context=lambda _: {}, reload=lambda: None)
        if state is not None:
            agent.restore_policy(state["policy"])
        if agent.executed != record["lifetimeStart"]:
            raise ValueError("The recorded decision count differs from the replayed prefix.")
        agent.episode_index = index
        agent.sheet_origin = sheet if episode.get("carry") else None
        choices = json.loads(content(root / episode["choices"]))["decisions"]
        rows = record["transitions"]
        frames = np.frombuffer(content(root / episode["retina"]), dtype=RECORD)
        validate(frames)
        if len(frames) != len(rows) + 1 or len(choices) < len(rows):
            raise ValueError("Expected one initial retinal frame and complete recorded feedback for each primitive.")
        if record["retina"]["sha256"] != sha256(frames).hexdigest():
            raise ValueError("Recorded retinal fingerprint differs from the experience archive.")
        sources = record.get("sources", ["autonomous-native"] * len(rows))

        def frame(i):
            return base64.b64encode(frames[i:i + 1].tobytes()).decode()

        agent.reset(record["initial"], visual=frame(0))
        for i, (row, original, source) in enumerate(zip(rows, choices[:len(rows)], sources, strict=True)):
            action = row["action"]
            if original["decision"] != i or original["selectedAction"] != action or not original["complete"]:
                raise ValueError("The candidate log and recorded feedback disagree.")
            key = (index, i)
            if key in selected:
                candidates = [entry["action"] for entry in original.get("candidates", [])]
                if not candidates or candidates[original["selectedIndex"]] != action:
                    raise ValueError(f"Decision {key} requires its original ordered candidate set.")
                scores = agent.candidate_terms(candidates)
                winner = max(range(len(scores)), key=lambda j: scores[j]["total"])
                yield {"kind": "rescore", "version": VERSION, "episode": index, "decision": i,
                       "executedIndex": original["selectedIndex"], "rescoredIndex": winner,
                       "temporalCheckpointGeneration": temporal_generation,
                       "candidates": [{"action": candidate, **score}
                                      for candidate, score in zip(candidates, scores, strict=True)]}
                selected.remove(key)
            if source == "human":
                agent.prepare_human(action)
            else:
                inputs = agent.candidate_inputs([action])
                values, contexts, _ = Agent.score_bayesian(agent, [action], inputs)
                feature = values[0][0]
                agent.pending_source = source
                agent.pending = Proposal(action, inputs[0, :ACTION_DIM], agent.bayes.predict(feature), 0., feature, contexts[0])
                agent.seal(action)
            agent.observe(action, row["next"], visual=frame(i + 1))
        sheet = agent.sheet_memory() if len(choices) == len(rows) else None
        agent.online = None
    if selected:
        raise ValueError(f"Requested decisions are absent from the replay: {sorted(selected)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "foundation", "temporal", "cache", "bayes"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    for row in replay(args):
        print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
