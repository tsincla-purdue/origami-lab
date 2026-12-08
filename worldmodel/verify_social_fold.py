"""Check the neural, Bayesian and retrieval boundaries of the disposable browser fold."""

import argparse
from contextlib import closing
import gzip
import json
from pathlib import Path
import sqlite3

import torch

from . import checkpoint
from .bayes_init import fingerprint
from .continual_lifetime import EPISODE_KIND
from .lifetime_social import autonomous_ranges, committed_entries
from .lifetime_store import KIND
from .observation import action_tensor, encode


def verify(root, fold):
    uri = (root / "lifetime.sqlite3").resolve().as_uri() + "?mode=ro"
    index = fold["episode"]
    with closing(sqlite3.connect(uri, uri=True)) as db:
        row = json.loads(db.execute("SELECT record FROM ledger WHERE idx=?", (index,)).fetchone()[0])
        records = [json.loads(raw) for raw, in db.execute("SELECT evidence FROM social_primitives WHERE request_id=? ORDER BY ordinal", (fold["id"],))]
        catalogue = {key: (action, context) for key, action, context in committed_entries(db, row["social"]["lineage"])}
        assert all(catalogue[f"{fold['id']}:{i}"] == (record["action"], record["context"])
                   for i, record in enumerate(records))
        state_hashes = dict(db.execute("SELECT idx,state_hash FROM ledger WHERE idx IN (?,?)", (index - 1, index)))
    release = records[-1]
    physical = release["physicalIndex"]
    assert release["action"]["action"] == "release" and release["outcome"] == "accepted"
    states = []
    for i in (index - 1, index):
        path = root / "generations" / f"{i:08}.pt"
        assert fingerprint(path) == state_hashes[i]
        states.append(checkpoint.load(path, KIND))
    before, after = states
    assert after["policy"]["posterior"]["count"] - before["policy"]["posterior"]["count"] == row["completed"]
    assert after["decisions"] - before["decisions"] == row["completed"]
    assert before["optimizerSteps"] == after["optimizerSteps"]

    entry = row["experience"]
    path = root / entry["directory"]
    assert all(fingerprint(path / name) == digest for name, digest in entry["fingerprints"].items())
    with gzip.open(path / "experience.json.gz", "rb") as stream:
        experience = json.load(stream)
    proof = checkpoint.load(path / "cache.pt", EPISODE_KIND)
    assert proof["schema"] == 2
    transitions, sources = experience["transitions"], experience["sources"]
    assert sources[physical] == "human" and sources[physical + 1] != "human"
    for (start, end), segment in zip(autonomous_ranges(sources), proof["segments"], strict=True):
        expected = torch.stack([action_tensor(transition["action"]) for transition in transitions[start:end]])
        torch.testing.assert_close(segment["actions"], expected, rtol=0, atol=0)
        if start == physical + 1:
            # The human outcome is the causal observation for the next autonomous
            # prediction. The learned target is the next autonomous outcome.
            torch.testing.assert_close(segment["motor"][0], encode(release["observation"]).motor, rtol=0, atol=0)
            torch.testing.assert_close(segment["previous"][0], action_tensor(release["action"]), rtol=0, atol=0)
            assert bool(segment["available"][0]) == release["visionAvailableAfter"]
            assert transitions[start - 1]["next"] == release["observation"]
    assert sum(len(part["actions"]) for part in proof["segments"]) == row["completed"]
    return {"autonomousNeuralTargets": row["completed"], "humanTargetsExcluded": sources.count("human"),
            "bayesianUpdates": row["completed"], "foldPrimitivesEligibleAfterCommit": len(records),
            "segments": row["social"]["autonomousSegments"], "checkpointAndReplayFingerprintsVerified": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lifetime", type=Path)
    parser.add_argument("browser_evidence", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.lifetime, json.loads(args.browser_evidence.read_bytes())["fold"])))


if __name__ == "__main__":
    main()
