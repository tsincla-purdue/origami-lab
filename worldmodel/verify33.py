"""Exact disposable clock, replay, resume and accounting checks."""

import gzip
import json
from pathlib import Path
import sys

import torch

from .export_autobiography import stopped
from .report33 import archive
from .verify31 import compare, verify


def audit(root):
    with stopped(root, with_db=True) as (state, db):
        report = archive(root, state, db)
        assert report["counts"]["ticks"] == 1000 and not report["archive"]["gaps"]
        seen = set()
        ticks = 0
        for entry in report["archive"]["episodes"]:
            data = gzip.decompress((root / "thought-archive" / entry["file"]).read_bytes())
            for raw in data.splitlines():
                r = json.loads(raw)
                assert r["decision"] == 750 + ticks
                ticks += 1
                c = r["choice"]
                if c:
                    key = (c["question"], c["end"])
                    assert r["learned"] == (key not in seen)
                    seen.add(key)
                if r["physical"]["live"]:
                    assert r["before"]["F"]["age"] >= 1 and not r["physical"]["reason"]
        assert len({e for q, e in seen}) == report["counts"]["distinctEndpoints"]
        assert len(seen) == sum(m["posterior"]["count"] for m in state["stage33"]["models"].values())
        assert report["counts"]["seed"] == report["counts"]["threadsEnded"]
        print(root.name, ticks, len(seen), report["sustained"])


def history(left, right, restart=False):
    verify(left, right, True)
    for index in range(4, 8):

        def logs(path):
            raw = gzip.decompress((path / "traces" / f"{index:08}" / "worldmodel.json.gz").read_bytes())
            return json.loads(raw)["decisions"]

        for a, b in zip(logs(left), logs(right), strict=True):
            for key in [
                "selectedAction",
                "selectedIndex",
                "selectedCandidate",
                "randomExploration",
                "stage31",
                "nextViewForecast",
                "curiosityTerms",
            ] + (["stage33"] if restart else []):
                compare(a[key], b[key], key)
            for v in (a, b):
                v.get("socialRetrieval", {}).pop("milliseconds", None)
            compare(a.get("socialRetrieval"), b.get("socialRetrieval"))
    if restart:
        a, b = [
            torch.load(path / "generations" / "00000007.pt", weights_only=True)["stage33"]
            for path in (left, right)
        ]
        compare(a, b)
        for f in (left / "thought-archive").iterdir():
            assert f.read_bytes() == (right / "thought-archive" / f.name).read_bytes()


def strip_provenance(slots):
    for role in ("F", "A"):
        if slots.get(role):
            slots[role].pop("directAt", None)


def revision(left, right):
    """Compare a reviewed arm to its revision, excluding only observer evidence."""
    history(left, right)
    for index in (6, 7):
        stages = []
        for root in (left, right):
            stage = torch.load(root / "generations" / f"{index:08}.pt", weights_only=True)["stage33"]
            del stage["observer"], stage["detail"]
            strip_provenance(stage["workspace"])
            stages.append(stage)
        compare(*stages, f"Stage 3.3 generation {index}")

    def evidence(root):
        with stopped(root, with_db=True) as (state, db):
            report = archive(root, state, db)
        assert not report["archive"]["gaps"]
        rows, targets, controls = [], {}, {}
        for entry in report["archive"]["episodes"]:
            raw = gzip.decompress((root / "thought-archive" / entry["file"]).read_bytes())
            for line in raw.splitlines():
                row = json.loads(line)
                reg = row.pop("registration", None)
                baseline = row.pop("baseline", None)
                if reg and "initial" in reg["case"]:
                    targets[row["decision"]] = reg["case"]["initial"]
                    controls[row["decision"]] = (reg["other"] or {}).get("id")
                if baseline:
                    assert baseline["promotion"] + 1 == row["decision"]
                    targets[baseline["promotion"]] = baseline["initial"]
                    controls[baseline["promotion"]] = (baseline["other"] or {}).get("id")
                for field in ("overlap", "reminder", "direct", "recentCue", "resolution", "follow"):
                    row.pop(field, None)
                for field in ("before", "after"):
                    strip_provenance(row[field])
                rows.append(row)
        assert len(rows) == 1000
        return rows, report["counts"], targets, controls

    old, prior_counts, prior_distances, prior_controls = evidence(left)
    new, counts, distances, controls = evidence(right)
    compare(old, new, "decisions")
    differences = {
        k: (prior_counts[k], counts[k])
        for k in sorted(prior_counts.keys() | counts.keys())
        if prior_counts[k] != counts[k]
    }
    changed_controls = {
        t: (prior_controls.get(t), controls.get(t))
        for t in sorted(prior_controls.keys() | controls.keys())
        if prior_controls.get(t) != controls.get(t)
    }
    common = prior_distances.keys() & distances.keys()
    print(right.name, "count changes", differences)
    print(
        "different initial distances",
        sum(prior_distances[t] != distances[t] for t in common),
        "of",
        len(common),
    )
    print("control changes", changed_controls)
    audit(right)


if __name__ == "__main__":
    if sys.argv[1] == "--revision":
        reviewed, revised = map(Path, sys.argv[2:])
        for arm in ("shadow", "full", "comparison"):
            revision((reviewed / arm).resolve(), (revised / arm).resolve())
        sys.exit(0)
    root = Path(sys.argv[1]).resolve()
    history(root / "reference", root / "absent")
    history(root / "reference", root / "shadow")
    history(root / "full", root / "retry", True)
    for arm in ("shadow", "full", "comparison", "retry"):
        audit((root / arm).resolve())
