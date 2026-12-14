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


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    history(root / "reference", root / "absent")
    history(root / "reference", root / "shadow")
    history(root / "full", root / "retry", True)
    for arm in ("shadow", "full", "comparison", "retry"):
        audit((root / arm).resolve())
