"""Compare disposable continuations, including exact decoded tensors."""

import gzip
import json
import sys
from pathlib import Path

import torch


def compare(a, b, key=""):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b), key
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), key
        for k, v in a.items():
            compare(v, b[k], f"{key}/{k}")
    elif isinstance(a, (list, tuple)):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            compare(x, y, f"{key}/{i}")
    else:
        assert a == b, key


def verify(left, right, restart=False):
    rows = [list(map(json.loads, (root / "metrics.jsonl").read_bytes().splitlines())) for root in (left, right)]
    for a, b in zip(*rows, strict=True):
        if restart:
            compare(a.get("stage31"), b.get("stage31"), "stage31 ledger")
        if a["episode"]:
            for k in ("motorSha256", "tactileSha256", "retinalSha256", "forecastSha256", "stage282", "behavior"):
                compare(a[k], b[k], k)
            for name in ("experiment.json.gz", "retina.bin.gz", "experience.json.gz"):
                x, y = [
                    gzip.decompress((root / "traces" / f"{a['episode']:08}" / name).read_bytes())
                    for root in (left, right)
                ]
                assert x == y, name
    a, b = [
        torch.load(sorted((root / "generations").glob("*.pt"))[-1], weights_only=True) for root in (left, right)
    ]
    for k in (
        "adaptive",
        "policy",
        "optimizer",
        "optimizerSteps",
        "trainingRng",
        "stage281",
        "stage282",
        "decisions",
    ):
        compare(a[k], b[k], k)
    if restart:
        compare(a["stage31"], b["stage31"])
    print(left.name, right.name, "matched", a["decisions"])


if __name__ == "__main__":
    root = Path(sys.argv[1])
    verify(root / "base", root / "absent")
    verify(root / "base", root / "newcontrol")
    verify(root / "newfull", root / "interrupt", True)
