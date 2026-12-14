"""Read-only diagnostics on retained sensory keys. Images are joined after retrieval."""

import base64
import json
from pathlib import Path
import sys

import numpy as np
import torch

from .autobiography import unpack
from .autobiography_evidence import load, refs
from .calibrate31 import distribution
from .export_autobiography import stopped
from .thought import CONFIG, QUESTIONS, Index, Question


def measure(pool, frames):
    index = Index(pool, max((m["sheet"] for m in pool.values()), default=0) + 1, set(), CONFIG)
    results = {}
    for q in QUESTIONS:
        if q not in index.tables:
            results[q] = dict(support=0)
            continue
        table, keys, values = index.tables[q]
        model = Question(q, CONFIG)
        features = model.encode(values)
        raw = model.features(values, values[:, :0]) * CONFIG["features"] ** 0.5
        distances = []
        ties = missing = blank = zero = 0
        for cue in index.items.values():
            matches = list(index.neighbors(cue, q, set()))
            zero += not matches
            ties += len({d for m, d, x in matches}) < len(matches)
            for m, d, x in matches:
                distances.append(d)
                image = frames.get(refs(m["path"][-1])[-1], {}).get("image")
                if not image:
                    missing += 1
                else:
                    # Low spatial contrast only. This proxy never enters the agent.
                    blank += int(np.std(np.frombuffer(base64.b64decode(image), dtype=np.uint8)) < 5)
        results[q] = dict(
            support=len(table),
            queries=len(index.items),
            noMatches=zero,
            exactZero=distances.count(0.0),
            tiedQueries=ties,
            keyDistance=distribution(distances),
            lowContrast=blank,
            missingFrame=missing,
            distinctKeys=len(np.unique(keys, axis=0)),
            saturated=float((raw[:, 1:].abs() > 0.99).double().mean()),
            featureSeparation=distribution(torch.pdist(features).numpy()),
        )
    return results


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[1]).resolve()
    with stopped(root) as state:
        stage = state["stage31"]
        print(
            json.dumps(measure(unpack(stage)["pool"], load(root, stage.get("evidence"))["frames"]), indent=2)
        )
