"""Read-only, pre-pilot diagnostics on explicitly selected combined perception caches."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .autobiography import CONFIG, cue_index, distance, gaps, project, unit


def distribution(values):
    values = np.asarray(values)
    return dict(
        n=len(values), quantiles=np.quantile(values, [0, 0.1, 0.5, 0.9, 0.99, 1]).tolist() if len(values) else None
    )


def measure(episode, lag=43):
    fields = project(episode["field"])
    n = len(fields)
    if n <= lag + 1 or lag < 2:
        raise ValueError("Select a cache with at least lag + 2 frames and a lag of at least two")
    # Exclude reset and avoid wrapping across the episode boundary.
    start = torch.arange(1, n - lag)
    end = start + lag
    report = {}
    for k, x in (("touch", episode["tactile"]), ("vision", fields)):
        valid = episode["available"].bool() if k == "vision" else torch.ones(n, dtype=torch.bool)
        keep = valid[start] & valid[end]
        i, j = start[keep], end[keep]
        rms = (x[i] - x[j]).square().mean(1).sqrt().numpy()
        normalized = distance(x[i], x[j], k)
        direct = valid[1:] & valid[:-1]
        direct[0] = False
        adjacent = distance(x[1:][direct], x[:-1][direct], k)
        report[k] = dict(
            lagRMS=distribution(rms),
            normalized=distribution(normalized),
            missing=int((~keep).sum()),
            clipped=int((normalized >= 1).sum()),
            adjacent=distribution(adjacent),
            sensitivity=[
                dict(
                    near=near, lagNear=int((normalized <= near).sum()), adjacentNear=int((adjacent <= near).sum())
                )
                for near in (0.06, 0.08, 0.10)
            ],
        )
    cues = [
        dict(
            mode=int(m[2:].argmax()),
            pose=(1.5 * m[:2] + 0.5).tolist(),
            context=unit(t),
            sight=unit(v) if seen else None,
        )
        for m, t, v, seen in zip(episode["motor"], episode["grounded"], fields, episode["available"], strict=True)
    ]
    index = cue_index(cues[1:])
    pairs = np.array([gaps(cues[int(j)], index)[int(i) - 1] for i, j in zip(start, end, strict=True)])
    finite = pairs[np.isfinite(pairs)]
    report["cue"] = dict(
        pairs=len(pairs), compatible=distribution(finite), withinCutoff=int(sum(finite <= CONFIG["cutoff"]))
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("caches", nargs="+", type=Path)
    parser.add_argument("--lag", type=int, default=43)
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = []
    for path in args.caches:
        cache = torch.load(path, weights_only=True, map_location="cpu")
        results.append(measure(cache["episode"], args.lag))
    local = torch.zeros(8, 16, 16)
    local[:, :4, :4] = 0.01
    changes = [
        float(distance(project(x), torch.zeros(128), "vision")) for x in (local, torch.full_like(local, 0.01))
    ]
    print(
        json.dumps(
            dict(
                calibration=CONFIG["calibration"],
                lag=args.lag,
                quantiles=[0, 0.1, 0.5, 0.9, 0.99, 1],
                localAndBroad=changes,
                episodes=results,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
