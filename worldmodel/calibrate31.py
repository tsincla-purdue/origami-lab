"""Measure fixed lag pairs from a disposable combined perception cache, off policy."""

import sys

import numpy as np
import torch

from .autobiography import cue_index, distance, gaps, project, unit


def measure(episode):
    torch.set_num_threads(1)
    fields = project(episode["field"])
    for k, x in (("touch", episode["tactile"]), ("vision", fields[episode["available"]])):
        rms = (x - x.roll(43, 0)).square().mean(1).sqrt()
        print(k, "lag 43 RMS", np.quantile(rms, [0, 0.1, 0.5, 0.9, 1]))
    cues = [
        dict(
            mode=int(m[2:].argmax()),
            pose=(1.5 * m[:2] + 0.5).tolist(),
            context=unit(t),
            sight=unit(v) if seen else None,
        )
        for m, t, v, seen in zip(episode["motor"], episode["grounded"], fields, episode["available"], strict=True)
    ]
    index = cue_index(cues)
    pairs = np.array([gaps(c, index)[(i + 43) % len(cues)] for i, c in enumerate(cues)])
    finite = pairs[np.isfinite(pairs)]
    print(
        "compatible", len(finite), "within cutoff", int(sum(finite <= 0.035)), np.quantile(finite, [0.1, 0.5, 0.9])
    )
    local = torch.zeros(8, 16, 16)
    local[:, :4, :4] = 0.01
    for change in (local, torch.full_like(local, 0.01)):
        print("visual perturbation", distance(project(change), torch.zeros(128), "vision"))


if __name__ == "__main__":
    measure(torch.load(sys.argv[1], weights_only=True)["episode"])
