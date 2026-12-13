"""Disposable untrained inputs only. No personal memories or policy interventions."""

import sys
from dataclasses import asdict
from pathlib import Path

from . import bayes_init, checkpoint, temporal, temporal_cache, visuotactile
from .test_lifetime import LifetimeLearningTests


def build(root):
    fixture = LifetimeLearningTests()
    model, _, agent, _, frames = fixture.setup_agent()
    _, episode = fixture.drag_recording(agent, frames)
    splits = {"train": [episode] * 4, "validation": [episode]}
    scale = temporal_cache.variance(splits)

    def save(name, module, **data):
        path = root / name
        checkpoint.save(dict(version=1, kind=module.KIND, **data), path)
        return bayes_init.fingerprint(path)

    base = save(
        "foundation",
        visuotactile,
        model=agent.model.state_dict(),
        camera=visuotactile.CAMERA,
        sensorySchema=visuotactile.SCHEMA,
        spatialConfig=asdict(agent.model.config),
    )
    cache = save("cache", temporal_cache, provenance=dict(foundation=base), variance=scale, splits=splits)
    save(
        "temporal",
        temporal,
        dynamics=model.dynamics.state_dict(),
        variance=scale,
        options={},
        provenance=dict(foundation=base, cache=cache),
    )
    save(
        "bayes",
        bayes_init,
        features=agent.features.state,
        posterior=agent.bayes.state_dict(),
        provenance=dict(base=base),
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]))
