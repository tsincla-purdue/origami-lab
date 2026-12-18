"""Scripted §5 examples. No lifetime, trained forecasts, or physical claims."""

import sys
from pathlib import Path

import numpy as np

from .pursuit import Pursuit
from .test_pursuit import Play, binding
from .viewer34 import export


def examples():
    rows = []
    for i, outcome in enumerate(("prediction", "realized", "declined")):
        run = Play()
        first = 100 + i * 10
        config = dict(binding("guided"), sheet=None)
        run.policy = Pursuit(config, first)
        # Two scripted internal links. The target sensation and every action
        # forecast below are controlled inputs to the same state machine.
        for t, choice in enumerate([dict(role="F", cue="P", id="Q"), dict(role="A", cue="Q", id="R")], first):
            row = dict(
                decision=t,
                sheet=100,
                root=first,
                choice=choice,
                incoming=None,
                after=dict(F=dict(id="Q", sheet=0, end=20, origin="view-touch")),
            )
            run.policy.choose(t, None, run.source, {}, {}, [], [], 0, None)
            row["pursuit"] = run.policy.commit(row, {"touch": run.x}, run.source)
            rows.append(row)
        checks = [
            (0.34, 0.38),
            (0.41, 0.43),
            (0.18, 0.34),
            (0.15, 0.30) if outcome == "prediction" else (0.20, 0.05),
        ]
        if outcome == "declined":
            checks = [(0.49, 0.5)]
        for t, (forecast, actual) in enumerate(checks, first + 2):
            index, event = run.tick(forecast, actual)
            event.update(
                expected=run.vector(forecast + 0.2 * (1 - index)).tolist(),
                observed=run.x.tolist(),
                target=np.zeros(64).tolist(),
            )
            rows.append(dict(decision=t, pursuit=event, physical=dict(actual=run.actions[index])))
        assert event["end"] == outcome
    return dict(rows=rows, episodes=[], gaps=[], binding=dict(mode="Scripted checks · artificial inputs"))


if __name__ == "__main__":
    export(examples(), Path(sys.argv[1]))
